"""Train the camera seg net (fusion side task, step 1). Run from the repo root:

    python -m src.fusion.train_seg --max-train 50 --max-val 20 --epochs 1 --epoch-size 200   # smoke test
    python -m src.fusion.train_seg --run-name v3                                              # full run
    python -m src.fusion.train_seg --run-name v3 --resume                                     # continue after a stop

v3 defaults: ResNet18 encoder with ImageNet weights, zoom/crop augmentation, rare-class image
sampling, cross-entropy + Lovasz (IoU) loss, EMA weights. The v2 recipe is still available:
    --arch small --no-pretrained --zoom 1 1 --uniform --lovasz 0 --ema 0 --epochs 25 --lr 2e-3 --min-weight 0.3 --max-weight 2

Each epoch draws --epoch-size random (frame, camera) images from the train cache.
Val = a fixed, evenly spaced set of --val-images val images; reports IoU per class.
Writes outputs/checkpoints/seg_<run>/{best,last}.pt and outputs/logs/seg_<run>/train_log.csv
"""
import argparse
import copy
import csv
import json
import time
from datetime import datetime

import numpy as np
import torch
from torch.nn import functional as F

from src.config import project_path
from src.fusion.projection import IGNORE, NUM_SEG
from src.fusion.seg_data import CameraSegDataset, label_counts, repeat_factors
from src.models.camera_encoder import CameraSegNet, ResNetSegNet, count_macs


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--epoch-size", type=int, default=24000, help="images per epoch")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--encoder-lr", type=float, default=0.25, help="encoder lr as a fraction of --lr (pretrained only)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-train", type=int, help="first N train frames only")
    ap.add_argument("--max-val", type=int, help="first N val frames only")
    ap.add_argument("--val-images", type=int, default=1500)
    ap.add_argument("--min-weight", type=float, default=0.5, help="class loss weight floor (background)")
    ap.add_argument("--max-weight", type=float, default=1.5,
                    help="class loss weight cap; v1 used 5 and painted walls as trailer")
    ap.add_argument("--arch", choices=["resnet18", "small"], default="resnet18")
    ap.add_argument("--no-pretrained", action="store_true", help="start the encoder from random weights")
    ap.add_argument("--zoom", type=float, nargs=2, default=[0.7, 2.0], help="random zoom range; 1 1 = off")
    ap.add_argument("--uniform", action="store_true", help="plain random images (no rare-class sampling)")
    ap.add_argument("--lovasz", type=float, default=0.5, help="weight of the Lovasz IoU loss")
    ap.add_argument("--ema", type=float, default=0.999, help="weight averaging decay; 0 = off")
    ap.add_argument("--resume", action="store_true", help="continue outputs/checkpoints/seg_<run-name>")
    ap.add_argument("--run-name")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def class_weights(freq, lo, hi):
    """Softened median-frequency balancing (square root). Plain median-frequency pushed
    background to ~0.05 and rare classes to 10, which paints objects everywhere."""
    w = np.where(freq > 0, np.sqrt(np.median(freq[freq > 0]) / np.maximum(freq, 1e-12)), 1.0)
    return np.clip(w, lo, hi)


def lovasz_softmax(logits, lab):
    """Lovasz-softmax (Berman et al. 2018): a direct surrogate for mean IoU, over the classes in the batch."""
    prob = torch.softmax(logits, 1).permute(0, 2, 3, 1).flatten(0, 2)
    lab = lab.flatten()
    keep = lab != IGNORE
    prob, lab = prob[keep], lab[keep]
    losses = []
    for c in lab.unique().tolist():
        fg = (lab == c).float()
        err, order = (fg - prob[:, c]).abs().sort(descending=True)
        fg = fg[order]
        total = fg.sum()
        jac = 1 - (total - fg.cumsum(0)) / (total + (1 - fg).cumsum(0))
        jac = torch.cat([jac[:1], jac[1:] - jac[:-1]])
        losses.append((err * jac).sum())
    return torch.stack(losses).mean() if losses else logits.sum() * 0


class EMA:
    """Running average of the weights. BatchNorm statistics are averaged too."""

    def __init__(self, model, decay):
        self.model, self.decay, self.n = copy.deepcopy(model).eval(), decay, 0
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for a, b in zip(self.model.state_dict().values(), model.state_dict().values()):
            if a.is_floating_point():
                a.lerp_(b, 1 - d)
            else:
                a.copy_(b)


@torch.no_grad()
def confusion(model, dl, device, amp_dtype):
    """(11, 11) pixel counts: rows = label, columns = prediction."""
    was = model.training
    model.eval()
    cm = torch.zeros(NUM_SEG ** 2, dtype=torch.int64, device=device)
    for img, lab in dl:
        img, lab = img.to(device, non_blocking=True), lab.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(img).argmax(1)
        valid = lab != IGNORE
        cm += torch.bincount(lab[valid] * NUM_SEG + pred[valid], minlength=NUM_SEG ** 2)
    model.train(was)
    return cm.view(NUM_SEG, NUM_SEG).cpu().numpy()


def iou_from(cm):
    tp = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - tp
    return np.where(union > 0, tp / np.maximum(union, 1), np.nan)


def evaluate(model, dl, device, amp_dtype):
    return iou_from(confusion(model, dl, device, amp_dtype))


def main():
    args = parse_args()
    if args.resume and not args.run_name:
        raise SystemExit("--resume needs --run-name")
    if args.resume:                                # same settings as the original run, only --run-name is needed
        saved = json.loads(project_path(f"outputs/checkpoints/seg_{args.run_name}/args.json").read_text())
        for k in ("resume", "workers", "device"):
            saved.pop(k, None)
        vars(args).update(saved)
    device = torch.device(args.device)
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    train_ds = CameraSegDataset("train", augment=True, max_frames=args.max_train,
                                zoom=None if args.zoom == [1.0, 1.0] else args.zoom)
    val_ds = CameraSegDataset("val", augment=False, max_frames=args.max_val)
    classes = ["background"] + train_ds.classes
    vidx = np.linspace(0, len(val_ds) - 1, min(args.val_images, len(val_ds))).astype(int)
    val_sub = torch.utils.data.Subset(val_ds, vidx.tolist())
    epoch_size = min(args.epoch_size, len(train_ds))
    print("counting label pixels per training image (first run only, a few minutes) ...")
    counts = label_counts(train_ds, args.workers)
    rep, share, _ = repeat_factors(counts)
    if args.uniform:
        rep = np.ones(len(train_ds))
    sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(rep), epoch_size, replacement=True)
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    train_dl = torch.utils.data.DataLoader(train_ds, args.batch_size, sampler=sampler,
                                           drop_last=True, **kw)
    val_dl = torch.utils.data.DataLoader(val_sub, args.batch_size, shuffle=False, **kw)

    freq = (counts * rep[:, None]).sum(0) / (counts * rep[:, None]).sum()      # as the sampler shows them
    w = class_weights(freq, args.min_weight, args.max_weight)
    drawn = (rep[:, None] * (counts[:, 1:] >= 8)).sum(0) / rep.sum()
    print("class: images with it (raw -> sampled) | pixel share | loss weight")
    for c, name in enumerate(classes):
        img_share = f"{share[c - 1]:7.3f} -> {drawn[c - 1]:.3f}" if c else " " * 16
        print(f"  {name:<22}{img_share}  {freq[c]:8.4f}  {w[c]:6.2f}")

    pretrained = args.arch == "resnet18" and not args.no_pretrained
    if args.arch == "resnet18":
        model = ResNetSegNet(NUM_SEG)
        if pretrained and not args.resume:
            model.encoder.load_imagenet()
    else:
        model = CameraSegNet(NUM_SEG)
    model = model.to(device)
    macs = count_macs(model) / 1e9
    print(f"seg net {args.arch}{' (ImageNet encoder)' if pretrained else ''}: "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params, "
          f"{macs:.2f} GMAC per image, x6 cameras = {6 * macs:.1f} GMAC")
    print(f"train {len(train_ds)} images ({epoch_size}/epoch), val {len(val_sub)} images")
    enc = list(model.encoder.parameters()) if pretrained else []
    ids = {id(p) for p in enc}
    groups = [{"params": [p for p in model.parameters() if id(p) not in ids], "lr": args.lr}]
    if enc:
        groups.append({"params": enc, "lr": args.lr * args.encoder_lr})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-2)
    ema = EMA(model, args.ema) if args.ema > 0 else None
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps,
                                                pct_start=0.2, div_factor=10, final_div_factor=100)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    weight = torch.tensor(w, dtype=torch.float32, device=device)

    run = "seg_" + (args.run_name or datetime.now().strftime("%m%d_%H%M"))
    ck_dir = project_path(f"outputs/checkpoints/{run}")
    log_dir = project_path(f"outputs/logs/{run}")
    ck_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    start, best = 0, -1.0
    if args.resume:
        rs = torch.load(ck_dir / "resume.pt", map_location=device, weights_only=False)
        if rs["total_steps"] != steps:
            raise SystemExit("the number of training images changed since the original run - cannot resume")
        model.load_state_dict(rs["model"])
        opt.load_state_dict(rs["opt"])
        sched.load_state_dict(rs["sched"])
        scaler.load_state_dict(rs["scaler"])
        if ema:
            ema.model.load_state_dict(rs["ema"])
            ema.n = rs["ema_n"]
        start, best = rs["epoch"] + 1, rs["best"]
        print(f"resumed after epoch {rs['epoch']}, best mIoU so far {best:.3f}")
    else:
        (ck_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    log = open(log_dir / "train_log.csv", "a" if args.resume else "w", newline="")
    wr = csv.writer(log)
    if not args.resume:
        wr.writerow(["epoch", "loss", "miou_objects", "miou_all", "min_per_epoch"] + classes)

    for epoch in range(start, args.epochs):
        t0, tot, n = time.time(), 0.0, 0
        for step, (img, lab) in enumerate(train_dl):
            img, lab = img.to(device, non_blocking=True), lab.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(img)
            loss = F.cross_entropy(logits.float(), lab, weight=weight, ignore_index=IGNORE)
            if args.lovasz > 0:
                loss = loss + args.lovasz * lovasz_softmax(logits.float(), lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            tot, n = tot + loss.item(), n + 1
            if step % 200 == 0:
                print(f"  ep {epoch} step {step}/{len(train_dl)} loss {tot / n:.3f}")
        net = ema.model if ema else model
        iou = evaluate(net, val_dl, device, amp_dtype)
        miou_obj, miou_all = np.nanmean(iou[1:]), np.nanmean(iou)
        mins = (time.time() - t0) / 60
        print(f"epoch {epoch}: loss {tot / n:.3f} | mIoU objects {miou_obj:.3f} (all {miou_all:.3f}) | {mins:.1f} min")
        print("  " + "  ".join(f"{c[:6]} {v:.2f}" for c, v in zip(classes, iou)))
        wr.writerow([epoch, f"{tot / n:.4f}", f"{miou_obj:.4f}", f"{miou_all:.4f}", f"{mins:.2f}"] +
                    [f"{v:.4f}" for v in iou])
        log.flush()
        state = {"model": net.state_dict(), "cfg": model.cfg, "classes": classes, "epoch": epoch,
                 "miou_objects": float(miou_obj), "iou": iou.tolist(), "run": run}
        torch.save(state, ck_dir / "last.pt")
        if miou_obj > best:
            best = miou_obj
            torch.save(state, ck_dir / "best.pt")
        tmp = ck_dir / "resume.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "ema": ema.model.state_dict() if ema else None,
                    "ema_n": ema.n if ema else 0, "epoch": epoch, "best": float(best), "total_steps": steps}, tmp)
        tmp.replace(ck_dir / "resume.pt")
    log.close()
    print(f"done. best mIoU (objects) {best:.3f} -> {ck_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
