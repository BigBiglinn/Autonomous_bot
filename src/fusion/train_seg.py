"""Train the camera seg net (fusion side task, step 1). Run from the repo root:

    python -m src.fusion.train_seg --max-train 50 --max-val 20 --epochs 1 --epoch-size 200   # smoke test
    python -m src.fusion.train_seg                                                            # full run

Each epoch draws --epoch-size random (frame, camera) images from the train cache.
Val = a fixed, evenly spaced set of --val-images val images; reports IoU per class.
Writes outputs/checkpoints/seg_<run>/{best,last}.pt and outputs/logs/seg_<run>/train_log.csv
"""
import argparse
import csv
import json
import time
from datetime import datetime

import numpy as np
import torch
from torch.nn import functional as F

from src.config import project_path
from src.fusion.projection import IGNORE, NUM_SEG
from src.fusion.seg_data import CameraSegDataset
from src.models.camera_encoder import CameraSegNet, count_macs


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--epoch-size", type=int, default=24000, help="images per epoch")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-train", type=int, help="first N train frames only")
    ap.add_argument("--max-val", type=int, help="first N val frames only")
    ap.add_argument("--val-images", type=int, default=1500)
    ap.add_argument("--min-weight", type=float, default=0.3, help="class loss weight floor (background)")
    ap.add_argument("--max-weight", type=float, default=2.0,
                    help="class loss weight cap; v1 used 5 and painted walls as trailer")
    ap.add_argument("--run-name")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def class_weights(ds, n=600, seed=0, lo=0.3, hi=2.0):
    """Softened median-frequency balancing (square root) from n random training labels.
    Plain median-frequency pushed background to ~0.05 and rare classes to 10, which
    makes the net paint objects everywhere; the square root keeps it milder."""
    rng = np.random.default_rng(seed)
    counts = np.zeros(NUM_SEG, np.float64)
    for k in rng.choice(len(ds), size=min(n, len(ds)), replace=False):
        i, c = divmod(int(k), len(ds.cameras))
        lab = ds.label(i, c)
        counts += np.bincount(lab[lab != IGNORE].ravel(), minlength=NUM_SEG)[:NUM_SEG]
    freq = counts / counts.sum()
    w = np.where(freq > 0, np.sqrt(np.median(freq[freq > 0]) / np.maximum(freq, 1e-12)), 1.0)
    return np.clip(w, lo, hi), freq


@torch.no_grad()
def evaluate(model, dl, device, amp_dtype):
    model.eval()
    inter = np.zeros(NUM_SEG)
    union = np.zeros(NUM_SEG)
    for img, lab in dl:
        img, lab = img.to(device, non_blocking=True), lab.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(img).argmax(1)
        valid = lab != IGNORE
        p, t = pred[valid], lab[valid]
        for c in range(NUM_SEG):
            pc, tc = p == c, t == c
            inter[c] += (pc & tc).sum().item()
            union[c] += (pc | tc).sum().item()
    model.train()
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    return iou


def main():
    args = parse_args()
    device = torch.device(args.device)
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    train_ds = CameraSegDataset("train", augment=True, max_frames=args.max_train)
    val_ds = CameraSegDataset("val", augment=False, max_frames=args.max_val)
    classes = ["background"] + train_ds.classes
    vidx = np.linspace(0, len(val_ds) - 1, min(args.val_images, len(val_ds))).astype(int)
    val_sub = torch.utils.data.Subset(val_ds, vidx.tolist())
    epoch_size = min(args.epoch_size, len(train_ds))
    sampler = torch.utils.data.RandomSampler(train_ds, num_samples=epoch_size)
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    train_dl = torch.utils.data.DataLoader(train_ds, args.batch_size, sampler=sampler,
                                           drop_last=True, **kw)
    val_dl = torch.utils.data.DataLoader(val_sub, args.batch_size, shuffle=False, **kw)

    w, freq = class_weights(train_ds, lo=args.min_weight, hi=args.max_weight)
    print("class pixel share / loss weight:")
    for c, f, wc in zip(classes, freq, w):
        print(f"  {c:<22}{f:8.4f}  {wc:6.2f}")

    model = CameraSegNet(NUM_SEG).to(device)
    print(f"seg net: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params, "
          f"{count_macs(model) / 1e9:.2f} GMAC per image, x6 cameras = {6 * count_macs(model) / 1e9:.1f} GMAC")
    print(f"train {len(train_ds)} images ({epoch_size}/epoch), val {len(val_sub)} images")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                                pct_start=0.2, div_factor=10, final_div_factor=100)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    weight = torch.tensor(w, dtype=torch.float32, device=device)

    run = "seg_" + (args.run_name or datetime.now().strftime("%m%d_%H%M"))
    ck_dir = project_path(f"outputs/checkpoints/{run}")
    log_dir = project_path(f"outputs/logs/{run}")
    ck_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (ck_dir / "args.json").write_text(json.dumps(vars(args), indent=1))
    log = open(log_dir / "train_log.csv", "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["epoch", "loss", "miou_objects", "miou_all", "min_per_epoch"] + classes)

    best = -1.0
    for epoch in range(args.epochs):
        t0, tot, n = time.time(), 0.0, 0
        for step, (img, lab) in enumerate(train_dl):
            img, lab = img.to(device, non_blocking=True), lab.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(img)
            loss = F.cross_entropy(logits.float(), lab, weight=weight, ignore_index=IGNORE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + loss.item(), n + 1
            if step % 200 == 0:
                print(f"  ep {epoch} step {step}/{len(train_dl)} loss {tot / n:.3f}")
        iou = evaluate(model, val_dl, device, amp_dtype)
        miou_obj, miou_all = np.nanmean(iou[1:]), np.nanmean(iou)
        mins = (time.time() - t0) / 60
        print(f"epoch {epoch}: loss {tot / n:.3f} | mIoU objects {miou_obj:.3f} (all {miou_all:.3f}) | {mins:.1f} min")
        print("  " + "  ".join(f"{c[:6]} {v:.2f}" for c, v in zip(classes, iou)))
        wr.writerow([epoch, f"{tot / n:.4f}", f"{miou_obj:.4f}", f"{miou_all:.4f}", f"{mins:.2f}"] +
                    [f"{v:.4f}" for v in iou])
        log.flush()
        state = {"model": model.state_dict(), "cfg": model.cfg, "classes": classes, "epoch": epoch,
                 "miou_objects": float(miou_obj), "iou": iou.tolist(), "run": run}
        torch.save(state, ck_dir / "last.pt")
        if miou_obj > best:
            best = miou_obj
            torch.save(state, ck_dir / "best.pt")
    log.close()
    print(f"done. best mIoU (objects) {best:.3f} -> {ck_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
