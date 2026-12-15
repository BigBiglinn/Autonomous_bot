"""Train PointPillars (centre head) on KITTI or nuScenes. Run from the repo root:

    python -m src.training.train --overfit 16 --epochs 60    # sanity check, ~5 min: loss should collapse
    python -m src.training.train --dataset nuscenes --overfit 8 --epochs 60 --batch-size 2
    python -m src.training.train --dataset nuscenes          # trains on the cache (configs/dataset.yaml nuscenes)
    python -m src.training.train --max-train 200 --max-val 100 --epochs 2   # smoke test
    python -m src.training.train                             # full run (configs/training.yaml)
    python -m src.training.train --resume outputs/checkpoints/<run>/last.pt

Writes:
    outputs/checkpoints/<run>/{last,best}.pt
    outputs/logs/<run>/train_log.csv        (one row per epoch)
    outputs/metrics/<run>.json              (final + best val metrics)
"""
import argparse
import csv
import json
import time
from datetime import datetime

import torch

from src.config import load_config, project_path, set_overrides
from src.models.pointpillars import PointPillars, count_params_and_macs
from src.training.targets import detection_loss
from src.training.cbgs import ClassBalancedSampler
from src.training.nuscenes_torch import NuScenesDetection
from src.training.torch_dataset import KittiDetection, collate, to_device
from src.training.validate import format_metrics, run_eval


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kitti", "nuscenes"], help="default: training.yaml dataset")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--max-train", type=int, help="use only the first N train frames")
    ap.add_argument("--max-val", type=int, help="use only the first N val frames")
    ap.add_argument("--overfit", type=int, help="train AND eval on the same N train frames, no augmentation")
    ap.add_argument("--resume", type=str)
    ap.add_argument("--init-from", type=str, metavar="CKPT",
                    help="start from another run's weights (fresh optimizer/schedule); a PFN with more\n"
                         "input channels (painted points) gets the extra columns zero-initialised")
    ap.add_argument("--run-name", type=str)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="FILE.KEY=VALUE",
                    help='config override, repeatable, e.g. --set "model.backbone.layer_nums=[3,3,3]"')
    ap.add_argument("--macs-only", action="store_true", help="print params/GMACs for this config and exit")
    return ap.parse_args()


def git_state():
    import subprocess
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           cwd=project_path(".")).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, cwd=project_path(".")).stdout.strip()
        return {"commit": h or None, "dirty": bool(dirty)}
    except Exception:
        return {"commit": None, "dirty": None}


def make_loader(ds, batch_size, workers, shuffle, sampler=None):
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
        num_workers=workers, collate_fn=collate, pin_memory=torch.cuda.is_available(),
        drop_last=shuffle and len(ds) > batch_size, persistent_workers=workers > 0)


def init_weights(model, path):
    """Copy weights from a checkpoint. Shapes must match, except the PFN conv: a painted
    model (5 point cols + 11 seg scores + 5 decorations = 21) loaded from a LiDAR-only one
    (5 + 5 = 10) keeps the old columns in place and starts the seg-score columns at zero,
    so epoch 0 behaves exactly like the source model."""
    src = torch.load(path, map_location="cpu", weights_only=False)["model"]
    dst = model.state_dict()
    for k, v in src.items():
        if k not in dst:
            raise KeyError(f"--init-from: {k} not in this model")
        if v.shape == dst[k].shape:
            dst[k] = v
        elif k.endswith("pfn.conv.weight") and v.shape[0] == dst[k].shape[0]:
            ci, co = v.shape[1], dst[k].shape[1]
            w = torch.zeros_like(dst[k])
            w[:, :5] = v[:, :5]                       # x, y, z, intensity, dt
            w[:, co - (ci - 5):] = v[:, 5:]           # pillar-mean / centre offsets
            dst[k] = w
            print(f"init-from: {k} {tuple(v.shape)} -> {tuple(w.shape)}, new columns zero")
        else:
            raise ValueError(f"--init-from: shape mismatch at {k}: {tuple(v.shape)} vs {tuple(dst[k].shape)}")
    missing = [k for k in dst if k not in src]
    if missing:
        raise KeyError(f"--init-from: checkpoint lacks {missing[:5]}")
    model.load_state_dict(dst)
    print(f"init-from: loaded {path}")


def main():
    args = parse_args()
    ck = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not args.set:
            args.set = ck.get("overrides", [])     # resume with the run's own config
    set_overrides(args.set)
    if args.set:
        print("overrides: " + "  ".join(args.set))
    tcfg, mcfg = load_config("training"), load_config("model")
    dataset = args.dataset or (ck or {}).get("dataset") or tcfg.get("dataset", "kitti")
    ncfg = tcfg.get("nuscenes", {}) if dataset == "nuscenes" else {}
    epochs = args.epochs or ncfg.get("epochs") or tcfg["epochs"]
    bs = args.batch_size or ncfg.get("batch_size") or tcfg["batch_size"]
    lr = args.lr or ncfg.get("lr") or tcfg["optimizer"]["lr"]
    workers = tcfg["num_workers"] if args.workers is None else args.workers
    eval_every = args.eval_every or ncfg.get("eval_every") or tcfg["eval_every"]
    device = torch.device(args.device)
    amp_dtype = None
    if device.type == "cuda" and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    Det = NuScenesDetection if dataset == "nuscenes" else KittiDetection
    if args.overfit:
        train_ds = Det("train", augment=False, max_frames=args.overfit)
        val_ds = Det("train", augment=False, max_frames=args.overfit)
    else:
        train_ds = Det("train", augment=True, max_frames=args.max_train)
        val_ds = Det("val", augment=False, max_frames=args.max_val)
    mcfg = train_ds.model_cfg                     # nuScenes: 10 classes, velocity, 10 pillar features
    class_range = ([train_ds.class_range[c] for c in train_ds.classes]
                   if dataset == "nuscenes" else None)
    sampler = None
    if dataset == "nuscenes" and ncfg.get("cbgs") and not args.overfit:
        sampler = ClassBalancedSampler(train_ds.class_frame_sets(),
                                       ncfg.get("epoch_size") or len(train_ds))
    gt_fade_epoch = epochs - (ncfg.get("gt_sampling", {}).get("fade_epochs", 0)
                              if getattr(train_ds, "gt_sampler", None) is not None else 0)
    if getattr(train_ds, "gt_sampler", None) is not None and ck is not None and ck["epoch"] + 1 >= gt_fade_epoch:
        train_ds.gt_sampling = False
    train_dl = make_loader(train_ds, bs, workers, shuffle=True, sampler=sampler)
    val_dl = make_loader(val_ds, bs, workers, shuffle=False)

    if ck is not None:
        # the LR schedule was built for the original run's length, so keep it
        orig = ck.get("epochs") or ck["scheduler"]["total_steps"] // len(train_dl)
        if args.epochs and args.epochs != orig:
            print(f"note: --epochs {args.epochs} ignored on resume; keeping the original run's {orig}")
        epochs = orig

    model = PointPillars(mcfg, train_ds.pc_range, train_ds.pillar["size"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tcfg["optimizer"]["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_dl),
                                                pct_start=0.4, div_factor=10, final_div_factor=100)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    if args.init_from and ck is None:
        init_weights(model, args.init_from)
    start_epoch, best = 0, -1.0
    run = args.run_name or (("overfit_" if args.overfit else "pp_") + dataset
                            + datetime.now().strftime("_%m%d_%H%M"))
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch, best, run = ck["epoch"] + 1, ck.get("best_map", -1.0), ck.get("run", run)

    ck_dir = project_path(f"outputs/checkpoints/{run}"); ck_dir.mkdir(parents=True, exist_ok=True)
    log_dir = project_path(f"outputs/logs/{run}"); log_dir.mkdir(parents=True, exist_ok=True)
    met_dir = project_path("outputs/metrics"); met_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train_log.csv"

    first = to_device(collate([train_ds[0]]), device)
    params, macs = count_params_and_macs(model, first)
    model.train()
    print(f"run {run} | device {device} amp={amp_dtype} | train {len(train_ds)} val {len(val_ds)} frames"
          f" | {len(train_dl)} it/epoch, batch {bs}, lr {lr}, {epochs} epochs"
          + (" | CBGS" if sampler is not None else "")
          + (f" | GT-sampling until epoch {gt_fade_epoch}" if getattr(train_ds, "gt_sampling", False) else ""))
    print(f"model: {params / 1e6:.2f} M params, {macs / 1e9:.1f} GMACs/frame ({2 * macs / 1e9:.1f} GOPs)")
    if args.macs_only:
        return
    meta = {"run": run, "started": datetime.now().isoformat(timespec="seconds"), "git": git_state(),
            "overrides": args.set, "init_from": args.init_from, "dataset": dataset, "epochs": epochs, "batch_size": bs, "lr": lr,
            "train_frames": len(train_ds), "val_frames": len(val_ds),
            "params_M": round(params / 1e6, 3), "GMACs_per_frame": round(macs / 1e9, 2),
            "pc_range": list(train_ds.pc_range), "pillar": train_ds.pillar, "model_cfg": mcfg,
            "torch": torch.__version__}
    if dataset == "nuscenes":
        meta["nsweeps"] = train_ds.cache.nsweeps
        meta["cache"] = {k: train_ds.cache.meta.get(k) for k in ("version", "builder_version", "settings")}
    with open(ck_dir / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    fields = ["epoch", "loss", "hm_loss", "reg_loss", "lr", "epoch_time_s", "val_mAP",
              *[f"val_AP_{c}" for c in model.classes]]
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    def save(path, epoch, metrics=None):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "epoch": epoch, "epochs": epochs, "best_map": best, "run": run,
                    "model_cfg": mcfg, "pc_range": model.pc_range, "pillar_size": model.pillar_size,
                    "dataset": dataset, "overrides": args.set,
                    "metrics": metrics}, path)

    res = None
    for epoch in range(start_epoch, epochs):
        if getattr(train_ds, "gt_sampling", False) and epoch >= gt_fade_epoch:
            print(f"epoch {epoch}: GT-sampling off for the last {epochs - epoch} epochs")
            train_ds.gt_sampling = False          # workers hold a copy, so rebuild the loader
            train_dl = make_loader(train_ds, bs, workers, shuffle=True, sampler=sampler)
        if sampler is not None:
            sampler.set_epoch(epoch)
        t0 = time.time()
        tot = hm_tot = reg_tot = 0.0
        n = 0
        for it, batch in enumerate(train_dl):
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(batch)
            loss, parts = detection_loss(out, batch, tcfg["loss"]["reg_weight"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["optimizer"]["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); hm_tot += parts["hm"]; reg_tot += parts["reg"]; n += 1
            if it % 50 == 0:
                print(f"  ep {epoch} it {it}/{len(train_dl)} loss {loss.item():.3f} "
                      f"(hm {parts['hm']:.3f} reg {parts['reg']:.3f}) lr {sched.get_last_lr()[0]:.2e}")
        dt = time.time() - t0
        row = {"epoch": epoch, "loss": tot / n, "hm_loss": hm_tot / n, "reg_loss": reg_tot / n,
               "lr": sched.get_last_lr()[0], "epoch_time_s": round(dt, 1)}
        print(f"epoch {epoch}: loss {tot / n:.3f}  ({dt:.0f} s)")

        if (epoch + 1) % eval_every == 0 or epoch == epochs - 1:
            res, _ = run_eval(model, val_dl, device, mcfg["decode"],
                              tcfg["eval_distance_thresholds"], amp_dtype, class_range)
            print(format_metrics(res))
            row["val_mAP"] = res["mAP"]
            for c in model.classes:
                row[f"val_AP_{c}"] = res[c]["mean"]
            if res["mAP"] > best:
                best = res["mAP"]
                save(ck_dir / "best.pt", epoch, res)
        save(ck_dir / "last.pt", epoch, res)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in fields])

    summary = {"run": run, "dataset": dataset, "epochs": epochs, "train_frames": len(train_ds), "val_frames": len(val_ds),
               "params_M": params / 1e6, "GMACs_per_frame": macs / 1e9, "best_val_mAP": best,
               "final_metrics": res,
               "metric": "BEV centre-distance AP (R40), thresholds "
                         f"{tcfg['eval_distance_thresholds']} m; not KITTI 3D-IoU AP"
                         + ("; nuScenes class ranges applied, approximates devkit mAP (no NDS)"
                            if dataset == "nuscenes" else "")}
    with open(met_dir / f"{run}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done. checkpoints in {ck_dir}, log {log_path}")


if __name__ == "__main__":   # needed on Windows for DataLoader workers
    main()
