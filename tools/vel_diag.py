"""Velocity diagnostic: is the velocity head wrong (sign / frame / scale) or just not learned?

    python -m tools.vel_diag --ckpt outputs/checkpoints/A_ref_10sw_lr2e-3/best.pt --frames 150

Runs on CPU by default so it can run while training uses the GPU.
Matches predictions to GT (same class, BEV centre within 2 m, greedy by score),
all in the LiDAR frame (no global transform involved), and compares velocities:
  err_pred    mean |v_pred - v_gt|         (what the devkit's AVE measures)
  err_zero    mean |0 - v_gt|              (baseline: predict "standing still")
  err_neg     mean |-v_pred - v_gt|        (sign flip?)
  err_swap    mean |(vy, vx) - v_gt|       (x/y swap?)
  cos         mean cosine(v_pred, v_gt) on moving GT (|v| > 1 m/s): ~+1 good, ~-1 flipped, ~0 random
  ratio       median |v_pred| / |v_gt| on moving GT: ~1 good, ~0 not learned
"""
import argparse

import numpy as np
import torch

from src.config import load_config, set_overrides
from src.inference.predict import load_model
from src.training.nuscenes_torch import NuScenesDetection, within_class_range
from src.training.targets import decode
from src.training.torch_dataset import collate, to_device


def gt_with_velocity(ds, i):
    """Same GT filter as NuScenesDetection (eval branch), but keeping velocity."""
    s = ds.cache[i]
    keep = np.isin(s["gt_names"], ds.classes)
    keep &= (s["gt_num_lidar_pts"] + s["gt_num_radar_pts"]) > 0
    keep &= within_class_range(s["gt_boxes"], s["gt_names"], ds.class_range)
    labels = np.array([ds.classes.index(n) for n in s["gt_names"][keep]], dtype=np.int64)
    return s["gt_boxes"][keep], s["gt_velocity"][keep], labels


def match(det, gb, gl, thr=2.0):
    pairs = []
    used = np.zeros(len(gb), bool)
    for j in np.argsort(-det["scores"]):
        same = np.flatnonzero((gl == det["labels"][j]) & ~used)
        if not len(same):
            continue
        d = np.hypot(*(gb[same, :2] - det["boxes"][j, :2]).T)
        k = int(np.argmin(d))
        if d[k] <= thr:
            used[same[k]] = True
            pairs.append((j, same[k]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    device = torch.device(args.device)
    model, ck = load_model(args.ckpt, device)
    set_overrides(ck.get("overrides", []))
    if not model.velocity:
        raise SystemExit("this checkpoint has no velocity head")
    ds = NuScenesDetection("val", augment=False, ds_cfg=load_config("dataset"))
    step = max(1, len(ds) // args.frames)            # spread over the val scenes
    idx = list(range(0, len(ds), step))[:args.frames]
    print(f"{len(idx)} val frames, {args.ckpt}, device {device}")

    rows = []   # class, vgt(2), vpred(2)
    with torch.no_grad():
        for n, i in enumerate(idx):
            batch = to_device(collate([ds[i]]), device)
            det = decode(model(batch), model.pc_range, model.pillar_size, model.out_stride,
                         args.score, 300)[0]
            gb, gv, gl = gt_with_velocity(ds, i)
            for j, k in match(det, gb, gl):
                if np.all(np.isfinite(gv[k])):
                    rows.append((gl[k], *gv[k], *det["velocity"][j]))
            if n % 25 == 0:
                print(f"  {n}/{len(idx)}")
    if not rows:
        raise SystemExit("no matched boxes with known velocity")
    a = np.array(rows, np.float64)
    cls, vg, vp = a[:, 0].astype(int), a[:, 1:3], a[:, 3:5]

    def stats(m):
        g, p = vg[m], vp[m]
        sg = np.linalg.norm(g, axis=1)
        mov = sg > 1.0
        out = {"n": int(m.sum()), "n_moving": int(mov.sum()),
               "|v_gt|": sg.mean(), "|v_pred|": np.linalg.norm(p, axis=1).mean(),
               "err_pred": np.linalg.norm(p - g, axis=1).mean(),
               "err_zero": sg.mean(),
               "err_neg": np.linalg.norm(-p - g, axis=1).mean(),
               "err_swap": np.linalg.norm(p[:, ::-1] - g, axis=1).mean()}
        if mov.any():
            sp = np.linalg.norm(p[mov], axis=1)
            out["cos"] = float(np.mean((p[mov] * g[mov]).sum(1) / (sp * sg[mov] + 1e-9)))
            out["ratio"] = float(np.median(sp / sg[mov]))
        return out

    keys = ["n", "n_moving", "|v_gt|", "|v_pred|", "err_pred", "err_zero", "err_neg", "err_swap", "cos", "ratio"]
    print("\n" + f"{'class':<22}" + "".join(f"{k:>10}" for k in keys))
    groups = [("ALL", np.ones(len(cls), bool))] + [(c, cls == i) for i, c in enumerate(model.classes)]
    for name, m in groups:
        if not m.any():
            continue
        s = stats(m)
        print(f"{name:<22}" + "".join(
            f"{s[k]:>10d}" if isinstance(s.get(k), int) else
            (f"{s[k]:>10.3f}" if k in s else f"{'-':>10}") for k in keys))
    print("\nread it as: err_pred < err_zero and cos ~ +1 -> fine; cos ~ -1 / err_neg small -> sign flip;"
          "\nerr_swap small -> x/y swap; ratio ~ 0 and cos ~ 0 -> head never learned velocity.")


if __name__ == "__main__":
    main()
