"""Run a trained checkpoint on ONE new LiDAR frame and save the centre-head heatmaps.

Works on any KITTI-format .bin (float32 x, y, z, intensity). If a KITTI calib + image
sit next to it (or are passed in), the scan is cut to the camera FOV like in training
and the detections are also drawn on the photo.

From the repo root:
    python -m src.inference.heatmap --ckpt outputs/checkpoints/pp_kitti_full/best.pt ^
        --bin data/kitti/testing/velodyne/000123.bin

Output: outputs/visualizations/heatmap_<run>/<frame>_heatmap.png (+ _camera.png)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import load_config, project_path
from src.inference.predict import load_model
from src.preprocessing.lidar import crop_to_range, load_kitti_bin, points_to_pillars, remove_close
from src.training.dataset import KittiCalib, fov_filter, png_size
from src.training.targets import decode
from src.visualization.bev import plot_bev

CLASS_COLORS = {"Car": "red", "Pedestrian": "cyan", "Cyclist": "yellow"}


def find_sidecar(bin_path: Path, folder: str, ext: str):
    """data/kitti/<split>/velodyne/000123.bin -> data/kitti/<split>/<folder>/000123<ext>."""
    p = bin_path.parent.parent / folder / (bin_path.stem + ext)
    return p if p.exists() else None


def box_corners_3d(b):
    """(7,) LiDAR box -> (8, 3) corners."""
    x, y, z, dx, dy, dz, yaw = b
    xs = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * dx / 2
    ys = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * dy / 2
    zs = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * dz / 2
    c, s = np.cos(yaw), np.sin(yaw)
    return np.c_[x + c * xs - s * ys, y + s * xs + c * ys, z + zs]


def project(calib, pts):
    rect = calib.lidar_to_rect(pts.astype(np.float64))
    img = np.c_[rect, np.ones(len(rect))] @ calib.P2.T
    return img[:, :2] / img[:, 2:3], img[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bin", required=True, help="KITTI-format LiDAR scan (.bin)")
    ap.add_argument("--calib", help="KITTI calib .txt (auto-found next to the .bin if omitted)")
    ap.add_argument("--image", help="matching camera .png (auto-found if omitted)")
    ap.add_argument("--no-fov", action="store_true", help="use the full 360 scan (model was trained on camera FOV only)")
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, ck = load_model(args.ckpt, device)
    pc_range, pillar = model.pc_range, ck["pillar_size"]
    pre = load_config("preprocessing")

    bin_path = Path(args.bin)
    calib_path = Path(args.calib) if args.calib else find_sidecar(bin_path, "calib", ".txt")
    image_path = Path(args.image) if args.image else find_sidecar(bin_path, "image_2", ".png")
    calib = KittiCalib(calib_path) if calib_path else None

    pts = load_kitti_bin(bin_path)
    if calib is not None and image_path is not None and not args.no_fov:
        pts = fov_filter(pts, calib, png_size(image_path))
    elif not args.no_fov:
        print("no calib/image found -> using the full scan; expect extra false positives "
              "behind the sensor (training only saw the front camera FOV)")
    pts = crop_to_range(pts, pc_range)
    pts = remove_close(pts, pre.get("min_range", 1.0))

    pp = pre.get("pillar", {})
    pillars, coords, num = points_to_pillars(pts, pc_range, pillar,
                                             pp.get("max_points_per_pillar", 32),
                                             pp.get("max_pillars", 12000))
    batch = {"batch_size": 1,
             "pillars": torch.from_numpy(pillars).to(device),
             "num_points": torch.from_numpy(num.astype(np.int64)).to(device),
             "coords": torch.from_numpy(np.c_[np.zeros(len(coords)), coords].astype(np.int64)).to(device)}

    with torch.no_grad():
        out = model(batch)
    det = decode(out, pc_range, pillar, model.out_stride, args.score,
                 ck["model_cfg"]["decode"]["max_detections"])[0]
    hm = torch.sigmoid(out["heatmap"].float())[0].cpu().numpy()   # (C, H, W), rows = y, cols = x
    names = [model.classes[l] for l in det["labels"]]

    out_dir = project_path(f"outputs/visualizations/heatmap_{ck['run']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    extent = [pc_range[0], pc_range[3], pc_range[1], pc_range[4]]

    # ---- BEV: combined heatmap + one panel per class
    n = len(model.classes)
    fig, axes = plt.subplots(1, n + 1, figsize=(6 * (n + 1), 6.4))
    ax = axes[0]
    ax.scatter(pts[:, 0], pts[:, 1], s=0.2, c="white", alpha=0.5)
    im = ax.imshow(hm.max(0), origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=1, alpha=0.85)
    ax.set_facecolor("black")
    for b, nm, s in zip(det["boxes"], names, det["scores"]):
        plot_bev(None, [b], names=[f"{nm[:3]} {s:.2f}"], color=CLASS_COLORS.get(nm, "lime"), ax=ax)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_title(f"{bin_path.stem}: max heatmap + detections (score >= {args.score})")
    for i, cls in enumerate(model.classes):
        a = axes[i + 1]
        a.imshow(hm[i], origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=1)
        a.set_title(f"{cls}  (peak {hm[i].max():.2f})")
        a.set_xlabel("x forward (m)"); a.set_aspect("equal")
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="centre probability")
    hm_path = out_dir / f"{bin_path.stem}_heatmap.png"
    fig.savefig(hm_path, dpi=110, bbox_inches="tight"); plt.close(fig)
    print(f"heatmap  -> {hm_path}")

    # ---- camera photo with projected 3D boxes (display only, model never sees it)
    if calib is not None and image_path is not None:
        img = plt.imread(image_path)
        fig, ax = plt.subplots(figsize=(14, 4.6))
        ax.imshow(img)
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]
        for b, nm, s in zip(det["boxes"], names, det["scores"]):
            uv, depth = project(calib, box_corners_3d(b))
            if (depth <= 0).any():
                continue
            col = CLASS_COLORS.get(nm, "lime")
            for i, j in edges:
                ax.plot(uv[[i, j], 0], uv[[i, j], 1], "-", color=col, lw=1.2, clip_on=True)
            tx = np.clip(uv[:, 0].min(), 2, img.shape[1] - 80)
            ty = np.clip(uv[:, 1].min() - 3, 12, img.shape[0] - 4)
            ax.text(tx, ty, f"{nm} {s:.2f}", color=col, fontsize=8, clip_on=True,
                    bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))
        ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0); ax.axis("off")
        cam_path = out_dir / f"{bin_path.stem}_camera.png"
        fig.savefig(cam_path, dpi=110, bbox_inches="tight"); plt.close(fig)
        print(f"camera   -> {cam_path}")

    print(f"{len(det['boxes'])} detections: " +
          ", ".join(f"{c}={names.count(c)}" for c in model.classes))


if __name__ == "__main__":
    main()
