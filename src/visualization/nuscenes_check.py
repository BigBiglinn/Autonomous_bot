"""Visual check of the nuScenes cache: if the transforms are right, boxes sit on the
point clusters in BEV, and lidar points / box outlines line up with the camera images.

    python -m src.visualization.nuscenes_check --split val --index 0 5 20
Writes outputs/figures/nuscenes_check_<split>_<index>.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import project_path  # noqa: E402
from src.data.nuscenes_dataset import NuScenesCache, project_to_camera  # noqa: E402

COLORS = {"car": "tab:orange", "truck": "tab:brown", "construction_vehicle": "gold", "bus": "tab:red",
          "trailer": "tab:pink", "barrier": "tab:gray", "motorcycle": "tab:purple",
          "bicycle": "tab:olive", "pedestrian": "tab:blue", "traffic_cone": "tab:cyan"}


def box_corners(b):
    """(8, 3) corners of x, y, z, dx, dy, dz, yaw. 0-3 bottom, 4-7 top."""
    x, y, z, l, w, h, yaw = b[:7]
    xs = np.array([1, 1, -1, -1]) * l / 2
    ys = np.array([1, -1, -1, 1]) * w / 2
    c, s = np.cos(yaw), np.sin(yaw)
    px, py = x + c * xs - s * ys, y + s * xs + c * ys
    bottom = np.c_[px, py, np.full(4, z - h / 2)]
    top = np.c_[px, py, np.full(4, z + h / 2)]
    return np.r_[bottom, top]


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def plot_sample(s, cameras, out_path, bev_range=51.2):
    fig = plt.figure(figsize=(22, 12))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.6, 1, 1, 1])

    # ---- BEV
    ax = fig.add_subplot(gs[:, 0])
    p = s["points"]
    sel = (np.abs(p[:, 0]) < bev_range) & (np.abs(p[:, 1]) < bev_range)
    ax.scatter(p[sel, 0], p[sel, 1], s=0.05, c=p[sel, 4], cmap="viridis_r", alpha=0.6)
    for b, v, n in zip(s["gt_boxes"], s["gt_velocity"], s["gt_names"]):
        c = box_corners(b)[[0, 1, 2, 3, 0], :2]
        col = COLORS.get(str(n), "k")
        ax.plot(c[:, 0], c[:, 1], color=col, lw=1)
        ax.plot([b[0], b[0] + np.cos(b[6]) * b[3] / 2], [b[1], b[1] + np.sin(b[6]) * b[3] / 2],
                color=col, lw=1)                                   # heading
        if np.all(np.isfinite(v)) and np.hypot(*v) > 0.5:
            ax.arrow(b[0], b[1], v[0], v[1], color="r", width=0.05, head_width=0.6)   # 1 s of motion
    ax.set_xlim(-bev_range, bev_range); ax.set_ylim(-bev_range, bev_range)
    # nuScenes LIDAR_TOP frame: y points forward, x to the right (not KITTI's x-forward)
    ax.set_aspect("equal"); ax.set_xlabel("x right (m)"); ax.set_ylabel("y forward (m)")
    ax.set_title(f"{s['scene']} {s['location']}  {len(p)} pts / {s['num_sweeps']} sweeps\n"
                 f"{len(s['gt_boxes'])} boxes (colour = class, red arrow = velocity, dots by sweep age)")

    # ---- cameras
    order = [5, 0, 1, 4, 3, 2]          # FRONT_LEFT FRONT FRONT_RIGHT / BACK_LEFT BACK BACK_RIGHT
    key = s["points"][s["points"][:, 4] == 0]
    for slot, ci in enumerate(order):
        ax = fig.add_subplot(gs[slot // 3, 1 + slot % 3])
        img = s["images"][ci]
        ax.imshow(img)
        K, T, size = s["cam_intrinsic"][ci], s["lidar_to_cam"][ci], s["cam_size"]
        u, v, d, m = project_to_camera(key[:, :3].astype(np.float64), K, T, size)
        ax.scatter(u[m], v[m], c=d[m], s=0.4, cmap="jet_r", vmin=0, vmax=50)
        for b, n in zip(s["gt_boxes"], s["gt_names"]):
            c = box_corners(b)
            cu, cv, cd, _ = project_to_camera(c, K, T, (1e9, 1e9))
            if (cd > 0.5).all() and np.hypot(b[0], b[1]) < 60:
                inside = (cu > 0) & (cu < size[0]) & (cv > 0) & (cv < size[1])
                if inside.any():
                    for a, e in EDGES:
                        ax.plot([cu[a], cu[e]], [cv[a], cv[e]], color=COLORS.get(str(n), "k"), lw=0.8)
        ax.set_xlim(0, size[0]); ax.set_ylim(size[1], 0)
        ax.set_title(cameras[ci], fontsize=9); ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--version")
    ap.add_argument("--index", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    ds = NuScenesCache(args.split, version=args.version, load_images=True)
    out_dir = project_path("outputs/figures"); out_dir.mkdir(parents=True, exist_ok=True)
    for i in args.index:
        s = ds[i]
        path = out_dir / f"nuscenes_check_{args.split}_{i}.png"
        plot_sample(s, ds.cameras, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
