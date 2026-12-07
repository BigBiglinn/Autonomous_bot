"""Live demo: step through new KITTI frames the model never trained on.

Each frame shows: the camera photo with predicted 3D boxes (top), the LiDAR
bird's-eye view with boxes (bottom left) and the centre-head heatmap (bottom right).

From the repo root:
    python -m src.inference.demo
    python -m src.inference.demo --num 30 --seed 7          # different random frames
    python -m src.inference.demo --save                       # also write PNGs + demo.gif (backup)

Keys:  right / space = next   left = previous   a = autoplay on/off   q = quit
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.config import load_config, project_path
from src.inference.heatmap import CLASS_COLORS, box_corners_3d, find_sidecar, project
from src.inference.predict import load_model
from src.preprocessing.lidar import crop_to_range, load_kitti_bin, points_to_pillars, remove_close
from src.training.dataset import KittiCalib, fov_filter, png_size
from src.training.targets import decode
from src.visualization.bev import box_corners_bev

EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]


class Runner:
    def __init__(self, ckpt, device, score):
        self.device = torch.device(device)
        self.model, self.ck = load_model(ckpt, self.device)
        self.pre = load_config("preprocessing")
        self.score = score

    def __call__(self, bin_path: Path):
        m, pre = self.model, self.pre
        calib_p = find_sidecar(bin_path, "calib", ".txt")
        img_p = find_sidecar(bin_path, "image_2", ".png")
        calib = KittiCalib(calib_p) if calib_p else None
        pts = load_kitti_bin(bin_path)
        if calib is not None and img_p is not None:
            pts = fov_filter(pts, calib, png_size(img_p))
        pts = crop_to_range(pts, m.pc_range)
        pts = remove_close(pts, pre.get("min_range", 1.0))
        pp = pre["pillar"]
        pillars, coords, num = points_to_pillars(pts, m.pc_range, m.pillar_size,
                                                 pp["max_points_per_pillar"], pp["max_pillars"])
        batch = {"batch_size": 1,
                 "pillars": torch.from_numpy(pillars).to(self.device),
                 "num_points": torch.from_numpy(num.astype(np.int64)).to(self.device),
                 "coords": torch.from_numpy(np.c_[np.zeros(len(coords)), coords]
                                            .astype(np.int64)).to(self.device)}
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = m(batch)
        det = decode(out, m.pc_range, m.pillar_size, m.out_stride, self.score,
                     self.ck["model_cfg"]["decode"]["max_detections"])[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        hm = torch.sigmoid(out["heatmap"].float())[0].max(0).values.cpu().numpy()
        names = [m.classes[l] for l in det["labels"]]
        img = None
        if img_p is not None:
            import matplotlib.pyplot as plt
            img = plt.imread(img_p)
        return dict(fid=bin_path.stem, pts=pts, hm=hm, det=det, names=names,
                    calib=calib, img=img, ms=ms)


def draw(fig, r, pc_range, idx, total):
    fig.clf()
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.35], hspace=0.12, wspace=0.08)
    ax_cam = fig.add_subplot(gs[0, :])
    ax_bev = fig.add_subplot(gs[1, 0])
    ax_hm = fig.add_subplot(gs[1, 1])
    det, names = r["det"], r["names"]
    counts = ", ".join(f"{c}: {names.count(c)}" for c in CLASS_COLORS if names.count(c))
    fig.suptitle(f"Frame {r['fid']}  ({idx + 1}/{total})   |   {len(names)} objects  "
                 f"[{counts or 'none'}]   |   network {r['ms']:.0f} ms",
                 fontsize=13, fontweight="bold")

    # camera
    if r["img"] is not None:
        img = r["img"]
        ax_cam.imshow(img)
        for b, nm, s in zip(det["boxes"], names, det["scores"]):
            uv, depth = project(r["calib"], box_corners_3d(b))
            if (depth <= 0).any():
                continue
            col = CLASS_COLORS.get(nm, "lime")
            for i, j in EDGES:
                ax_cam.plot(uv[[i, j], 0], uv[[i, j], 1], "-", color=col, lw=1.4)
            tx = np.clip(uv[:, 0].min(), 2, img.shape[1] - 80)
            ty = np.clip(uv[:, 1].min() - 3, 12, img.shape[0] - 4)
            ax_cam.text(tx, ty, f"{nm} {s:.2f}", color=col, fontsize=8,
                        bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))
        ax_cam.set_xlim(0, img.shape[1]); ax_cam.set_ylim(img.shape[0], 0)
    ax_cam.set_title("Camera (only for display, the model sees LiDAR only)", fontsize=10)
    ax_cam.axis("off")

    # BEV points + boxes
    x0, x1, y0, y1 = pc_range[0], pc_range[3], pc_range[1], pc_range[4]
    p = r["pts"]
    ax_bev.set_facecolor("black")
    ax_bev.scatter(p[:, 0], p[:, 1], c=p[:, 2], s=0.3, cmap="viridis")
    for b, nm, s in zip(det["boxes"], names, det["scores"]):
        cor = box_corners_bev(b)
        col = CLASS_COLORS.get(nm, "lime")
        ax_bev.plot(*np.vstack([cor, cor[:1]]).T, "-", color=col, lw=1.4)
        front = cor[:2].mean(0)
        ax_bev.plot([b[0], front[0]], [b[1], front[1]], "-", color=col, lw=1.4)
    ax_bev.plot(0, 0, marker=">", color="white", ms=10)
    ax_bev.set_xlim(x0, x1); ax_bev.set_ylim(y0, y1); ax_bev.set_aspect("equal")
    ax_bev.set_title("LiDAR bird's-eye view (ego at left, facing right)", fontsize=10)
    ax_bev.set_xlabel("forward (m)"); ax_bev.set_ylabel("left (m)")

    # heatmap
    ax_hm.imshow(r["hm"], origin="lower", extent=[x0, x1, y0, y1], cmap="inferno", vmin=0, vmax=1)
    ax_hm.set_title("Model heatmap: 'how likely is an object centre here'", fontsize=10)
    ax_hm.set_xlabel("forward (m)"); ax_hm.set_yticks([]); ax_hm.set_aspect("equal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/checkpoints/pp_kitti_full/best.pt")
    ap.add_argument("--dir", default="data/kitti/testing/velodyne", help="folder of KITTI .bin scans")
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--interval", type=float, default=2.5, help="autoplay seconds per frame")
    ap.add_argument("--save", action="store_true", help="write PNGs + demo.gif instead of only showing")
    ap.add_argument("--no-window", action="store_true", help="with --save: don't open a window")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    import matplotlib
    import matplotlib.pyplot as plt
    if args.no_window:
        plt.switch_backend("Agg")
    else:
        # heatmap.py / predict.py force "Agg" (file-only) on import; switch to a real window
        for gui in ("TkAgg", "QtAgg", "Qt5Agg", "WXAgg"):
            try:
                plt.switch_backend(gui)
                break
            except Exception:
                continue
        else:
            raise SystemExit("no GUI backend found: run  conda install tk  (or pip install pyqt5)")

    bins = sorted(project_path(args.dir).glob("*.bin"))
    if not bins:
        raise SystemExit(f"no .bin files in {args.dir}")
    random.Random(args.seed).shuffle(bins)
    bins = bins[:args.num]

    runner = Runner(project_path(args.ckpt), args.device, args.score)
    pc_range = runner.model.pc_range
    print(f"model {runner.ck['run']} on {args.device}; warming up ...")
    runner(bins[0])                                   # first call is slow (CUDA init)
    cache = {}

    def get(i):
        if i not in cache:
            cache[i] = runner(bins[i])
        return cache[i]

    if args.save:
        out_dir = project_path(f"outputs/visualizations/demo_{runner.ck['run']}")
        out_dir.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(14, 9.5))
        paths = []
        for i in range(len(bins)):
            draw(fig, get(i), pc_range, i, len(bins))
            pth = out_dir / f"{i:02d}_{bins[i].stem}.png"
            fig.savefig(pth, dpi=80); paths.append(pth)
            print(f"saved {pth.name}")
        try:
            from PIL import Image
            frames = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in paths]
            frames[0].save(out_dir / "demo.gif", save_all=True, append_images=frames[1:],
                           duration=int(args.interval * 1000), loop=0)
            print(f"backup GIF -> {out_dir / 'demo.gif'}")
        except ImportError:
            print("pip install pillow to also get demo.gif")
        plt.close(fig)
        if args.no_window:
            return

    state = {"i": 0, "auto": False}
    fig = plt.figure(figsize=(14, 9.5))
    try:
        fig.canvas.manager.set_window_title("Autonomous_Bot - LiDAR detector demo")
    except Exception:
        pass

    def show():
        draw(fig, get(state["i"]), pc_range, state["i"], len(bins))
        fig.text(0.5, 0.01, "->/space next   <- previous   a autoplay "
                 f"{'ON' if state['auto'] else 'off'}   q quit",
                 ha="center", fontsize=9, color="gray")
        fig.canvas.draw_idle()

    def step(d):
        state["i"] = (state["i"] + d) % len(bins)
        show()

    def on_key(e):
        if e.key in ("right", " "):
            step(1)
        elif e.key == "left":
            step(-1)
        elif e.key == "a":
            state["auto"] = not state["auto"]
            (timer.start if state["auto"] else timer.stop)()
            show()
        elif e.key == "q":
            plt.close(fig)

    timer = fig.canvas.new_timer(interval=int(args.interval * 1000))
    timer.add_callback(lambda: step(1))
    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()


if __name__ == "__main__":
    main()
