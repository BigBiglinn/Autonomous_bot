"""Run a trained checkpoint on KITTI frames, save BEV plots (GT green, predictions red)
and print latency. From the repo root:

    python -m src.inference.predict --ckpt outputs/checkpoints/<run>/best.pt --split val --num 8
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import project_path
from src.models.pointpillars import PointPillars
from src.training.targets import decode
from src.training.torch_dataset import KittiDetection, collate, to_device
from src.visualization.bev import plot_bev


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PointPillars(ck["model_cfg"], ck["pc_range"], ck["pillar_size"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--num", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, ck = load_model(args.ckpt, device)
    ds = KittiDetection(args.split, augment=False)
    out_dir = project_path(f"outputs/visualizations/pred_{ck['run']}")
    out_dir.mkdir(parents=True, exist_ok=True)

    times = []
    for i in range(args.start, min(args.start + args.num, len(ds))):
        sample = ds[i]
        batch = to_device(collate([sample]), device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(batch)
        det = decode(out, model.pc_range, model.pillar_size, model.out_stride,
                     args.score, ck["model_cfg"]["decode"]["max_detections"])[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

        pts = ds.kitti.get_fov_points(sample["frame_id"])
        ax = plot_bev(pts, sample["gt_boxes"], color="lime", pc_range=model.pc_range,
                      title=f"KITTI {args.split} {sample['frame_id']}: GT green, pred red "
                            f"(score >= {args.score})")
        names = [model.classes[l] for l in det["labels"]]
        plot_bev(None, det["boxes"], names=[f"{n} {s:.2f}" for n, s in zip(names, det["scores"])],
                 color="red", ax=ax)
        path = out_dir / f"{sample['frame_id']}.png"
        plt.savefig(path, dpi=120, bbox_inches="tight"); plt.close()
        print(f"{sample['frame_id']}: {len(det['boxes'])} detections, "
              f"{len(sample['gt_boxes'])} GT -> {path.name}")

    if len(times) > 1:
        print(f"model + decode: {np.median(times[1:]):.1f} ms/frame median on {device} "
              f"(first call excluded; pillarization not included)")


if __name__ == "__main__":
    main()
