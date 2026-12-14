"""Painted GT database: same as src.data.nuscenes_gtdb, but every object's points
carry the camera scores from the frame they came from (16 columns).

    python -m src.fusion.painted_gtdb --paint <tag>
Writes <cache>/<version>/gtdb_paint_<tag>/ (points.npy, objects.npz, info.json).
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.config import load_config
from src.data.nuscenes_dataset import NuScenesCache
from src.data.nuscenes_gtdb import extract_objects
from src.fusion.painted_dataset import make_painted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paint", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-points", type=int, default=5)
    args = ap.parse_args()

    ds_cfg = load_config("dataset")
    classes = list(ds_cfg["nuscenes"]["classes"])
    cache = make_painted(NuScenesCache("train", cfg=ds_cfg), args.paint)
    cache.nsweeps = cache.meta["settings"]["nsweeps"]
    out_dir = cache.dir / f"gtdb_paint_{args.paint}"
    out_dir.mkdir(exist_ok=True)
    print(f"building painted GT database from {len(cache)} train samples -> {out_dir}")

    t0 = time.time()
    results = [None] * len(cache)

    def work(i):
        results[i] = extract_objects(cache[i], classes, args.min_points)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for k, _ in enumerate(pool.map(work, range(len(cache)))):
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(cache)}  ({time.time() - t0:.0f} s)")

    objs = [o for r in results for o in r]
    counts = np.array([len(o[1]) for o in objs], dtype=np.int64)
    starts = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)
    points = np.concatenate([o[1] for o in objs]).astype(np.float16)
    tmp = out_dir / "points.tmp.npy"
    np.save(tmp, points)
    os.replace(tmp, out_dir / "points.npy")
    tmp = out_dir / "objects.tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, label=np.array([o[0] for o in objs], np.int16), start=starts, count=counts,
                 box=np.array([o[2] for o in objs], np.float32).reshape(-1, 7),
                 velocity=np.array([o[3] for o in objs], np.float32).reshape(-1, 2),
                 num_lidar_pts=np.array([o[4] for o in objs], np.int32),
                 token=np.array([o[5] for o in objs], dtype="<U32"))
    os.replace(tmp, out_dir / "objects.npz")
    per_class = np.bincount([o[0] for o in objs], minlength=len(classes))
    info = {"classes": classes, "objects_per_class": dict(zip(classes, map(int, per_class))),
            "train_samples": len(cache), "min_points": args.min_points, "points": int(len(points)),
            "columns": int(points.shape[1]), "paint": args.paint}
    (out_dir / "info.json").write_text(json.dumps(info, indent=1))
    print(f"done in {time.time() - t0:.0f} s: {len(objs)} objects, {len(points) / 1e6:.1f} M points "
          f"x {points.shape[1]} cols, {points.nbytes / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
