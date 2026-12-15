"""Painted GT database: same as src.data.nuscenes_gtdb, but every object's points
carry the camera scores from the frame they came from (16 columns).

    python -m src.fusion.painted_gtdb --paint <tag>
Writes <cache>/<version>/gtdb_paint_<tag>/ (points.npy, objects.npz, info.json).

points.npy is streamed to disk frame by frame as float16 (~600 M points x 16 cols
~ 19-20 GB on disk), so RAM stays low. The GT sampler memory-maps it, so it never
has to fit in RAM during training either.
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

NCOLS = 16                      # x, y, z, intensity, dt + 11 paint scores
DTYPE = np.dtype("<f2")


HDR_LEN = 128                   # fixed total header size (multiple of 64), any numpy version


def npy_header(n_rows):
    """Version-1.0 .npy header for a C-order (n_rows, NCOLS) float16 array,
    space-padded to exactly HDR_LEN bytes (standard npy padding)."""
    d = "{'descr': '%s', 'fortran_order': False, 'shape': (%d, %d), }" % (
        np.lib.format.dtype_to_descr(DTYPE), n_rows, NCOLS)
    body_len = HDR_LEN - 10                       # magic(6) + version(2) + uint16 length(2)
    body = d.encode("latin1").ljust(body_len - 1) + b"\n"
    if len(body) != body_len:
        raise ValueError("npy header too long")
    return b"\x93NUMPY\x01\x00" + np.uint16(body_len).tobytes() + body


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

    def work(i):
        objs = extract_objects(cache[i], classes, args.min_points)
        # float16 right away: halves what is held while frames wait to be written
        return [(o[0], np.ascontiguousarray(o[1], dtype=DTYPE), *o[2:]) for o in objs]

    # Reserve room for the header, stream the rows, then write the real header.
    hdr_len = HDR_LEN
    tmp = out_dir / "points.tmp.npy"
    labels, counts, boxes, vels, nlp, tokens = [], [], [], [], [], []
    n_rows = 0
    t0 = time.time()
    with open(tmp, "wb") as f, ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        f.write(b"\0" * hdr_len)
        for k, objs in enumerate(pool.map(work, range(len(cache)))):
            for lab, p, box, vel, n, tok in objs:
                if p.shape[1] != NCOLS:
                    raise ValueError(f"expected {NCOLS} point columns, got {p.shape[1]} - is the paint loaded?")
                f.write(p.tobytes())
                labels.append(lab); counts.append(len(p)); boxes.append(box)
                vels.append(vel); nlp.append(n); tokens.append(tok)
                n_rows += len(p)
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(cache)}  ({time.time() - t0:.0f} s, {n_rows / 1e6:.0f} M points)")
        hdr = npy_header(n_rows)
        if len(hdr) != hdr_len:
            raise RuntimeError(f"npy header size changed ({hdr_len} -> {len(hdr)}); report this")
        f.seek(0)
        f.write(hdr)
    os.replace(tmp, out_dir / "points.npy")

    counts = np.array(counts, dtype=np.int64)
    starts = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)
    tmp = out_dir / "objects.tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, label=np.array(labels, np.int16), start=starts, count=counts,
                 box=np.array(boxes, np.float32).reshape(-1, 7),
                 velocity=np.array(vels, np.float32).reshape(-1, 2),
                 num_lidar_pts=np.array(nlp, np.int32),
                 token=np.array(tokens, dtype="<U32"))
    os.replace(tmp, out_dir / "objects.npz")

    # sanity check: the file opens as a normal .npy of the right shape
    pts = np.load(out_dir / "points.npy", mmap_mode="r")
    assert pts.shape == (n_rows, NCOLS) and pts.dtype == DTYPE, (pts.shape, pts.dtype)

    per_class = np.bincount(labels, minlength=len(classes))
    info = {"classes": classes, "objects_per_class": dict(zip(classes, map(int, per_class))),
            "train_samples": len(cache), "min_points": args.min_points, "points": int(n_rows),
            "columns": NCOLS, "paint": args.paint}
    (out_dir / "info.json").write_text(json.dumps(info, indent=1))
    print(f"done in {time.time() - t0:.0f} s: {len(labels)} objects, {n_rows / 1e6:.1f} M points "
          f"x {NCOLS} cols, {n_rows * NCOLS * DTYPE.itemsize / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
