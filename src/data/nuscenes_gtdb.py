"""GT database + GT-sampling ("copy-paste") augmentation for nuScenes.

The database holds the LiDAR points inside every labelled train object. During
training, rare objects (buses, trailers, bikes...) are pasted into each frame at
their original positions, if they don't collide with anything already there.
This is the single biggest accuracy boost for PointPillars/CenterPoint on
nuScenes, mostly for the rare classes.

Build it from the cache (train split only; never val):
    python -m src.data.nuscenes_gtdb --version v1.0-trainval
Rebuild after caching new blobs (it always rebuilds from the whole cache).

Files in <cache>/<version>/gtdb/:
    points.npy   (N, 5) float16  x, y, z relative to the box centre, intensity, dt
    objects.npz  per object: label, start, count, box (7), velocity (2), num_lidar_pts, token
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.config import load_config, project_path


# ---------------------------------------------------------------- geometry
def bev_corners(boxes):
    """(M, 7+) boxes -> (M, 4, 2) BEV corners."""
    x, y, l, w, yaw = boxes[:, 0], boxes[:, 1], boxes[:, 3], boxes[:, 4], boxes[:, 6]
    dx = np.array([0.5, 0.5, -0.5, -0.5])
    dy = np.array([0.5, -0.5, -0.5, 0.5])
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    lx, ly = l[:, None] * dx, w[:, None] * dy
    return np.stack([x[:, None] + c * lx - s * ly, y[:, None] + s * lx + c * ly], axis=-1)


def bev_overlap(a, b):
    """(n, 7) vs (m, 7) rotated BEV rectangles -> (n, m) bool, separating-axis test."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=bool)
    ca, cb = bev_corners(a), bev_corners(b)                      # (n,4,2), (m,4,2)
    axes = []
    for c in (ca, cb):
        e1, e2 = c[:, 1] - c[:, 0], c[:, 3] - c[:, 0]
        axes += [e1, e2]
    overlap = np.ones((len(a), len(b)), dtype=bool)
    for k, ax in enumerate(axes):
        # axes from a are per-row, axes from b are per-column
        if k < 2:
            pa = np.einsum("nkd,nd->nk", ca, ax)[:, None, :]          # (n,1,4)
            pb = np.einsum("mkd,nd->nmk", cb, ax)                     # (n,m,4)
        else:
            pa = np.einsum("nkd,md->nmk", ca, ax)                     # (n,m,4)
            pb = np.einsum("mkd,md->mk", cb, ax)[None, :, :]          # (1,m,4)
        sep = (pa.max(-1) < pb.min(-1)) | (pb.max(-1) < pa.min(-1))
        overlap &= ~sep
    return overlap


def points_in_box(points, box, margin=0.0):
    """Mask of points (N, 3+) inside one box (7,)."""
    x, y, z, l, w, h, yaw = box[:7]
    d = points[:, :3] - [x, y, z]
    c, s = np.cos(yaw), np.sin(yaw)
    lx = d[:, 0] * c + d[:, 1] * s
    ly = -d[:, 0] * s + d[:, 1] * c
    return ((np.abs(lx) <= l / 2 + margin) & (np.abs(ly) <= w / 2 + margin) &
            (np.abs(d[:, 2]) <= h / 2 + margin))


def remove_points_in_boxes(points, boxes):
    if len(boxes) == 0:
        return points
    keep = np.ones(len(points), dtype=bool)
    r = np.hypot(boxes[:, 3], boxes[:, 4]) / 2
    for b, rb in zip(boxes, r):
        near = (np.abs(points[:, 0] - b[0]) <= rb) & (np.abs(points[:, 1] - b[1]) <= rb)
        idx = np.flatnonzero(near)
        keep[idx[points_in_box(points[idx], b)]] = False
    return points[keep]


# ---------------------------------------------------------------- build
def extract_objects(sample, classes, min_points):
    """Points inside each qualifying box of one cached sample."""
    pts = sample["points"]                                       # (N, 5), all cached sweeps
    order = np.argsort(pts[:, 0], kind="stable")
    xs = pts[order, 0]
    out = []
    for i, (box, name) in enumerate(zip(sample["gt_boxes"], sample["gt_names"])):
        name = str(name)
        if name not in classes or sample["gt_num_lidar_pts"][i] < min_points:
            continue
        r = np.hypot(box[3], box[4]) / 2
        lo, hi = np.searchsorted(xs, [box[0] - r, box[0] + r])
        cand = order[lo:hi]
        cand = cand[np.abs(pts[cand, 1] - box[1]) <= r]
        inside = cand[points_in_box(pts[cand], box)]
        if len(inside) == 0:
            continue
        p = pts[inside].copy()
        p[:, :3] -= box[:3]
        out.append((classes.index(name), p, box, sample["gt_velocity"][i],
                    int(sample["gt_num_lidar_pts"][i]), str(sample["gt_token"][i])))
    return out


def build(version=None, workers=4, min_points=5):
    from src.data.nuscenes_dataset import NuScenesCache
    ds_cfg = load_config("dataset")
    ncfg = ds_cfg["nuscenes"]
    cache = NuScenesCache("train", version=version, cfg=ds_cfg)
    cache.nsweeps = cache.meta["settings"]["nsweeps"]          # store every cached sweep
    classes = list(ncfg["classes"])
    out_dir = cache.dir / "gtdb"
    out_dir.mkdir(exist_ok=True)
    print(f"building GT database from {len(cache)} train samples -> {out_dir}")

    t0 = time.time()
    results = [None] * len(cache)

    def work(i):
        results[i] = extract_objects(cache[i], classes, min_points)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for k, _ in enumerate(pool.map(work, range(len(cache)))):
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(cache)}  ({time.time() - t0:.0f} s)")

    objs = [o for r in results for o in r]
    counts = np.array([len(o[1]) for o in objs], dtype=np.int64)
    starts = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)
    points = np.concatenate([o[1] for o in objs]).astype(np.float16) if objs else np.zeros((0, 5), np.float16)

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
    per_class = np.bincount([o[0] for o in objs], minlength=len(classes)) if objs else np.zeros(len(classes))
    info = {"classes": classes, "objects_per_class": dict(zip(classes, map(int, per_class))),
            "train_samples": len(cache), "min_points": min_points, "points": int(len(points))}
    (out_dir / "info.json").write_text(json.dumps(info, indent=1))
    print(f"done in {time.time() - t0:.0f} s: {len(objs)} objects, {len(points) / 1e6:.1f} M points, "
          f"{points.nbytes / 1e9:.2f} GB")
    for c, n in info["objects_per_class"].items():
        print(f"  {c:<22}{n}")


# ---------------------------------------------------------------- sampling
class GTSampler:
    """Pastes database objects into a frame. Opens the database lazily so every
    DataLoader worker memory-maps it itself (nothing big gets pickled)."""

    def __init__(self, db_dir, classes, sample_groups, min_points=5, max_dt=None, seed=None):
        self.db_dir = Path(db_dir)
        if not (self.db_dir / "objects.npz").is_file():
            raise FileNotFoundError(f"no GT database at {self.db_dir} - run: python -m src.data.nuscenes_gtdb")
        self.classes = list(classes)
        self.groups = {self.classes.index(c): int(n) for c, n in sample_groups.items() if c in self.classes}
        self.min_points = min_points
        self.max_dt = max_dt
        self._db = None

    def _load(self):
        z = np.load(self.db_dir / "objects.npz")
        db = {k: z[k] for k in z.files}
        db["points"] = np.load(self.db_dir / "points.npy", mmap_mode="r")
        ok = db["num_lidar_pts"] >= self.min_points
        db["by_class"] = {c: np.flatnonzero(ok & (db["label"] == c)) for c in self.groups}
        self._db = db

    @property
    def db(self):
        if self._db is None:
            self._load()
        return self._db

    def __getstate__(self):                     # don't pickle the mmap into workers
        d = self.__dict__.copy()
        d["_db"] = None
        return d

    def sample(self, points, boxes, labels, rng, exclude_tokens=()):
        """points (N, 5), boxes (M, 9: box + velocity), labels (M,) ->
        the same with pasted objects added and scene points inside them removed."""
        db = self.db
        new_idx = []
        taken = boxes[:, :7]
        for c, target in self.groups.items():
            k = target - int((labels == c).sum())
            pool = db["by_class"][c]
            if k <= 0 or len(pool) == 0:
                continue
            cand = rng.choice(pool, size=min(k, len(pool)), replace=False)
            cand = cand[~np.isin(db["token"][cand], exclude_tokens)]    # not the same object again
            cb = db["box"][cand]
            ok = ~bev_overlap(cb, taken).any(1)
            # candidates must not collide with each other either (greedy)
            for j in np.flatnonzero(ok):
                if len(new_idx) and bev_overlap(cb[j:j + 1], db["box"][new_idx]).any():
                    continue
                new_idx.append(cand[j])
        if not new_idx:
            return points, boxes, labels
        new_idx = np.array(new_idx)
        nb = db["box"][new_idx]
        pasted = []
        for i, b in zip(new_idx, nb):
            p = np.asarray(db["points"][db["start"][i]:db["start"][i] + db["count"][i]], dtype=np.float32)
            p[:, :3] += b[:3]
            if self.max_dt is not None:
                p = p[p[:, 4] <= self.max_dt]
            pasted.append(p)
        points = remove_points_in_boxes(points, nb)
        points = np.concatenate([points, *pasted]).astype(np.float32)
        boxes = np.concatenate([boxes, np.c_[nb, db["velocity"][new_idx]]]).astype(np.float32)
        labels = np.concatenate([labels, db["label"][new_idx].astype(labels.dtype)])
        return points, boxes, labels


def main():
    ap = argparse.ArgumentParser(description="build the nuScenes GT database from the cache")
    ap.add_argument("--version")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-points", type=int, default=5)
    args = ap.parse_args()
    build(args.version, args.workers, args.min_points)


if __name__ == "__main__":
    main()
