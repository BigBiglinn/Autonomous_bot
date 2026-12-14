"""PointPainting dataset: the main-path NuScenesDetection, with every LiDAR point
carrying 11 extra columns = camera class scores (background + 10 classes).

Points become (N, 16): x, y, z, intensity, dt, 11 scores -> 21 pillar features.
Scores are 0 for points no camera sees. Pasted GT-sampling objects keep the
scores painted in their source frame (database built by src.fusion.painted_gtdb).

The paint tag comes from the PAINT_TAG environment variable (set by
src.fusion.train_painted / eval_painted), so DataLoader workers see it too.
Nothing in the main path is changed: this only subclasses it.
"""
import os

import numpy as np

from src.data.nuscenes_dataset import NuScenesCache
from src.fusion.projection import NUM_SEG, paint_points, scale_K
from src.training.nuscenes_torch import NuScenesDetection


def paint_tag():
    tag = os.environ.get("PAINT_TAG")
    if not tag:
        raise RuntimeError("PAINT_TAG not set - use src.fusion.train_painted / eval_painted --paint <tag>")
    return tag


class PaintedNuScenesCache(NuScenesCache):
    """NuScenesCache whose samples' points have the paint columns appended."""
    paint_dir = None

    def paint(self, s):
        maps = np.load(self.paint_dir / f"{s['token']}.npy")
        Ks = np.stack([scale_K(K, 1 / 8) for K in s["cam_intrinsic"]])
        scores = paint_points(s["points"][:, :3], maps, Ks, s["lidar_to_cam"])
        s["points"] = np.concatenate([s["points"], scores], axis=1).astype(np.float32)
        return s

    def __getitem__(self, i):
        return self.paint(super().__getitem__(i))


def make_painted(cache, tag):
    cache.__class__ = PaintedNuScenesCache
    cache.paint_dir = cache.dir / "paint" / tag
    if not (cache.paint_dir / "meta.json").is_file():
        raise FileNotFoundError(f"no paint '{tag}' at {cache.paint_dir} - run src.fusion.paint_cache")
    missing = [t for t in cache.tokens if not (cache.paint_dir / f"{t}.npy").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frames not painted yet - rerun src.fusion.paint_cache")
    return cache


class PaintedNuScenesDetection(NuScenesDetection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tag = paint_tag()
        self.paint_tag = tag
        self.cache = make_painted(self.cache, tag)
        self.model_cfg["pfn"]["in_channels"] = 5 + NUM_SEG + 5
        if self.gt_sampler is not None:
            gdir = self.cache.dir / f"gtdb_paint_{tag}"
            if not (gdir / "objects.npz").is_file():
                raise FileNotFoundError(f"no painted GT database at {gdir} - run: "
                                        f"python -m src.fusion.painted_gtdb --paint {tag}")
            self.gt_sampler.db_dir = gdir
