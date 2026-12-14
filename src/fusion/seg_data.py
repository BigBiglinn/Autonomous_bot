"""Per-camera dataset for the camera seg net: (image 3x224x400, label 56x100).
Labels are rendered on the fly from the cached 3D boxes (src.fusion.projection)."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import load_config
from src.data.nuscenes_dataset import NuScenesCache
from src.fusion.projection import IGNORE, SEG_IN, render_labels, scale_K
from src.models.camera_encoder import MEAN, STD

_MEAN = np.array(MEAN, np.float32) * 255
_STD = np.array(STD, np.float32) * 255


def load_seg_image(cache_dir, cam, token):
    """Cached 800x450 jpg -> (224, 400, 3) uint8."""
    with Image.open(Path(cache_dir) / "images" / cam / f"{token}.jpg") as im:
        return np.asarray(im.convert("RGB").reduce(2))[:SEG_IN[1]]


def to_tensor(img):
    """(H, W, 3) uint8 -> normalised (3, H, W) float32."""
    return torch.from_numpy(((img.astype(np.float32) - _MEAN) / _STD).transpose(2, 0, 1).copy())


def label_values(names, num_lidar_pts, classes):
    return np.array([classes.index(str(n)) + 1 if num_lidar_pts[i] > 0 else IGNORE
                     for i, n in enumerate(names)], dtype=np.uint8)


class CameraSegDataset(torch.utils.data.Dataset):
    def __init__(self, split="train", augment=False, max_frames=None, ds_cfg=None):
        ds_cfg = ds_cfg or load_config("dataset")
        self.cache = NuScenesCache(split, cfg=ds_cfg, max_frames=max_frames)
        self.dir = self.cache.dir
        self.cameras = list(self.cache.cameras)
        self.classes = list(ds_cfg["nuscenes"]["classes"])
        self.augment = augment
        self._rng = None

    def __len__(self):
        return len(self.cache) * len(self.cameras)

    @property
    def rng(self):
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)
        return self._rng

    def label(self, i, c):
        with np.load(self.dir / self.cache.entry(i)["file"]) as z:
            vals = label_values(z["gt_names"], z["gt_num_lidar_pts"], self.classes)
            return render_labels(z["gt_boxes"], vals, scale_K(z["cam_intrinsic"][c], 1 / 8),
                                 z["lidar_to_cam"][c])

    def __getitem__(self, k):
        i, c = divmod(k, len(self.cameras))
        img = load_seg_image(self.dir, self.cameras[c], self.cache.tokens[i])
        lab = self.label(i, c)
        if self.augment:
            if self.rng.random() < 0.5:
                img, lab = img[:, ::-1], lab[:, ::-1]
            a = self.rng.uniform(0.75, 1.25)                   # contrast
            b = self.rng.uniform(-20, 20)                      # brightness
            img = np.clip(img.astype(np.float32) * a + b + (1 - a) * 128, 0, 255).astype(np.uint8)
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64).copy())
