"""Per-camera dataset for the camera seg net: (image 3x224x400, label 56x100).
Labels are rendered on the fly from the cached 3D boxes (src.fusion.projection)."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import load_config
from src.data.nuscenes_dataset import NuScenesCache
from src.fusion.projection import IGNORE, NUM_SEG, SEG_IN, SEG_OUT, SEG_STRIDE, render_labels, scale_K
from src.models.camera_encoder import MEAN, STD

_MEAN = np.array(MEAN, np.float32) * 255
_STD = np.array(STD, np.float32) * 255


def load_seg_image(cache_dir, cam, token):
    """Cached 800x450 jpg -> (224, 400, 3) uint8."""
    with Image.open(Path(cache_dir) / "images" / cam / f"{token}.jpg") as im:
        return np.asarray(im.convert("RGB").reduce(2))[:SEG_IN[1]]


def load_zoom_image(path, s, ox, oy, fill=(124, 116, 104)):
    """Net input at zoom s: input pixel (edge coords) u shows full-view pixel (u + ox) / s.
    Cut from the 800x450 image, so zooming in shows real detail. Returns the (224, 400, 3)
    image and the valid rectangle (x0, y0, x1, y1); outside it there is only fill colour."""
    w, h = SEG_IN
    x0, y0 = max(0, int(np.ceil(-ox))), max(0, int(np.ceil(-oy)))
    x1, y1 = min(w, int(np.floor(w * s - ox))), min(h, int(np.floor(h * s - oy)))
    out = np.empty((h, w, 3), np.uint8)
    out[:] = fill
    with Image.open(path) as im:
        k = im.width / w                                    # cached pixels per full-view pixel (2)
        box = [(x0 + ox) / s * k, (y0 + oy) / s * k, (x1 + ox) / s * k, (y1 + oy) / s * k]
        part = im.convert("RGB").resize((x1 - x0, y1 - y0), Image.BILINEAR, box=box)
    out[y0:y1, x0:x1] = np.asarray(part)
    return out, (x0, y0, x1, y1)


def zoom_K(K_full, s, ox, oy):
    """Label-resolution intrinsics after load_zoom_image's zoom. K_full = cached intrinsics (800x450)."""
    K = scale_K(K_full, 0.5 * s)
    K[0, 2] -= ox
    K[1, 2] -= oy
    return scale_K(K, 1 / SEG_STRIDE)


def to_tensor(img):
    """(H, W, 3) uint8 -> normalised (3, H, W) float32."""
    return torch.from_numpy(((img.astype(np.float32) - _MEAN) / _STD).transpose(2, 0, 1).copy())


def label_values(names, num_lidar_pts, classes):
    return np.array([classes.index(str(n)) + 1 if num_lidar_pts[i] > 0 else IGNORE
                     for i, n in enumerate(names)], dtype=np.uint8)


class CameraSegDataset(torch.utils.data.Dataset):
    def __init__(self, split="train", augment=False, max_frames=None, ds_cfg=None, zoom=None):
        """zoom=(lo, hi): random zoom + crop during training (needs augment=True); None = off."""
        ds_cfg = ds_cfg or load_config("dataset")
        self.cache = NuScenesCache(split, cfg=ds_cfg, max_frames=max_frames)
        self.dir = self.cache.dir
        self.cameras = list(self.cache.cameras)
        self.classes = list(ds_cfg["nuscenes"]["classes"])
        self.augment = augment
        self.zoom = zoom
        self._rng = None

    def __len__(self):
        return len(self.cache) * len(self.cameras)

    @property
    def rng(self):
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)
        return self._rng

    def label(self, i, c, K=None):
        """K: label-resolution intrinsics; default = the plain full view."""
        with np.load(self.dir / self.cache.entry(i)["file"]) as z:
            vals = label_values(z["gt_names"], z["gt_num_lidar_pts"], self.classes)
            K = scale_K(z["cam_intrinsic"][c], 1 / 8) if K is None else K(z["cam_intrinsic"][c])
            return render_labels(z["gt_boxes"], vals, K, z["lidar_to_cam"][c])

    def zoomed(self, i, c):
        """Random zoom + crop. Labels are re-rendered from the 3D boxes, so they stay exact."""
        w, h = SEG_IN
        s = float(np.exp(self.rng.uniform(*np.log(self.zoom))))
        ox = self.rng.uniform(min(0, w * s - w), max(0, w * s - w))
        oy = self.rng.uniform(min(0, h * s - h), max(0, h * s - h))
        path = self.dir / "images" / self.cameras[c] / f"{self.cache.tokens[i]}.jpg"
        img, (x0, y0, x1, y1) = load_zoom_image(path, s, ox, oy)
        lab = self.label(i, c, lambda K: zoom_K(K, s, ox, oy))
        gx = (np.arange(SEG_OUT[0]) + 0.5) * SEG_STRIDE
        gy = (np.arange(SEG_OUT[1]) + 0.5) * SEG_STRIDE
        lab[:, (gx < x0) | (gx > x1)] = IGNORE
        lab[(gy < y0) | (gy > y1)] = IGNORE
        return img, lab

    def __getitem__(self, k):
        i, c = divmod(k, len(self.cameras))
        if self.augment and self.zoom and self.rng.random() < 0.8:
            img, lab = self.zoomed(i, c)
        else:
            img = load_seg_image(self.dir, self.cameras[c], self.cache.tokens[i])
            lab = self.label(i, c)
        if self.augment:
            if self.rng.random() < 0.5:
                img, lab = img[:, ::-1], lab[:, ::-1]
            a = self.rng.uniform(0.75, 1.25)                   # contrast
            b = self.rng.uniform(-20, 20)                      # brightness
            img = np.clip(img.astype(np.float32) * a + b + (1 - a) * 128, 0, 255).astype(np.uint8)
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64).copy())


class LabelCounts(torch.utils.data.Dataset):
    """Frame -> (6, 11) label cells per camera and class (to find images with rare classes)."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds.cache)

    def __getitem__(self, i):
        out = np.zeros((len(self.ds.cameras), NUM_SEG), np.int64)
        for c in range(len(self.ds.cameras)):
            lab = self.ds.label(i, c)
            out[c] = np.bincount(lab[lab != IGNORE], minlength=NUM_SEG)
        return torch.from_numpy(out)


def label_counts(ds, workers=0, save=True):
    """(images, 11) label cells per class for every image; saved next to the cache after the first call."""
    path = ds.dir / f"seg_label_counts_{len(ds.cache)}_{ds.cache.tokens[0][:8]}.npy"
    if save and path.is_file():
        return np.load(path)
    dl = torch.utils.data.DataLoader(LabelCounts(ds), 64, num_workers=workers)
    counts = np.concatenate([b.numpy().reshape(-1, NUM_SEG) for b in dl])
    if save:
        np.save(path, counts)
    return counts


def repeat_factors(counts, target=0.15, cap=6.0, min_cells=8):
    """Sampling weight per image (LVIS repeat-factor sampling): images with a class that appears
    in a share f < target of all images are drawn sqrt(target / f) times more often."""
    has = counts[:, 1:] >= min_cells
    f = np.maximum(has.mean(0), 1e-6)
    r = np.clip(np.sqrt(target / f), 1.0, cap)
    return np.where(has, r, 1.0).max(1), f, r
