"""Read the compact nuScenes cache (built by src.data.nuscenes_cache). Plain NumPy, no torch.

    ds = NuScenesCache("train")          # split from the cache index: train / val
    s = ds[0]
    s["points"]      (N, 5) float32  x, y, z, intensity (0-1), dt (s)
    s["gt_boxes"]    (M, 7) float32  lidar frame
    s["gt_velocity"] (M, 2) float32  NaN where unknown
    s["gt_names"]    (M,)   str
    s["images"]      list of 6 HxWx3 uint8 (only with load_images=True)
"""
import json
from pathlib import Path

import numpy as np

from src.config import load_config, project_path


def decode_points(npz, nsweeps=None):
    """(N, 5) float32: x, y, z (m), intensity scaled to 0-1, dt (s). First `nsweeps` sweeps only."""
    counts = npz["sweep_counts"]
    k = len(counts) if nsweeps is None else min(nsweeps, len(counts))
    n = int(counts[:k].sum())                       # points are stored in sweep order
    pts = np.empty((n, 5), dtype=np.float32)
    pts[:, :3] = npz["xyz_cm"][:n].astype(np.float32) * 0.01
    pts[:, 3] = npz["intensity"][:n].astype(np.float32) / 255.0
    pts[:, 4] = np.repeat(npz["sweep_dt"][:k], counts[:k])
    return pts


class NuScenesCache:
    def __init__(self, split="train", version=None, cache_root=None, cfg=None,
                 load_images=False, max_frames=None):
        ds_cfg = cfg or load_config("dataset")
        self.ncfg = ds_cfg["nuscenes"]
        version = version or self.ncfg["version"]
        root = Path(cache_root) if cache_root else project_path(self.ncfg["cache_root"])
        self.dir = root / version
        index_file = self.dir / "index.json"
        if not index_file.is_file():
            raise FileNotFoundError(f"no cache at {self.dir} - run: python -m src.data.nuscenes_cache "
                                    f"--version {version}")
        with open(index_file, encoding="utf-8") as f:
            self.index = json.load(f)
        self.meta = self.index["meta"]
        self.cameras = self.meta["cameras"]
        self.classes = list(self.ncfg["classes"])
        self.nsweeps = int(self.ncfg["nsweeps"])
        if self.nsweeps > self.meta["settings"]["nsweeps"]:
            raise ValueError(f"nsweeps {self.nsweeps} > cached {self.meta['settings']['nsweeps']}")
        self.load_images = load_images
        # sort by scene then time so frame order is stable and readable
        entries = [(tok, e) for tok, e in self.index["samples"].items()
                   if split in (None, "all") or e["split"] == split]
        entries.sort(key=lambda te: (te[1]["scene"], te[1]["timestamp"]))
        self.tokens = [t for t, _ in entries][:max_frames] if max_frames else [t for t, _ in entries]
        if not self.tokens:
            raise ValueError(f"no cached samples for split '{split}' in {self.dir}")

    def __len__(self):
        return len(self.tokens)

    def entry(self, i):
        return self.index["samples"][self.tokens[i]]

    def load_npz(self, i):
        with np.load(self.dir / self.entry(i)["file"]) as z:
            return {k: z[k] for k in z.files}

    def load_images_for(self, token):
        from PIL import Image
        out = []
        for cam in self.cameras:
            with Image.open(self.dir / "images" / cam / f"{token}.jpg") as im:
                out.append(np.asarray(im.convert("RGB")))
        return out

    def __getitem__(self, i):
        tok = self.tokens[i]
        z = self.load_npz(i)
        s = {"token": tok, **self.entry(i),
             "points": decode_points(z, self.nsweeps),
             "gt_boxes": z["gt_boxes"], "gt_velocity": z["gt_velocity"],
             "gt_names": z["gt_names"], "gt_num_lidar_pts": z["gt_num_lidar_pts"],
             "gt_num_radar_pts": z["gt_num_radar_pts"], "gt_attr": z["gt_attr"],
             "gt_token": z["gt_token"],
             "lidar_to_ego": z["lidar_to_ego"], "ego_to_global": z["ego_to_global"],
             "cam_intrinsic": z["cam_intrinsic"], "lidar_to_cam": z["lidar_to_cam"],
             "cam_size": z["cam_size"]}
        if self.load_images:
            s["images"] = self.load_images_for(tok)
        return s


def project_to_camera(xyz, K, T_cam_from_lidar, size):
    """Lidar points -> pixel (u, v), depth, and a mask of points inside the image."""
    cam = xyz @ T_cam_from_lidar[:3, :3].T + T_cam_from_lidar[:3, 3]
    depth = cam[:, 2]
    uvw = cam @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = uvw[:, 0] / depth, uvw[:, 1] / depth
    w, h = size
    inside = (depth > 0.5) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, depth, inside
