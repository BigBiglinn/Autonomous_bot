"""KITTI 3D object dataset -> pillars + ground-truth boxes in the LiDAR frame.

Expected layout (data/kitti/):
    training/velodyne/000000.bin
    training/calib/000000.txt
    training/label_2/000000.txt
    training/image_2/000000.png      (not read here; OpenPCDet needs it later)
    ImageSets/train.txt, val.txt     (optional; standard 3712/3769 split)

Boxes are returned as (M, 7): x, y, z, dx, dy, dz, yaw in the LiDAR frame
(x forward, y left, z up; z = box centre; dx = length, dy = width, dz = height;
yaw = 0 points along +x). Same convention as OpenPCDet.
"""
from pathlib import Path

import numpy as np

from src.config import load_config, project_path
from src.preprocessing.lidar import (crop_to_range, load_kitti_bin, points_to_pillars,
                                     remove_close)


# ---------------------------------------------------------------- calibration
class KittiCalib:
    """Parses a KITTI calib file and converts camera-rect coords to LiDAR coords."""

    def __init__(self, path):
        vals = {}
        for line in Path(path).read_text().splitlines():
            if ":" not in line:
                continue
            key, nums = line.split(":", 1)
            vals[key.strip()] = np.array([float(v) for v in nums.split()])
        self.P2 = vals["P2"].reshape(3, 4)
        self.R0 = vals["R0_rect"].reshape(3, 3)
        self.V2C = vals["Tr_velo_to_cam"].reshape(3, 4)

        # 4x4 versions so we can invert: rect = R0 @ V2C @ lidar
        R0_4 = np.eye(4); R0_4[:3, :3] = self.R0
        V2C_4 = np.eye(4); V2C_4[:3, :] = self.V2C
        self.lidar_to_rect_4 = R0_4 @ V2C_4
        self.rect_to_lidar_4 = np.linalg.inv(self.lidar_to_rect_4)

    def rect_to_lidar(self, pts_rect: np.ndarray) -> np.ndarray:
        homo = np.c_[pts_rect, np.ones(len(pts_rect))]
        return (homo @ self.rect_to_lidar_4.T)[:, :3]

    def lidar_to_rect(self, pts_lidar: np.ndarray) -> np.ndarray:
        homo = np.c_[pts_lidar, np.ones(len(pts_lidar))]
        return (homo @ self.lidar_to_rect_4.T)[:, :3]


def png_size(path):
    """(width, height) read straight from the PNG header - no image decode."""
    with open(path, "rb") as f:
        head = f.read(24)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def fov_filter(points, calib, image_size):
    """Keep points that project into the left colour image (P2)."""
    w, h = image_size
    rect = calib.lidar_to_rect(points[:, :3].astype(np.float64))
    img = np.c_[rect, np.ones(len(rect))] @ calib.P2.T
    depth = img[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = img[:, 0] / depth, img[:, 1] / depth
    keep = (depth > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return points[keep]


# ---------------------------------------------------------------- labels
def read_kitti_labels(path):
    """Returns (names, boxes_cam) where boxes_cam rows are
    h, w, l, x, y, z, ry  (camera-rect frame, x/y/z = bottom centre)."""
    names, rows = [], []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) < 15:
            continue
        names.append(f[0])
        rows.append([float(v) for v in f[8:15]])
    return np.array(names), np.array(rows, dtype=np.float64).reshape(-1, 7)


def camera_boxes_to_lidar(boxes_cam: np.ndarray, calib: KittiCalib) -> np.ndarray:
    """h,w,l,x,y,z,ry (camera) -> x,y,z,dx,dy,dz,yaw (LiDAR, z = box centre)."""
    if len(boxes_cam) == 0:
        return np.zeros((0, 7), dtype=np.float32)
    h, w, l = boxes_cam[:, 0], boxes_cam[:, 1], boxes_cam[:, 2]
    loc = calib.rect_to_lidar(boxes_cam[:, 3:6])
    loc[:, 2] += h / 2                    # bottom centre -> geometric centre
    yaw = -(np.pi / 2 + boxes_cam[:, 6])  # camera ry -> LiDAR heading
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    return np.c_[loc, l, w, h, yaw].astype(np.float32)


def boxes_in_range(boxes: np.ndarray, pc_range) -> np.ndarray:
    """Mask of boxes whose centre (x, y) is inside the range."""
    x0, y0, _, x1, y1, _ = pc_range
    return ((boxes[:, 0] >= x0) & (boxes[:, 0] < x1) &
            (boxes[:, 1] >= y0) & (boxes[:, 1] < y1))


# ---------------------------------------------------------------- dataset
class KittiDataset:
    """Plain-Python dataset (no torch dependency). Wrap it in a torch
    Dataset/DataLoader later; on Linux OpenPCDet's own loader takes over
    for training, and this class stays for checks, plots and CODa/own data."""

    def __init__(self, split="train", root=None, cfg=None, pre_cfg=None):
        ds_cfg = cfg or load_config("dataset")
        self.pre = pre_cfg or load_config("preprocessing")
        self.kcfg = ds_cfg["kitti"]
        self.root = Path(root) if root else project_path(ds_cfg["paths"]["kitti_root"])
        self.base = self.root / self.kcfg["train_split"]
        self.classes = list(self.kcfg["classes"])
        self.pc_range = self.kcfg["point_cloud_range"]
        self.ids = self._load_ids(split)

    def _load_ids(self, split):
        split_file = self.root / "ImageSets" / f"{split}.txt"
        if split_file.is_file():
            return [s.strip() for s in split_file.read_text().split() if s.strip()]
        return sorted(p.stem for p in (self.base / "velodyne").glob("*.bin"))

    def __len__(self):
        return len(self.ids)

    def get_points(self, fid):
        return load_kitti_bin(self.base / "velodyne" / f"{fid}.bin")

    def get_calib(self, fid):
        return KittiCalib(self.base / "calib" / f"{fid}.txt")

    def get_boxes(self, fid, filter_range=True):
        names, boxes_cam = read_kitti_labels(self.base / "label_2" / f"{fid}.txt")
        boxes = camera_boxes_to_lidar(boxes_cam, self.get_calib(fid))
        keep = np.isin(names, self.classes)
        if filter_range:
            keep &= boxes_in_range(boxes, self.pc_range)
        return names[keep], boxes[keep]

    def get_fov_points(self, fid):
        """Points inside the front camera's view (only that area is labelled).
        Falls back to all points if the image isn't there (e.g. synthetic tests)."""
        pts = self.get_points(fid)
        img = self.base / "image_2" / f"{fid}.png"
        if not img.is_file():
            return pts
        return fov_filter(pts, self.get_calib(fid), png_size(img))

    def __getitem__(self, i):
        fid = self.ids[i]
        pts = crop_to_range(self.get_points(fid), self.pc_range)
        pts = remove_close(pts, self.pre.get("min_range", 0.0))
        p = self.pre["pillar"]
        pillars, coords, num = points_to_pillars(pts, self.pc_range, p["size"],
                                                 p["max_points_per_pillar"],
                                                 p["max_pillars"])
        names, boxes = self.get_boxes(fid)
        return {
            "frame_id": fid,
            "points": pts,
            "pillars": pillars,
            "coords": coords,
            "num_points": num,
            "gt_names": names,
            "gt_labels": np.array([self.classes.index(n) for n in names], dtype=np.int64),
            "gt_boxes": boxes,
        }
