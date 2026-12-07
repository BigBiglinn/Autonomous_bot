"""PyTorch Dataset for detection training: KITTI frame -> pillars + CenterPoint targets."""
import numpy as np
import torch

from src.config import load_config
from src.preprocessing.lidar import crop_to_range, points_to_pillars, remove_close
from src.training.augment import augment as augment_fn
from src.training.dataset import KittiDataset, boxes_in_range
from src.training.targets import build_targets


class KittiDetection(torch.utils.data.Dataset):
    def __init__(self, split="train", augment=False, root=None, max_frames=None,
                 model_cfg=None, train_cfg=None, pre_cfg=None, fov_only=True):
        self.kitti = KittiDataset(split=split, root=root, pre_cfg=pre_cfg)
        self.model_cfg = model_cfg or load_config("model")
        self.train_cfg = train_cfg or load_config("training")
        self.pre = self.kitti.pre
        self.pc_range = self.kitti.pc_range
        self.pillar = self.pre["pillar"]
        self.classes = list(self.model_cfg["head"]["classes"])
        assert self.classes == self.kitti.classes, "model.yaml classes must match dataset.yaml kitti.classes"
        self.augment = augment
        self.fov_only = fov_only
        self.ids = self.kitti.ids[:max_frames] if max_frames else list(self.kitti.ids)
        self._rng = None   # created lazily inside each DataLoader worker

    def __len__(self):
        return len(self.ids)

    @property
    def rng(self):
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)
        return self._rng

    def __getitem__(self, i):
        fid = self.ids[i]
        k = self.kitti
        pts = k.get_fov_points(fid) if self.fov_only else k.get_points(fid)
        names, boxes = k.get_boxes(fid, filter_range=False)
        if self.augment:
            pts, boxes = augment_fn(pts, boxes, self.rng, self.train_cfg["augment"])
        pts = crop_to_range(pts, self.pc_range)
        pts = remove_close(pts, self.pre.get("min_range", 0.0))
        keep = boxes_in_range(boxes, self.pc_range)
        names, boxes = names[keep], boxes[keep]
        labels = np.array([self.classes.index(n) for n in names], dtype=np.int64)

        pillars, coords, num = points_to_pillars(pts, self.pc_range, self.pillar["size"],
                                                 self.pillar["max_points_per_pillar"],
                                                 self.pillar["max_pillars"])
        t = self.model_cfg["target"]
        targets = build_targets(boxes, labels, len(self.classes), self.pc_range,
                                self.pillar["size"], self.model_cfg["head"]["out_stride"],
                                t["max_objects"], t["gaussian_overlap"], t["min_radius"])
        return {"frame_id": fid, "pillars": pillars, "coords": coords, "num_points": num,
                "gt_boxes": boxes.astype(np.float32), "gt_labels": labels, **targets}


def collate(samples):
    """Concatenate pillars of all frames; coords get the frame index as column 0."""
    coords = [np.c_[np.full(len(s["coords"]), i), s["coords"]] for i, s in enumerate(samples)]
    batch = {
        "batch_size": len(samples),
        "frame_id": [s["frame_id"] for s in samples],
        "pillars": torch.from_numpy(np.concatenate([s["pillars"] for s in samples])),
        "num_points": torch.from_numpy(np.concatenate([s["num_points"] for s in samples]).astype(np.int64)),
        "coords": torch.from_numpy(np.concatenate(coords).astype(np.int64)),
        "gt_boxes": [s["gt_boxes"] for s in samples],
        "gt_labels": [s["gt_labels"] for s in samples],
    }
    if "lidar_to_global" in samples[0]:
        batch["lidar_to_global"] = [s["lidar_to_global"] for s in samples]
    for key in ("heatmap", "reg", "reg_mask", "ind", "mask"):
        batch[key] = torch.from_numpy(np.stack([s[key] for s in samples]))
    return batch


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}
