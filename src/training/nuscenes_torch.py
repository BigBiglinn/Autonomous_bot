"""PyTorch Dataset for nuScenes detection training: cached sample -> pillars + CenterPoint targets.
Output dict has the same keys as KittiDetection, so collate / train / validate are shared."""
import numpy as np
import torch

from src.config import load_config
from src.data.nuscenes_dataset import NuScenesCache
from src.data.nuscenes_gtdb import GTSampler
from src.preprocessing.lidar import crop_to_range, points_to_pillars
from src.training.augment import augment as augment_fn
from src.training.dataset import boxes_in_range
from src.training.targets import build_targets


def nuscenes_model_cfg(model_cfg, ds_cfg):
    """model.yaml adapted to nuScenes: 10 classes, velocity, 5-dim points (+5 pillar offsets)."""
    import copy
    n = ds_cfg["nuscenes"]
    m = copy.deepcopy(model_cfg)
    m["head"]["classes"] = list(n["classes"])
    m["head"]["velocity"] = bool(n.get("use_velocity", True))
    m["pfn"]["in_channels"] = 5 + 5
    m["target"]["max_objects"] = max(m["target"]["max_objects"], 500)
    m["decode"]["max_detections"] = max(m["decode"]["max_detections"], 300)
    return m


def within_class_range(boxes, names, class_range):
    """Devkit eval only counts objects within a per-class distance of the car."""
    limit = np.array([class_range.get(str(n), np.inf) for n in names], dtype=np.float64)
    return np.hypot(boxes[:, 0], boxes[:, 1]) <= limit


class NuScenesDetection(torch.utils.data.Dataset):
    def __init__(self, split="train", augment=False, cache_root=None, version=None,
                 max_frames=None, model_cfg=None, train_cfg=None, ds_cfg=None, gt_sampling=None):
        """gt_sampling: None = on for augmented (train) data if training.yaml enables it."""
        ds_cfg = ds_cfg or load_config("dataset")
        self.ncfg = ds_cfg["nuscenes"]
        self.cache = NuScenesCache(split, version=version, cache_root=cache_root, cfg=ds_cfg,
                                   max_frames=max_frames)
        self.model_cfg = nuscenes_model_cfg(model_cfg or load_config("model"), ds_cfg)
        self.train_cfg = train_cfg or load_config("training")
        self.pc_range = self.ncfg["point_cloud_range"]
        self.pillar = self.ncfg["pillar"]
        self.classes = list(self.ncfg["classes"])
        self.velocity = self.model_cfg["head"]["velocity"]
        self.min_pts = int(self.ncfg.get("min_lidar_points", 1))
        self.class_range = dict(self.ncfg["class_range"])
        self.augment = augment
        self.ids = self.cache.tokens
        self._rng = None

        gcfg = self.train_cfg.get("nuscenes", {}).get("gt_sampling", {})
        use = gcfg.get("enabled", False) and augment if gt_sampling is None else gt_sampling
        self.gt_sampler = None
        if use:
            cached = self.cache.meta["settings"]["nsweeps"]
            max_dt = None if self.cache.nsweeps >= cached else 0.05 * (self.cache.nsweeps - 1) + 0.025
            try:
                self.gt_sampler = GTSampler(self.cache.dir / "gtdb", self.classes, gcfg["sample_groups"],
                                            gcfg.get("min_points", 5), max_dt)
            except FileNotFoundError as e:
                print(f"warning: GT-sampling disabled - {e}")
        self.gt_sampling = self.gt_sampler is not None     # switched off for the last epochs ("fade")

    def class_frame_sets(self):
        from src.training.cbgs import class_frame_sets
        return class_frame_sets([self.cache.entry(i) for i in range(len(self))], self.classes)

    def __len__(self):
        return len(self.cache)

    @property
    def rng(self):
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)
        return self._rng

    def __getitem__(self, i):
        s = self.cache[i]
        pts = s["points"]
        keep = np.isin(s["gt_names"], self.classes)
        if self.augment:                       # train: skip boxes no lidar point ever hit
            keep &= s["gt_num_lidar_pts"] >= self.min_pts
        else:                                  # eval: same GT filter as the nuScenes devkit
            keep &= (s["gt_num_lidar_pts"] + s["gt_num_radar_pts"]) > 0
            keep &= within_class_range(s["gt_boxes"], s["gt_names"], self.class_range)
        names = s["gt_names"][keep]
        boxes = np.c_[s["gt_boxes"][keep], s["gt_velocity"][keep]].astype(np.float32)   # (M, 9)
        labels = np.array([self.classes.index(n) for n in names], dtype=np.int64)
        if self.augment and self.gt_sampling and self.gt_sampler is not None:
            # objects with no points are still real: keep them as obstacles for the paste
            ghosts = s["gt_boxes"][~keep]
            pts, boxes, labels = self.gt_sampler.sample(
                pts, np.r_[boxes, np.c_[ghosts, np.zeros((len(ghosts), 2), np.float32)]],
                np.r_[labels, np.full(len(ghosts), -1)], self.rng, s["gt_token"])
            real = labels >= 0
            boxes, labels = boxes[real], labels[real]
        if self.augment:
            pts, boxes = augment_fn(pts, boxes, self.rng, self.train_cfg["augment"])
        pts = crop_to_range(pts, self.pc_range)
        inr = boxes_in_range(boxes, self.pc_range)
        boxes, labels = boxes[inr], labels[inr]

        pillars, coords, num = points_to_pillars(pts, self.pc_range, self.pillar["size"],
                                                 self.pillar["max_points_per_pillar"],
                                                 self.pillar["max_pillars"])
        t = self.model_cfg["target"]
        targets = build_targets(boxes[:, :7], labels, len(self.classes), self.pc_range,
                                self.pillar["size"], self.model_cfg["head"]["out_stride"],
                                t["max_objects"], t["gaussian_overlap"], t["min_radius"],
                                velocity=boxes[:, 7:9] if self.velocity else None)
        return {"frame_id": s["token"], "pillars": pillars, "coords": coords, "num_points": num,
                "gt_boxes": boxes[:, :7].copy(), "gt_labels": labels,
                "lidar_to_global": (s["ego_to_global"] @ s["lidar_to_ego"]).astype(np.float64),
                **targets}
