"""Class-balanced sampling (CBGS-style) for nuScenes.

nuScenes is ~40% cars and only ~1% buses/trailers by box count. Instead of
duplicating the dataset 4-5x like the original CBGS (too slow on a laptop),
each epoch draws `num_samples` frames: pick a class uniformly, then a random
frame that contains that class. Rare-class frames get seen much more often;
the epoch length stays whatever you choose.
"""
import numpy as np
import torch


def class_frame_sets(entries, classes):
    """entries: per-frame dicts with a 'boxes' {class: count} map (the cache index).
    Returns one index array per class (frames containing that class)."""
    sets = [[] for _ in classes]
    for i, e in enumerate(entries):
        for c, name in enumerate(classes):
            if e["boxes"].get(name, 0) > 0:
                sets[c].append(i)
    return [np.array(s, dtype=np.int64) for s in sets]


class ClassBalancedSampler(torch.utils.data.Sampler):
    def __init__(self, class_sets, num_samples, seed=0):
        self.sets = [s for s in class_sets if len(s)]
        self.num_samples = int(num_samples)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1000 * self.epoch)
        cls = rng.integers(0, len(self.sets), self.num_samples)
        out = np.empty(self.num_samples, dtype=np.int64)
        for c, s in enumerate(self.sets):
            m = cls == c
            out[m] = s[rng.integers(0, len(s), int(m.sum()))]
        return iter(out.tolist())
