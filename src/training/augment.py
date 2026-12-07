"""Global point cloud augmentations. Points (N, 4+), boxes (M, 7) in the LiDAR frame.
Boxes may carry velocity as columns 7, 8 (vx, vy, m/s); it is flipped / rotated /
scaled together with the box. Each function returns new arrays and leaves the
inputs untouched."""
import numpy as np


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def random_flip_y(points, boxes, rng):
    """Mirror left/right (y -> -y) with probability 0.5."""
    points, boxes = points.copy(), boxes.copy()
    if rng.random() < 0.5:
        points[:, 1] *= -1
        boxes[:, 1] *= -1
        boxes[:, 6] = wrap_angle(-boxes[:, 6])
        if boxes.shape[1] >= 9:
            boxes[:, 8] *= -1
    return points, boxes


def global_rotation(points, boxes, rng, limits):
    a = rng.uniform(*limits)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    points, boxes = points.copy(), boxes.copy()
    points[:, :2] = points[:, :2] @ rot.T
    boxes[:, :2] = boxes[:, :2] @ rot.T
    boxes[:, 6] = wrap_angle(boxes[:, 6] + a)
    if boxes.shape[1] >= 9:
        boxes[:, 7:9] = boxes[:, 7:9] @ rot.T
    return points, boxes


def global_scaling(points, boxes, rng, limits):
    s = rng.uniform(*limits)
    points, boxes = points.copy(), boxes.copy()
    points[:, :3] *= s
    boxes[:, :6] *= s
    if boxes.shape[1] >= 9:
        boxes[:, 7:9] *= s
    return points, boxes


def augment(points, boxes, rng, cfg):
    if cfg.get("flip_y", False):
        points, boxes = random_flip_y(points, boxes, rng)
    if cfg.get("rotation"):
        points, boxes = global_rotation(points, boxes, rng, cfg["rotation"])
    if cfg.get("scale"):
        points, boxes = global_scaling(points, boxes, rng, cfg["scale"])
    return points, boxes
