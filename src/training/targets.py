"""CenterPoint-style training targets, loss and box decoding.

Targets live on the head's output grid (pillar grid / out_stride):
  heatmap (C, H, W)       Gaussian peak = 1 at each object's centre cell
  reg     (K, 8 or 10)    dx_off, dy_off, z, log l, log w, log h, sin yaw, cos yaw[, vx, vy]
  reg_mask(K, 8 or 10)    per-channel loss weight (velocity: 0.2, or 0 when unknown)
  ind     (K,)            flat index (row * W + col) of the centre cell
  mask    (K,)            1 for real objects, 0 for padding
"""
import numpy as np
import torch
import torch.nn.functional as F

from src.preprocessing.lidar import grid_size


# ---------------------------------------------------------------- targets (numpy)
def gaussian_radius(height, width, min_overlap=0.1):
    """CenterNet/CenterPoint radius so a box shifted by it keeps IoU >= min_overlap."""
    a1, b1 = 1.0, height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + np.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2 = 4.0, 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + np.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + np.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap, col, row, radius):
    """Max-paint a 2D Gaussian (peak 1) of the given radius into heatmap (H, W)."""
    d = 2 * radius + 1
    sigma = d / 6
    ys, xs = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    h, w = heatmap.shape
    left, right = min(col, radius), min(w - col, radius + 1)
    top, bottom = min(row, radius), min(h - row, radius + 1)
    patch = heatmap[row - top:row + bottom, col - left:col + right]
    gpatch = g[radius - top:radius + bottom, radius - left:radius + right]
    np.maximum(patch, gpatch, out=patch)


def head_grid(pc_range, pillar_size, out_stride):
    nx, ny = grid_size(pc_range, pillar_size)
    return nx // out_stride, ny // out_stride, pillar_size[0] * out_stride, pillar_size[1] * out_stride


def build_targets(boxes, labels, num_classes, pc_range, pillar_size, out_stride,
                  max_objects=128, gaussian_overlap=0.1, min_radius=2,
                  velocity=None, velocity_weight=0.2):
    """velocity: optional (M, 2) vx, vy per box (NaN = unknown) -> 10 reg channels."""
    W, H, vx, vy = head_grid(pc_range, pillar_size, out_stride)
    n_reg = 8 if velocity is None else 10
    heatmap = np.zeros((num_classes, H, W), dtype=np.float32)
    reg = np.zeros((max_objects, n_reg), dtype=np.float32)
    reg_mask = np.ones((max_objects, n_reg), dtype=np.float32)
    ind = np.zeros(max_objects, dtype=np.int64)
    mask = np.zeros(max_objects, dtype=np.float32)
    k = 0
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        if k >= max_objects:
            break
        x, y, z, l, w, h, yaw = [float(v) for v in box[:7]]
        cx, cy = (x - pc_range[0]) / vx, (y - pc_range[1]) / vy
        col, row = int(np.floor(cx)), int(np.floor(cy))
        if not (0 <= col < W and 0 <= row < H) or l <= 0 or w <= 0:
            continue
        r = max(min_radius, int(gaussian_radius(l / vx, w / vy, gaussian_overlap)))
        draw_gaussian(heatmap[lab], col, row, r)
        reg[k, :8] = [cx - col, cy - row, z, np.log(l), np.log(w), np.log(h),
                      np.sin(yaw), np.cos(yaw)]
        if velocity is not None:
            v = velocity[i]
            if np.all(np.isfinite(v)):
                reg[k, 8:] = v
                reg_mask[k, 8:] = velocity_weight
            else:
                reg_mask[k, 8:] = 0.0
        ind[k] = row * W + col
        mask[k] = 1
        k += 1
    return {"heatmap": heatmap, "reg": reg, "reg_mask": reg_mask, "ind": ind, "mask": mask}


# ---------------------------------------------------------------- loss (torch)
def focal_loss(logits, target):
    """CenterNet penalty-reduced focal loss, normalised by number of objects."""
    pred = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg_w = torch.pow(1 - target, 4)
    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_w * (1 - pos)
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def gather_reg(reg_map, ind):
    """reg_map (B, 8, H, W), ind (B, K) -> (B, K, 8)."""
    b, c = reg_map.shape[:2]
    flat = reg_map.reshape(b, c, -1)
    return flat.gather(2, ind[:, None, :].expand(-1, c, -1)).permute(0, 2, 1)


def reg_loss(reg_map, target, ind, mask, weight=None):
    """L1 over real objects; weight (B, K, C) scales channels (velocity, unknown velocity)."""
    pred = gather_reg(reg_map.float(), ind)
    l1 = (pred - target).abs() * mask[..., None]
    if weight is not None:
        l1 = l1 * weight
    return l1.sum() / (mask.sum().clamp(min=1.0) * target.shape[-1])


def detection_loss(out, batch, reg_weight=2.0):
    hm = focal_loss(out["heatmap"], batch["heatmap"])
    rg = reg_loss(out["reg"], batch["reg"], batch["ind"], batch["mask"], batch.get("reg_mask"))
    return hm + reg_weight * rg, {"hm": hm.item(), "reg": rg.item()}


# ---------------------------------------------------------------- decode
@torch.no_grad()
def decode(out, pc_range, pillar_size, out_stride, score_threshold=0.1, max_detections=100):
    """Network output -> list (per frame) of dicts with numpy boxes (n,7), scores, labels
    (+ velocity (n,2) if the head predicts it)."""
    W, H, vx, vy = head_grid(pc_range, pillar_size, out_stride)
    hm = torch.sigmoid(out["heatmap"].float())
    reg = out["reg"].float()
    peak = F.max_pool2d(hm, 3, stride=1, padding=1)
    hm = hm * (peak == hm)                       # keep local maxima only ("max-pool NMS")
    b, c = hm.shape[:2]
    k = min(max_detections, c * H * W)
    scores, inds = hm.reshape(b, -1).topk(k)
    labels = inds // (H * W)
    pix = inds % (H * W)
    rows, cols = (pix // W).float(), (pix % W).float()
    r = gather_reg(reg, pix)                     # (B, K, 8 or 10)
    x = (cols + r[..., 0]) * vx + pc_range[0]
    y = (rows + r[..., 1]) * vy + pc_range[1]
    dims = torch.exp(r[..., 3:6].clamp(max=4.0))
    yaw = torch.atan2(r[..., 6], r[..., 7])
    boxes = torch.cat([x[..., None], y[..., None], r[..., 2:3], dims, yaw[..., None]], dim=-1)
    results = []
    for i in range(b):
        keep = scores[i] >= score_threshold
        det = {"boxes": boxes[i][keep].cpu().numpy(),
               "scores": scores[i][keep].cpu().numpy(),
               "labels": labels[i][keep].cpu().numpy()}
        if r.shape[-1] >= 10:
            det["velocity"] = r[i, :, 8:10][keep].cpu().numpy()
        results.append(det)
    return results
