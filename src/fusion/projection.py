"""Camera <-> LiDAR geometry for the fusion side task (PointPainting).

Cached images are 800x450; cam_intrinsic (6,3,3) is for that size and
lidar_to_cam (6,4,4) maps the keyframe LIDAR_TOP frame into each camera.

Seg net: input 400x224 (cached image halved to 400x225, last row dropped),
output stride 4 -> 100x56 score map. Pixel-centre convention everywhere
(same as nuscenes_cache.scaled_intrinsic), so with K_out = scale_K(K, 1/8)
a projected (u, v) of exactly (j, i) is the centre of output cell (row i, col j).

Seg labels: 0 = background, k + 1 = detection class k (dataset.yaml order),
255 = ignore (boxes no lidar point hit).
"""
import numpy as np

SEG_IN = (400, 224)          # w, h
SEG_STRIDE = 4
SEG_OUT = (100, 56)          # w, h
NUM_SEG = 11                 # background + 10 classes
IGNORE = 255

# corner order: bottom 0-3, top 4-7
_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
          (0, 4), (1, 5), (2, 6), (3, 7)]


def scale_K(K, s):
    """Intrinsics after resizing the image by s (pixel-centre convention)."""
    S = np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1.0]])
    return S @ np.asarray(K, dtype=np.float64)


def box_corners(box):
    """(7,) x, y, z(centre), l, w, h, yaw -> (8, 3) corners."""
    x, y, z, l, w, h, yaw = [float(v) for v in box[:7]]
    dx = np.array([0.5, 0.5, -0.5, -0.5] * 2) * l
    dy = np.array([0.5, -0.5, -0.5, 0.5] * 2) * w
    dz = np.array([-0.5] * 4 + [0.5] * 4) * h
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy, z + dz], axis=1)


def clip_near(cam_corners, near=0.2):
    """Corners in the camera frame -> points of the box's part in front of the
    near plane (front corners + edge/plane intersections)."""
    zc = cam_corners[:, 2]
    out = [cam_corners[zc >= near]]
    for a, b in _EDGES:
        za, zb = zc[a], zc[b]
        if (za >= near) != (zb >= near):
            t = (near - za) / (zb - za)
            out.append((cam_corners[a] + t * (cam_corners[b] - cam_corners[a]))[None])
    return np.concatenate(out)


def convex_hull(p):
    """(n, 2) -> hull vertices counter-clockwise (monotone chain)."""
    p = np.unique(p, axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def fill_convex(label, hull, value):
    """Set every cell whose centre (integer coords) lies inside the hull."""
    h, w = label.shape
    if len(hull) < 3:
        return
    x0, y0 = max(int(np.floor(hull[:, 0].min())), 0), max(int(np.floor(hull[:, 1].min())), 0)
    x1, y1 = min(int(np.ceil(hull[:, 0].max())), w - 1), min(int(np.ceil(hull[:, 1].max())), h - 1)
    if x1 < x0 or y1 < y0:
        return
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    inside = np.ones(gx.shape, dtype=bool)
    nxt = np.roll(hull, -1, axis=0)
    for a, b in zip(hull, nxt):                     # CCW -> inside is left of every edge
        inside &= (b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0]) >= 0
    label[y0:y1 + 1, x0:x1 + 1][inside] = value


def render_labels(boxes, values, K, T_cam_from_lidar, size=SEG_OUT, near=0.2):
    """Box-hull segmentation labels for one camera.
    boxes (M, 7) lidar frame; values (M,) label per box (class+1 or IGNORE);
    K for the label resolution. Far boxes are drawn first, near ones on top."""
    w, h = size
    label = np.zeros((h, w), dtype=np.uint8)
    if len(boxes) == 0:
        return label
    R, t = T_cam_from_lidar[:3, :3], T_cam_from_lidar[:3, 3]
    depth = boxes[:, :3] @ R[2] + t[2]
    for k in np.argsort(-depth):
        cam = box_corners(boxes[k]) @ R.T + t
        if cam[:, 2].max() < near:
            continue
        pts = clip_near(cam, near)
        uvw = pts @ np.asarray(K).T
        uv = uvw[:, :2] / uvw[:, 2:3]
        if (uv[:, 0].max() < -0.5 or uv[:, 0].min() > w - 0.5 or
                uv[:, 1].max() < -0.5 or uv[:, 1].min() > h - 0.5):
            continue
        fill_convex(label, convex_hull(uv), values[k])
    return label


def paint_points(xyz, score_maps, Ks_out, Ts, min_depth=0.5):
    """PointPainting: class scores for every point from the seg maps.
    xyz (N, 3) keyframe lidar frame; score_maps (6, C, H, W) uint8 (prob * 255);
    Ks_out (6, 3, 3) intrinsics at the score-map resolution; Ts (6, 4, 4) lidar_to_cam.
    Returns (N, C) float32: mean scores over the cameras that see the point,
    all zeros for points no camera sees."""
    n_cam, C, H, W = score_maps.shape
    xyz = np.asarray(xyz, dtype=np.float32)
    acc = np.zeros((len(xyz), C), dtype=np.float32)
    cnt = np.zeros(len(xyz), dtype=np.float32)
    for c in range(n_cam):
        R = np.asarray(Ts[c][:3, :3], np.float32)
        t = np.asarray(Ts[c][:3, 3], np.float32)
        cam = xyz @ R.T + t
        idx = np.flatnonzero(cam[:, 2] > min_depth)
        if len(idx) == 0:
            continue
        uvw = cam[idx] @ np.asarray(Ks_out[c], np.float32).T
        col = np.floor(uvw[:, 0] / uvw[:, 2] + 0.5).astype(np.int64)
        row = np.floor(uvw[:, 1] / uvw[:, 2] + 0.5).astype(np.int64)
        ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        idx, col, row = idx[ok], col[ok], row[ok]
        acc[idx] += score_maps[c][:, row, col].T
        cnt[idx] += 1
    seen = cnt > 0
    acc[seen] /= (255.0 * cnt[seen])[:, None]
    return acc
