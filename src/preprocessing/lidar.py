"""LiDAR preprocessing: load -> crop -> (optional) ground removal -> pillars.

Everything is plain NumPy so it runs the same on Windows, Linux and later
serves as the reference for the HLS pillarization on the FPGA.

Point arrays are (N, C) float32, C >= 4: x, y, z, intensity (LiDAR frame, metres),
plus optional extra columns (nuScenes multi-sweep adds dt = seconds before keyframe).
"""
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- loading
def load_nuscenes_bin(path) -> np.ndarray:
    """nuScenes .pcd.bin = 5 floats per point (x, y, z, intensity, ring). Drop ring."""
    pts = np.fromfile(Path(path), dtype=np.float32).reshape(-1, 5)
    return pts[:, :4].copy()


def load_kitti_bin(path) -> np.ndarray:
    """KITTI velodyne .bin = 4 floats per point (x, y, z, reflectance)."""
    return np.fromfile(Path(path), dtype=np.float32).reshape(-1, 4)


# ---------------------------------------------------------------- crop
def crop_to_range(points: np.ndarray, pc_range) -> np.ndarray:
    """Keep points inside [x_min, y_min, z_min, x_max, y_max, z_max).

    Upper bounds are exclusive so every kept point maps to a valid grid cell.
    """
    # compare in the points' own dtype (here and in points_to_pillars): with NumPy 1.x,
    # mixing a float32 array with a Python float compared in float32 in one place and
    # float64 in the other, so an edge point (-51.2 m) passed the crop and then crashed
    # pillarization
    x0, y0, z0, x1, y1, z1 = np.asarray(pc_range, dtype=points.dtype)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    mask = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (z >= z0) & (z < z1)
    return points[mask]


def remove_close(points: np.ndarray, radius=1.0) -> np.ndarray:
    """Drop points within `radius` metres (xy) of the sensor.

    nuScenes: the car roof shows up as ~30% of the points near the origin.
    The bot will have the same problem with its own chassis.
    """
    keep = np.hypot(points[:, 0], points[:, 1]) >= radius
    return points[keep]


# ---------------------------------------------------------------- ground
def fit_ground_ransac(points: np.ndarray, distance_threshold=0.2,
                      max_iterations=100, seed=0):
    """Fit the ground plane with RANSAC. Returns (ground_mask, plane).

    plane = (a, b, c, d) with a*x + b*y + c*z + d = 0 and |(a,b,c)| = 1.
    Candidates are drawn from the lowest 30% of points and must be roughly
    horizontal (normal within ~14 deg of vertical, |c| >= 0.97), so walls,
    car sides and ramps of junk points can't win. The normal is flipped to
    point up (c > 0).
    """
    rng = np.random.default_rng(seed)
    xyz = points[:, :3].astype(np.float64)
    n = len(xyz)
    if n < 3:
        return np.zeros(n, dtype=bool), None

    low = np.flatnonzero(xyz[:, 2] <= np.percentile(xyz[:, 2], 30))
    if len(low) < 3:
        low = np.arange(n)

    best_mask, best_plane, best_count = np.zeros(n, dtype=bool), None, -1
    for _ in range(max_iterations):
        p1, p2, p3 = xyz[rng.choice(low, 3, replace=False)]
        normal = np.cross(p2 - p1, p3 - p1)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:                       # collinear sample
            continue
        normal /= norm
        if normal[2] < 0:                     # make the normal point up
            normal = -normal
        if abs(normal[2]) < 0.97:             # not horizontal enough
            continue
        d = -normal @ p1
        mask = np.abs(xyz @ normal + d) < distance_threshold
        count = int(mask.sum())
        if count > best_count:
            best_mask, best_count = mask, count
            best_plane = (*normal, d)
    return best_mask, best_plane


def remove_ground(points: np.ndarray, **ransac_kwargs) -> np.ndarray:
    mask, _ = fit_ground_ransac(points, **ransac_kwargs)
    return points[~mask]


# ---------------------------------------------------------------- pillars
def grid_size(pc_range, pillar_size):
    """(nx, ny) number of pillars along x and y."""
    nx = int(round((pc_range[3] - pc_range[0]) / pillar_size[0]))
    ny = int(round((pc_range[4] - pc_range[1]) / pillar_size[1]))
    return nx, ny


def points_to_pillars(points: np.ndarray, pc_range, pillar_size,
                      max_points_per_pillar=32, max_pillars=12000):
    """Group points into vertical pillars (PointPillars input).

    Returns
      pillars    (P, max_points_per_pillar, C + 5) float32, zero-padded. Features:
                 the C point columns (x, y, z, i[, dt]), x-xm, y-ym, z-zm (offset
                 from pillar mean), x-xc, y-yc (offset from pillar centre).
                 KITTI: C = 4 -> 9 features. nuScenes multi-sweep: C = 5 -> 10.
      coords     (P, 2) int32: (ix, iy) grid index of each pillar
      num_points (P,) int32: real points in each pillar (<= max)

    Points must already be cropped to pc_range.
    If there are more than max_pillars non-empty pillars, the densest are kept.
    If a pillar has more than max_points_per_pillar points, the first ones
    (in input order) are kept.
    """
    x0, y0 = pc_range[0], pc_range[1]
    sx, sy = pillar_size[0], pillar_size[1]
    nx, ny = grid_size(pc_range, pillar_size)

    b = np.asarray(pc_range, dtype=points.dtype)     # same dtype as crop_to_range
    if len(points) and (points[:, 0].min() < b[0] or points[:, 1].min() < b[1] or
                        points[:, 0].max() >= b[3] or points[:, 1].max() >= b[4]):
        raise ValueError("points outside pc_range - call crop_to_range first")
    # float64 + clip: a point just inside the upper edge (e.g. x = 40.959999) can
    # round to index nx in float32; it belongs in the last cell
    ix = np.floor((points[:, 0].astype(np.float64) - x0) / sx).astype(np.int64)
    iy = np.floor((points[:, 1].astype(np.float64) - y0) / sy).astype(np.int64)
    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)

    # sort points by pillar id (stable keeps original order inside a pillar)
    pid = iy * nx + ix
    order = np.argsort(pid, kind="stable")
    pts, pid = points[order], pid[order]
    uniq, start, counts = np.unique(pid, return_index=True, return_counts=True)

    # choose which pillars to keep
    if len(uniq) > max_pillars:
        keep_pillars = np.sort(np.argsort(-counts, kind="stable")[:max_pillars])
    else:
        keep_pillars = np.arange(len(uniq))
    new_index = np.full(len(uniq), -1, dtype=np.int64)
    new_index[keep_pillars] = np.arange(len(keep_pillars))

    # per-point: which output pillar, which slot inside it
    pillar_of_point = np.repeat(np.arange(len(uniq)), counts)
    slot = np.arange(len(pts)) - np.repeat(start, counts)
    out_pillar = new_index[pillar_of_point]
    keep = (out_pillar >= 0) & (slot < max_points_per_pillar)
    pts, out_pillar, slot = pts[keep], out_pillar[keep], slot[keep]

    P = len(keep_pillars)
    num_points = np.minimum(counts[keep_pillars], max_points_per_pillar).astype(np.int32)
    u = uniq[keep_pillars]
    coords = np.stack([u % nx, u // nx], axis=1).astype(np.int32)

    # mean xyz of the kept points in each pillar
    sums = np.zeros((P, 3), dtype=np.float64)
    np.add.at(sums, out_pillar, pts[:, :3])
    mean = sums / np.maximum(num_points, 1)[:, None]

    # pillar centre in metres
    centre_x = x0 + (coords[:, 0] + 0.5) * sx
    centre_y = y0 + (coords[:, 1] + 0.5) * sy

    C = points.shape[1]
    feats = np.empty((len(pts), C + 5), dtype=np.float32)
    feats[:, :C] = pts
    feats[:, C:C + 3] = pts[:, :3] - mean[out_pillar]
    feats[:, C + 3] = pts[:, 0] - centre_x[out_pillar]
    feats[:, C + 4] = pts[:, 1] - centre_y[out_pillar]

    pillars = np.zeros((P, max_points_per_pillar, C + 5), dtype=np.float32)
    pillars[out_pillar, slot] = feats
    return pillars, coords, num_points


# ---------------------------------------------------------------- full pipeline
def preprocess(points: np.ndarray, cfg: dict, remove_ground_points=False):
    """Crop (+ optional ground removal) + pillarize using configs/preprocessing.yaml."""
    pts = crop_to_range(points, cfg["point_cloud_range"])
    pts = remove_close(pts, cfg.get("min_range", 0.0))
    if remove_ground_points:
        g = cfg["ground_removal"]
        pts = remove_ground(pts, distance_threshold=g["distance_threshold"],
                            max_iterations=g["max_iterations"])
    p = cfg["pillar"]
    return points_to_pillars(pts, cfg["point_cloud_range"], p["size"],
                             p["max_points_per_pillar"], p["max_pillars"])
