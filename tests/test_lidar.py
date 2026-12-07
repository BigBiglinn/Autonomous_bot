import numpy as np
import pytest

from src.config import load_config, project_path
from src.preprocessing.lidar import (crop_to_range, fit_ground_ransac, grid_size,
                                     load_nuscenes_bin, points_to_pillars, preprocess,
                                     remove_close)

RANGE = [-20.48, -20.48, -3.0, 20.48, 20.48, 1.0]
PILLAR = [0.16, 0.16, 4.0]


def pts(*rows):
    return np.array(rows, dtype=np.float32)


def test_crop_drops_out_of_range():
    p = pts([0, 0, 0, 1], [25, 0, 0, 1], [0, 0, -5, 1], [20.48, 0, 0, 1])
    out = crop_to_range(p, RANGE)
    assert len(out) == 1          # only the origin point; 20.48 is excluded


def test_remove_close():
    p = pts([0.3, 0.2, 0, 1], [1.5, 0, 0, 1])
    assert remove_close(p, 1.0).tolist() == [[1.5, 0, 0, 1]]


def test_grid_is_256():
    assert grid_size(RANGE, PILLAR) == (256, 256)


def test_two_points_same_pillar():
    p = pts([0.01, 0.01, -1.0, 5], [0.03, 0.05, -0.5, 7])
    pillars, coords, num = points_to_pillars(p, RANGE, PILLAR)
    assert pillars.shape == (1, 32, 9)
    assert num.tolist() == [2]
    assert coords.tolist() == [[128, 128]]           # (0,0) is the grid centre
    # offset from pillar mean
    np.testing.assert_allclose(pillars[0, 0, 4:7], [-0.01, -0.02, -0.25], atol=1e-6)
    # offset from pillar centre (centre = 0.08, 0.08)
    np.testing.assert_allclose(pillars[0, 0, 7:9], [-0.07, -0.07], atol=1e-6)
    # padding stays zero
    assert not pillars[0, 2:].any()


def test_max_points_per_pillar_cap():
    p = np.tile(pts([0.05, 0.05, 0.0, 1]), (50, 1))
    pillars, _, num = points_to_pillars(p, RANGE, PILLAR, max_points_per_pillar=32)
    assert num.tolist() == [32]


def test_max_pillars_keeps_densest():
    dense = np.tile(pts([0.05, 0.05, 0.0, 1]), (5, 1))
    sparse = pts([5.0, 5.0, 0.0, 1], [-5.0, -5.0, 0.0, 1])
    pillars, coords, num = points_to_pillars(np.vstack([sparse, dense]), RANGE, PILLAR,
                                             max_pillars=1)
    assert coords.tolist() == [[128, 128]] and num.tolist() == [5]


def test_uncropped_points_raise():
    with pytest.raises(ValueError):
        points_to_pillars(pts([30, 0, 0, 1]), RANGE, PILLAR)


def test_ransac_finds_flat_ground():
    rng = np.random.default_rng(1)
    ground = np.c_[rng.uniform(-15, 15, (2000, 2)), rng.normal(-1.8, 0.03, 2000), np.ones(2000)]
    box = np.c_[rng.uniform(2, 4, (300, 2)), rng.uniform(-1.0, 0.5, 300), np.ones(300)]
    cloud = np.vstack([ground, box]).astype(np.float32)
    mask, plane = fit_ground_ransac(cloud, distance_threshold=0.2)
    assert mask[:2000].mean() > 0.98      # ground found
    assert mask[2000:].mean() < 0.05      # box kept
    assert abs(plane[2]) > 0.99           # normal is vertical


def test_real_nuscenes_frame():
    lidar_dir = project_path(load_config("dataset")["paths"]["nuscenes_root"]) / "samples" / "LIDAR_TOP"
    files = sorted(lidar_dir.glob("*.pcd.bin"))
    if not files:
        pytest.skip("nuScenes samples not present")
    cfg = load_config("preprocessing")
    raw = load_nuscenes_bin(files[0])
    pillars, coords, num = preprocess(raw, cfg, remove_ground_points=True)
    assert raw.shape[1] == 4 and len(raw) > 10000
    assert 0 < len(pillars) <= cfg["pillar"]["max_pillars"]
    assert coords[:, 0].max() < 256 and coords[:, 1].max() < 256
    assert (num >= 1).all()


def test_real_nuscenes_ground_is_flat():
    """Ground in nuScenes LIDAR_TOP sits ~1.8 m below the sensor."""
    from src.preprocessing.lidar import crop_to_range as crop
    lidar_dir = project_path(load_config("dataset")["paths"]["nuscenes_root"]) / "samples" / "LIDAR_TOP"
    files = sorted(lidar_dir.glob("*.pcd.bin"))
    if not files:
        pytest.skip("nuScenes samples not present")
    cfg = load_config("preprocessing")
    p = remove_close(crop(load_nuscenes_bin(files[0]), cfg["point_cloud_range"]), cfg["min_range"])
    _, (a, b, c, d) = fit_ground_ransac(p)
    assert c > 0.97
    assert -2.2 < -d / c < -1.4       # plane height at x = y = 0


def test_point_just_below_upper_edge():
    """Regression: x = 40.959999 used to round to grid index 256 and raise."""
    rng = [0.0, -20.48, -3.0, 40.96, 20.48, 1.0]
    p = pts([np.nextafter(np.float32(40.96), np.float32(0)), 20.479998, 0, 1], [1.0, -20.48, 0, 1])
    p = crop_to_range(p, rng)
    assert len(p) == 2
    _, coords, _ = points_to_pillars(p, rng, PILLAR)
    assert coords[:, 0].max() == 255 and coords[:, 1].max() <= 255


def test_crop_then_pillarize_edge_point_float32():
    """Regression: float32 point at float32(-51.2) must not survive crop and then fail pillarization."""
    import numpy as np
    from src.preprocessing.lidar import crop_to_range, points_to_pillars
    rng = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    xyz = np.array([[-5120, 0, 0], [0, -5120, 0], [5119, 5119, 0], [0, 0, 0]], np.int16)
    pts = np.c_[xyz / np.float32(100), np.ones(4)].astype(np.float32)
    kept = crop_to_range(pts, rng)
    points_to_pillars(kept, rng, [0.2, 0.2, 8.0], 20, 30000)   # must not raise
