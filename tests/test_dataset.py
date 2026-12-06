"""KITTI dataset tests on a tiny synthetic frame (no download needed),
plus a real-data test that runs once data/kitti is filled."""
import numpy as np
import pytest

from src.config import load_config, project_path
from src.training.dataset import (KittiCalib, KittiDataset, camera_boxes_to_lidar,
                                  read_kitti_labels)

# Ideal KITTI-style calib: camera x = -lidar y, camera y = -lidar z, camera z = lidar x
CALIB = """P0: 700 0 600 0 0 700 180 0 0 0 1 0
P1: 700 0 600 0 0 700 180 0 0 0 1 0
P2: 700 0 600 0 0 700 180 0 0 0 1 0
P3: 700 0 600 0 0 700 180 0 0 0 1 0
R0_rect: 1 0 0 0 1 0 0 0 1
Tr_velo_to_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0
Tr_imu_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0
"""

# Car centred at LiDAR (10, 2, -1.0), h=1.5 -> bottom centre z=-1.75
# -> camera rect bottom centre (x=-2, y=1.75, z=10). ry=0 -> LiDAR yaw = -pi/2.
LABELS = """Car 0.00 0 0.0 100 150 200 250 1.50 1.60 3.90 -2.00 1.75 10.00 0.00
Pedestrian 0.00 0 0.0 300 150 320 250 1.70 0.60 0.80 1.00 1.70 5.00 -1.5708
Car 0.00 0 0.0 100 150 200 250 1.50 1.60 3.90 0.00 1.75 60.00 0.00
DontCare -1 -1 -10 500 150 600 250 -1 -1 -1 -1000 -1000 -1000 -10
"""


@pytest.fixture
def kitti_root(tmp_path):
    base = tmp_path / "training"
    for d in ("velodyne", "calib", "label_2"):
        (base / d).mkdir(parents=True)
    (base / "calib" / "000000.txt").write_text(CALIB)
    (base / "label_2" / "000000.txt").write_text(LABELS)
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-30, 50, (5000, 2)), rng.uniform(-2, 0.5, 5000),
                rng.uniform(0, 1, 5000)].astype(np.float32)
    pts.tofile(base / "velodyne" / "000000.bin")
    return tmp_path


def test_calib_roundtrip(kitti_root):
    calib = KittiCalib(kitti_root / "training/calib/000000.txt")
    p = np.array([[10.0, 2.0, -1.0], [3.0, -4.0, 0.5]])
    np.testing.assert_allclose(calib.rect_to_lidar(calib.lidar_to_rect(p)), p, atol=1e-9)
    np.testing.assert_allclose(calib.lidar_to_rect(p[:1]), [[-2.0, 1.0, 10.0]], atol=1e-9)


def test_box_conversion(kitti_root):
    calib = KittiCalib(kitti_root / "training/calib/000000.txt")
    names, cam = read_kitti_labels(kitti_root / "training/label_2/000000.txt")
    assert names.tolist() == ["Car", "Pedestrian", "Car", "DontCare"]
    box = camera_boxes_to_lidar(cam[:1], calib)[0]
    np.testing.assert_allclose(box[:3], [10.0, 2.0, -1.0], atol=1e-5)    # centre
    np.testing.assert_allclose(box[3:6], [3.9, 1.6, 1.5], atol=1e-5)     # l, w, h
    np.testing.assert_allclose(box[6], -np.pi / 2, atol=1e-5)            # yaw
    ped = camera_boxes_to_lidar(cam[1:2], calib)[0]
    np.testing.assert_allclose(ped[6], 0.0, atol=1e-4)  # ry=-pi/2 -> facing +x


def test_dataset_item(kitti_root):
    ds = KittiDataset(root=kitti_root)
    assert len(ds) == 1
    item = ds[0]
    # far car (60 m) and DontCare filtered out
    assert item["gt_names"].tolist() == ["Car", "Pedestrian"]
    assert item["gt_labels"].tolist() == [0, 1]
    assert item["gt_boxes"].shape == (2, 7)
    rng = ds.pc_range
    p = item["points"]
    assert p[:, 0].min() >= rng[0] and p[:, 0].max() < rng[3]
    assert item["pillars"].shape[1:] == (32, 9)
    assert item["coords"].max() < 256


def test_real_kitti_frame():
    root = project_path(load_config("dataset")["paths"]["kitti_root"])
    if not (root / "training" / "label_2").is_dir():
        pytest.skip("KITTI not downloaded yet")
    ds = KittiDataset()
    item = ds[0]
    assert len(item["points"]) > 1000
    b = item["gt_boxes"]
    if len(b):
        cars = b[item["gt_names"] == "Car"]
        if len(cars):   # real car sizes
            assert 2.5 < cars[:, 3].mean() < 5.5 and 1.2 < cars[:, 4].mean() < 2.2
        assert (b[:, 2] > -3).all() and (b[:, 2] < 1).all()
