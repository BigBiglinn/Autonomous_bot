"""nuScenes cache + dataset. The synthetic tests need no download; the last
test runs on the real cache if it has been built."""
import json

import numpy as np
import pytest
import torch

from src.config import load_config, project_path
from src.data.nuscenes_cache import encode_points, scaled_intrinsic
from src.data.nuscenes_dataset import decode_points, project_to_camera
from src.data.nuscenes_db import invert, make_transform, quat_to_rot, transform_points, yaw_of
from src.models.pointpillars import PointPillars
from src.training.augment import augment
from src.training.targets import build_targets, decode, detection_loss
from src.training.torch_dataset import collate


def yaw_quat(a):
    return [np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)]


def test_quaternion_and_inverse():
    q = [0.7071068, 0.0, 0.0, 0.7071068]                 # 90 deg about z
    np.testing.assert_allclose(quat_to_rot(q) @ [1, 0, 0], [0, 1, 0], atol=1e-6)
    T = make_transform([1, 2, 3], [0.9, 0.1, -0.3, 0.2])
    np.testing.assert_allclose(invert(T) @ T, np.eye(4), atol=1e-9)
    assert yaw_of(quat_to_rot(yaw_quat(2.5))) == pytest.approx(2.5)


def test_box_global_to_lidar_matches_points():
    """A point at the front of a box in the global frame must still be at the box
    front after both go through the same global -> lidar transform."""
    T_g_from_l = make_transform([100, 50, 2], yaw_quat(0.7))
    T = invert(T_g_from_l)
    centre, yaw_g, l = np.array([110.0, 55.0, 1.0]), 1.2, 4.0
    front_g = centre + [np.cos(yaw_g) * l / 2, np.sin(yaw_g) * l / 2, 0]
    c_l = transform_points(T, centre[None])[0]
    yaw_l = yaw_of(T[:3, :3] @ quat_to_rot(yaw_quat(yaw_g)))
    front_l = transform_points(T, front_g[None])[0]
    np.testing.assert_allclose(c_l + [np.cos(yaw_l) * l / 2, np.sin(yaw_l) * l / 2, 0], front_l, atol=1e-9)


def test_point_encoding_roundtrip():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-54, 54, (1000, 3)).astype(np.float32)
    inten = rng.uniform(0, 255, 1000).astype(np.float32)
    xyz_cm, i8 = encode_points(xyz, inten)
    z = {"xyz_cm": xyz_cm, "intensity": i8, "sweep_counts": np.array([600, 400], np.int32),
         "sweep_dt": np.array([0.0, 0.05], np.float32)}
    p = decode_points(z)
    assert np.abs(p[:, :3] - xyz).max() <= 0.005 + 1e-6
    assert p[:600, 4].max() == 0 and np.allclose(p[600:, 4], 0.05)
    assert len(decode_points(z, nsweeps=1)) == 600
    assert 0 <= p[:, 3].min() and p[:, 3].max() <= 1


def test_scaled_intrinsic_maps_pixels():
    K = np.array([[1266.0, 0, 816.0], [0, 1266.0, 491.0], [0, 0, 1]])
    T = np.eye(4)
    pt = np.array([[2.0, 1.0, 10.0]])
    u, v, _, _ = project_to_camera(pt, K, T, (1600, 900))
    u2, v2, _, m = project_to_camera(pt, scaled_intrinsic(K, 0.5), T, (800, 450))
    assert m[0]
    assert u2[0] == pytest.approx((u[0] + 0.5) * 0.5 - 0.5)
    assert v2[0] == pytest.approx((v[0] + 0.5) * 0.5 - 0.5)


def test_augment_moves_velocity_with_box():
    rng = np.random.default_rng(1)
    pts = np.zeros((1, 5), np.float32)
    box = np.array([[10, 0, 0, 4, 2, 1.5, 0.0, 3.0, 0.0]], np.float32)   # driving along +x
    for _ in range(10):
        _, b = augment(pts, box, rng, {"flip_y": True, "rotation": [-3, 3], "scale": [0.9, 1.1]})
        # velocity must still point along the box heading
        assert np.arctan2(b[0, 8], b[0, 7]) == pytest.approx(b[0, 6], abs=1e-5)


def test_velocity_targets_and_decode():
    rng_ = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    pil = [0.2, 0.2, 8.0]
    boxes = np.array([[10.0, 5.0, -1.0, 4.0, 1.8, 1.5, 0.3], [-20.0, 3.0, -1.0, 0.7, 0.7, 1.7, 1.0]], np.float32)
    vel = np.array([[2.0, -1.0], [np.nan, np.nan]], np.float32)
    t = build_targets(boxes, np.array([0, 8]), 10, rng_, pil, 2, 500, velocity=vel)
    assert t["reg"].shape == (500, 10)
    np.testing.assert_allclose(t["reg"][0, 8:], [2.0, -1.0])
    assert t["reg_mask"][0, 8] == pytest.approx(0.2) and t["reg_mask"][1, 8] == 0
    assert np.isfinite(t["reg"]).all()
    hm = torch.logit(torch.from_numpy(t["heatmap"])[None].clamp(1e-6, 1 - 1e-6))
    reg = torch.zeros(1, 10, 256, 256)
    for k in range(2):
        reg.view(1, 10, -1)[0, :, t["ind"][k]] = torch.from_numpy(t["reg"][k])
    det = decode({"heatmap": hm, "reg": reg}, rng_, pil, 2, score_threshold=0.99)[0]
    i = int(np.argmax(det["boxes"][:, 0]))
    np.testing.assert_allclose(det["velocity"][i], [2.0, -1.0], atol=1e-5)


def test_nuscenes_model_trains_on_synthetic_frame():
    from src.preprocessing.lidar import points_to_pillars
    from src.training.nuscenes_torch import nuscenes_model_cfg
    torch.manual_seed(0)
    ds_cfg, mcfg = load_config("dataset"), load_config("model")
    m = nuscenes_model_cfg(mcfg, ds_cfg)
    m["backbone"].update(layer_nums=[1, 1, 1], num_filters=[16, 32, 32], num_upsample_filters=[16, 16, 16])
    m["pfn"]["out_channels"] = 16
    m["head"]["shared_channels"] = 16
    n = ds_cfg["nuscenes"]
    rng = np.random.default_rng(0)
    box = np.array([[8.0, 4.0, -1.0, 4.0, 1.8, 1.5, 0.4]], np.float32)
    pts = np.c_[rng.uniform(-1.5, 1.5, (400, 2)) + box[0, :2], rng.uniform(-1.7, -0.3, 400),
                rng.uniform(0, 1, 400), rng.choice([0.0, 0.05], 400)].astype(np.float32)
    pil, coords, num = points_to_pillars(pts, n["point_cloud_range"], n["pillar"]["size"], 20, 30000)
    assert pil.shape[2] == 10
    t = build_targets(box, np.array([0]), 10, n["point_cloud_range"], n["pillar"]["size"], 2, 500,
                      velocity=np.array([[1.0, 0.5]], np.float32))
    batch = collate([{"frame_id": "x", "pillars": pil, "coords": coords, "num_points": num,
                      "gt_boxes": box, "gt_labels": np.array([0]), **t}])
    model = PointPillars(m, n["point_cloud_range"], n["pillar"]["size"])
    out = model(batch)
    assert out["reg"].shape[1] == 10 and out["heatmap"].shape[1] == 10
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(30):
        loss, _ = detection_loss(model(batch), batch)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0]


def test_real_cache_sample():
    ncfg = load_config("dataset")["nuscenes"]
    idx = project_path(ncfg["cache_root"]) / ncfg["version"] / "index.json"
    if not idx.is_file():
        pytest.skip("nuScenes cache not built yet")
    from src.training.nuscenes_torch import NuScenesDetection
    meta = json.loads(idx.read_text())["meta"]
    assert meta["settings"]["nsweeps"] >= ncfg["nsweeps"]
    ds = NuScenesDetection("train", augment=True, max_frames=3)
    s = ds[2]
    assert s["pillars"].shape[1:] == (20, 10)
    assert s["heatmap"].shape == (10, 256, 256)
    assert s["mask"].sum() == len(s["gt_boxes"]) > 0


# ---------------------------------------------------------------- GT database, CBGS, export
from src.data.nuscenes_db import rot_to_quat  # noqa: E402
from src.data.nuscenes_gtdb import GTSampler, bev_overlap, extract_objects, points_in_box  # noqa: E402
from src.training.cbgs import ClassBalancedSampler, class_frame_sets  # noqa: E402


def test_rot_to_quat_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        np.testing.assert_allclose(rot_to_quat(quat_to_rot(q)), q, atol=1e-9)


def test_bev_overlap():
    a = np.array([[0, 0, 0, 4, 2, 1.5, 0.0]])
    b = np.array([[3.9, 0, 0, 4, 2, 1.5, 0.0],          # touches/overlaps along x
                  [0, 2.2, 0, 4, 2, 1.5, 0.0],          # 0.2 m gap in y
                  [2.5, 1.5, 0, 4, 2, 1.5, 0.785],      # rotated corner overlap
                  [3.2, 2.2, 0, 2, 0.5, 1.5, 0.785]])   # rotated, near the corner but clear
    assert bev_overlap(a, b)[0].tolist() == [True, False, True, False]
    assert bev_overlap(b, a)[:, 0].tolist() == [True, False, True, False]


def make_db(tmp_path, n_per_class=20):
    rng = np.random.default_rng(0)
    pts, label, start, count, box, vel, nl, tok = [], [], [], [], [], [], [], []
    s = 0
    for c in range(10):
        for k in range(n_per_class):
            b = [rng.uniform(-40, 40), rng.uniform(-40, 40), -1.0, 4.0, 2.0, 1.5, rng.uniform(-3, 3)]
            p = np.c_[rng.uniform(-1, 1, (30, 3)), rng.uniform(0, 1, 30), rng.choice([0, 0.05, 0.45], 30)]
            pts.append(p); label.append(c); start.append(s); count.append(30); s += 30
            box.append(b); vel.append([1.0, 0.0]); nl.append(30); tok.append(f"t{c}_{k}")
    np.save(tmp_path / "points.npy", np.concatenate(pts).astype(np.float16))
    np.savez(tmp_path / "objects.npz", label=np.array(label, np.int16), start=np.array(start),
             count=np.array(count), box=np.array(box, np.float32), velocity=np.array(vel, np.float32),
             num_lidar_pts=np.array(nl), token=np.array(tok))
    return tmp_path


def test_gt_sampler_pastes_without_collisions(tmp_path):
    classes = load_config("dataset")["nuscenes"]["classes"]
    groups = load_config("training")["nuscenes"]["gt_sampling"]["sample_groups"]
    smp = GTSampler(make_db(tmp_path), classes, groups, max_dt=0.1)
    rng = np.random.default_rng(1)
    scene_pts = np.c_[rng.uniform(-50, 50, (5000, 3)), np.zeros((5000, 2))].astype(np.float32)
    boxes = np.array([[0, 0, -1, 4, 2, 1.5, 0, 0, 0]], np.float32)
    labels = np.array([0])
    p2, b2, l2 = smp.sample(scene_pts, boxes, labels, rng)
    assert len(b2) > 1 and len(b2) == len(l2) and b2.shape[1] == 9
    ov = bev_overlap(b2, b2)
    np.fill_diagonal(ov, False)
    assert not ov.any()
    for b in b2[1:]:                                   # pasted objects carry their points
        assert points_in_box(p2, b).sum() > 0
    assert p2[:, 4].max() <= 0.1                       # dt filter
    assert (np.bincount(l2, minlength=10) >= 1).all()
    import pickle                                     # workers get a copy without the mmap
    assert pickle.loads(pickle.dumps(smp))._db is None


def test_extract_objects_relative_points():
    box = np.array([[10.0, 5.0, -1.0, 4.0, 2.0, 1.5, 0.5]], np.float32)
    rng = np.random.default_rng(0)
    local = np.c_[rng.uniform(-1.9, 1.9, 100), rng.uniform(-0.9, 0.9, 100), rng.uniform(-0.7, 0.7, 100)]
    c, s_ = np.cos(0.5), np.sin(0.5)
    world = np.c_[local[:, 0] * c - local[:, 1] * s_ + 10, local[:, 0] * s_ + local[:, 1] * c + 5,
                  local[:, 2] - 1]
    outside = np.c_[rng.uniform(20, 30, (200, 2)), np.zeros(200)]
    pts = np.c_[np.r_[world, outside], np.zeros((300, 2))].astype(np.float32)
    sample = {"points": pts, "gt_boxes": box, "gt_names": np.array(["car"]),
              "gt_num_lidar_pts": np.array([100]), "gt_velocity": np.zeros((1, 2), np.float32),
              "gt_token": np.array(["a"])}
    objs = extract_objects(sample, load_config("dataset")["nuscenes"]["classes"], 5)
    assert len(objs) == 1 and len(objs[0][1]) == 100
    assert np.abs(objs[0][1][:, :2]).max() < 2.2       # stored relative to the centre


def test_class_balanced_sampler():
    classes = ["car", "bus"]
    entries = [{"boxes": {"car": 5}}] * 95 + [{"boxes": {"car": 1, "bus": 1}}] * 5
    sets = class_frame_sets(entries, classes)
    smp = ClassBalancedSampler(sets, 1000, seed=0)
    idx = np.array(list(smp))
    assert len(idx) == 1000
    assert 0.45 < (idx >= 95).mean() < 0.6             # bus frames: 5% of data, ~50% of draws
    smp.set_epoch(1)
    assert list(smp) != idx.tolist()


def test_export_box_roundtrip():
    from src.inference.nuscenes_eval import to_nuscenes_boxes
    T = make_transform([500.0, 1200.0, 1.8], [0.9, 0.0, 0.0, 0.43])
    det = {"boxes": np.array([[10.0, 5.0, -1.0, 4.0, 2.0, 1.5, 0.3]]), "scores": np.array([0.9]),
           "labels": np.array([0]), "velocity": np.array([[3.0, 0.0]])}
    r = to_nuscenes_boxes(det, "tok", ["car"], T)[0]
    back = invert(T)
    c = transform_points(back, np.array([r["translation"]]))[0]
    np.testing.assert_allclose(c, [10.0, 5.0, -1.0], atol=1e-6)
    assert yaw_of(back[:3, :3] @ quat_to_rot(r["rotation"])) == pytest.approx(0.3)
    assert r["size"] == [2.0, 4.0, 1.5] and r["attribute_name"] == "vehicle.moving"
    assert np.hypot(*r["velocity"]) == pytest.approx(3.0)
