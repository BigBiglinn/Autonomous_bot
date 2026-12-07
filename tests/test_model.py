"""Model, targets, loss, decode, metric and a tiny overfit run - all on CPU, no download."""
import copy

import numpy as np
import pytest
import torch

from src.config import load_config, project_path
from src.models.lidar_encoder import PillarFeatureNet, PointPillarsScatter
from src.models.pointpillars import PointPillars, count_params_and_macs
from src.training.augment import augment
from src.training.targets import build_targets, decode, detection_loss, focal_loss
from src.training.torch_dataset import KittiDetection, collate
from src.training.validate import average_precision, evaluate_detections

RANGE = [0.0, -20.48, -3.0, 40.96, 20.48, 1.0]
PILLAR = [0.16, 0.16, 4.0]
MCFG = load_config("model")
TINY = copy.deepcopy(MCFG)
TINY["backbone"].update(layer_nums=[1, 1, 1], num_filters=[16, 32, 32],
                        num_upsample_filters=[16, 16, 16])
TINY["pfn"]["out_channels"] = 16
TINY["head"]["shared_channels"] = 16

BOXES = np.array([[10.0, 2.0, -1.0, 3.9, 1.6, 1.5, 0.3],
                  [25.3, -7.7, -0.8, 0.8, 0.6, 1.7, -2.0],
                  [5.1, 12.4, -1.2, 1.8, 0.6, 1.7, 3.0]], dtype=np.float32)
LABELS = np.array([0, 1, 2])


def test_pfn_ignores_padding():
    torch.manual_seed(0)
    pfn = PillarFeatureNet(9, 16).eval()
    pillars = torch.randn(5, 32, 9)
    num = torch.tensor([1, 3, 32, 7, 2])
    a = pfn(pillars, num)
    junk = pillars.clone()
    for i, n in enumerate(num):
        junk[i, n:] = 100.0              # garbage in padded slots
    assert torch.allclose(a, pfn(junk, num))
    assert a.shape == (5, 16)


def test_scatter_puts_feature_in_right_cell():
    sc = PointPillarsScatter(nx=8, ny=4)
    feats = torch.arange(6, dtype=torch.float32).view(2, 3)
    coords = torch.tensor([[0, 5, 1], [1, 2, 3]])     # (batch, ix, iy)
    bev = sc(feats, coords, 2)
    assert bev.shape == (2, 3, 4, 8)
    assert bev[0, :, 1, 5].tolist() == [0, 1, 2]
    assert bev[1, :, 3, 2].tolist() == [3, 4, 5]
    assert bev.abs().sum() == 15


def test_full_model_shapes_and_macs():
    model = PointPillars(MCFG, RANGE, PILLAR).eval()
    P = 500
    batch = {"pillars": torch.randn(P, 32, 9), "num_points": torch.randint(1, 33, (P,)),
             "coords": torch.c_[torch.randint(0, 2, (P, 1)), torch.randint(0, 256, (P, 2))]
             if hasattr(torch, "c_") else
             torch.cat([torch.randint(0, 2, (P, 1)), torch.randint(0, 256, (P, 2))], 1),
             "batch_size": 2}
    out = model(batch)
    assert out["heatmap"].shape == (2, 3, 128, 128)
    assert out["reg"].shape == (2, 8, 128, 128)
    params, macs = count_params_and_macs(model, batch)
    assert 3e6 < params < 8e6            # stock PointPillars is ~4.8 M
    assert macs > 1e9


def test_targets_then_decode_roundtrip():
    t = build_targets(BOXES, LABELS, 3, RANGE, PILLAR, 2)
    assert t["mask"].sum() == 3
    for k, lab in enumerate(LABELS):
        assert t["heatmap"][lab].reshape(-1)[t["ind"][k]] == 1.0      # peak at centre cell
    # build a "perfect" network output from the targets
    hm = torch.from_numpy(t["heatmap"])[None]
    logits = torch.logit(hm.clamp(1e-6, 1 - 1e-6))
    reg = torch.zeros(1, 8, 128, 128)
    for k in range(3):
        reg.view(1, 8, -1)[0, :, t["ind"][k]] = torch.from_numpy(t["reg"][k])
    det = decode({"heatmap": logits, "reg": reg}, RANGE, PILLAR, 2, score_threshold=0.99)[0]
    assert len(det["boxes"]) == 3
    order = np.argsort(det["boxes"][:, 0])
    np.testing.assert_allclose(det["boxes"][order], BOXES[np.argsort(BOXES[:, 0])], atol=1e-4)
    assert sorted(det["labels"].tolist()) == [0, 1, 2]


def test_focal_loss_prefers_correct_heatmap():
    t = torch.from_numpy(build_targets(BOXES, LABELS, 3, RANGE, PILLAR, 2)["heatmap"])[None]
    good = torch.logit(t.clamp(0.01, 0.99))
    bad = torch.full_like(t, -2.19)
    assert focal_loss(good, t) < 0.1 * focal_loss(bad, t)


def test_augment_keeps_points_inside_boxes():
    rng = np.random.default_rng(3)
    box = BOXES[:1]
    pts = np.array([[10.0, 2.0, -1.0, 0.5], [11.5, 2.3, -1.0, 0.5]], dtype=np.float32)
    for _ in range(10):
        p2, b2 = augment(pts, box, rng, {"flip_y": True, "rotation": [-0.8, 0.8], "scale": [0.95, 1.05]})
        x, y, _, l, w, _, yaw = b2[0]
        d = p2[:, :2] - [x, y]
        local_x = d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)
        local_y = -d[:, 0] * np.sin(yaw) + d[:, 1] * np.cos(yaw)
        assert (np.abs(local_x) <= l / 2 + 1e-4).all() and (np.abs(local_y) <= w / 2 + 1e-4).all()


def test_ap_metric():
    assert average_precision([1, 1], np.array([.9, .8]), 2) == pytest.approx(1.0)
    assert average_precision([0, 0], np.array([.9, .8]), 2) == 0.0
    gts = [{"boxes": BOXES, "labels": LABELS}]
    perfect = [{"boxes": BOXES, "labels": LABELS, "scores": np.ones(3)}]
    res = evaluate_detections(perfect, gts, ["Car", "Pedestrian", "Cyclist"])
    assert res["mAP"] == pytest.approx(1.0)
    shifted = [{"boxes": BOXES + [1.5, 0, 0, 0, 0, 0, 0], "labels": LABELS, "scores": np.ones(3)}]
    res = evaluate_detections(shifted, gts, ["Car", "Pedestrian", "Cyclist"])
    assert res["Car"]["0.5m"] == 0.0 and res["Car"]["2m"] == pytest.approx(1.0)


# ------------------------------------------------ uses the synthetic KITTI frame from test_dataset
from tests.test_dataset import kitti_root  # noqa: E402,F401  (pytest fixture)


def test_detection_dataset_and_collate(kitti_root):
    ds = KittiDetection(root=kitti_root, augment=True)
    s = ds[0]
    assert s["heatmap"].shape == (3, 128, 128) and s["mask"].sum() == 2   # far car filtered
    b = collate([s, ds[0]])
    assert b["coords"].shape[1] == 3 and set(b["coords"][:, 0].tolist()) == {0, 1}
    assert b["heatmap"].shape == (2, 3, 128, 128)


def test_tiny_model_overfits_one_frame(kitti_root):
    torch.manual_seed(0)
    ds = KittiDetection(root=kitti_root, augment=False, model_cfg=MCFG)
    batch = collate([ds[0]])
    model = PointPillars(TINY, ds.pc_range, PILLAR)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(40):
        loss, _ = detection_loss(model(batch), batch)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0], losses[::5]


def test_real_kitti_detection_sample():
    root = project_path(load_config("dataset")["paths"]["kitti_root"])
    if not (root / "training" / "label_2").is_dir():
        pytest.skip("KITTI not downloaded yet")
    ds = KittiDetection("train", augment=False, max_frames=1)
    s = ds[0]
    assert len(s["pillars"]) > 1000
    assert s["mask"].sum() == len(s["gt_boxes"])
