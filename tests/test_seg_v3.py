"""Camera seg net v3: model shape/budget, zoom geometry, Lovasz loss, rare-class sampling."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image                                                         # noqa: E402

from src.fusion.projection import IGNORE, render_labels, scale_K               # noqa: E402
from src.fusion.seg_data import load_zoom_image, repeat_factors, zoom_K        # noqa: E402
from src.fusion.train_seg import iou_from, lovasz_softmax                      # noqa: E402
from src.models.camera_encoder import CameraSegNet, ResNetSegNet, build_seg, count_macs   # noqa: E402


def test_model_shape_budget_and_rebuild():
    m = ResNetSegNet().eval()
    assert m(torch.zeros(1, 3, 224, 400)).shape == (1, 11, 56, 100)
    assert 6 * count_macs(m) < 20e9                        # camera budget in the roadmap
    build_seg(m.cfg).load_state_dict(m.state_dict())
    old = CameraSegNet()
    build_seg(old.cfg).load_state_dict(old.state_dict())   # v1/v2 checkpoints still load


@pytest.mark.parametrize("s,ox,oy", [(1.0, 0, 0), (2.0, 130.5, 90.25), (0.75, -60, -30)])
def test_zoom_label_matches_zoomed_image(tmp_path, s, ox, oy):
    """Draw a box's outline into an 800x450 image; after zooming, image and label must overlap."""
    K = np.array([[630.0, 0, 400], [0, 630.0, 225], [0, 0, 1]])
    T = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])      # lidar x forward
    box, val = np.array([[12.0, 0.5, 0, 4, 3, 2, 0.3]]), np.array([1], np.uint8)
    full = render_labels(box, val, K, T, size=(800, 450))
    p = tmp_path / "a.png"
    Image.fromarray(np.repeat((full * 255)[..., None], 3, 2)).save(p)
    img, (x0, y0, x1, y1) = load_zoom_image(p, s, ox, oy, fill=(0, 0, 0))
    lab = render_labels(box, val, zoom_K(K, s, ox, oy), T)
    small = img[..., 0].reshape(56, 4, 100, 4).mean((1, 3)) > 127
    assert (small & (lab == 1)).sum() / (small | (lab == 1)).sum() > 0.9
    if s == 1:
        assert np.allclose(zoom_K(K, 1, 0, 0), scale_K(K, 1 / 8)) and (x0, y0, x1, y1) == (0, 0, 400, 224)


def test_lovasz():
    lab = torch.randint(0, 11, (2, 8, 8))
    good = torch.nn.functional.one_hot(lab, 11).permute(0, 3, 1, 2).float() * 50
    lab[0, 0] = IGNORE
    assert lovasz_softmax(good, lab) < 1e-4
    x = torch.zeros(2, 11, 8, 8, requires_grad=True)
    loss = lovasz_softmax(x, lab)
    loss.backward()
    assert loss > 0.5 and torch.isfinite(x.grad).all()
    assert lovasz_softmax(good, torch.full_like(lab, IGNORE)) == 0


def test_repeat_factors_and_iou():
    counts = np.zeros((1000, 11), int)
    counts[:, 0], counts[:500, 1], counts[:5, 8] = 5000, 100, 100
    rep, f, r = repeat_factors(counts)
    assert rep[0] > 3 and rep[10] == 1 and rep[900] == 1
    assert np.allclose(iou_from(np.array([[8, 2], [0, 10]])), [8 / 10, 10 / 12])
