"""Camera segmentation net for PointPainting (fusion side task).

Small encoder-decoder: 400x224 RGB in, 11-class scores at stride 4 (100x56) out.
Only Conv / BN / ReLU / ConvTranspose / concat, so the Vitis AI DPU can run it.
~2 GMAC per image at the default widths -> ~12 GMAC for 6 cameras.
Input normalisation (mean/std) happens outside the net (ARM side on the board).
"""
import torch
from torch import nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def cbr(c_in, c_out, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, stride, k // 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def up(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 2, 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class CameraSegNet(nn.Module):
    def __init__(self, num_classes=11, widths=(32, 64, 128, 192), dec=(96, 64)):
        super().__init__()
        c0, c1, c2, c3 = widths
        self.cfg = {"num_classes": num_classes, "widths": list(widths), "dec": list(dec)}
        self.stem = cbr(3, c0, 3, 2)                                        # /2
        self.s1 = nn.Sequential(cbr(c0, c1, 3, 2), cbr(c1, c1))             # /4
        self.s2 = nn.Sequential(cbr(c1, c2, 3, 2), cbr(c2, c2), cbr(c2, c2))  # /8
        self.s3 = nn.Sequential(cbr(c2, c3, 3, 2), cbr(c3, c3), cbr(c3, c3))  # /16
        self.up3 = up(c3, c2)
        self.f2 = cbr(2 * c2, dec[0])
        self.up2 = up(dec[0], c1)
        self.f1 = cbr(2 * c1, dec[1])
        self.cls = nn.Conv2d(dec[1], num_classes, 1)

    def forward(self, x):
        x1 = self.s1(self.stem(x))
        x2 = self.s2(x1)
        x3 = self.s3(x2)
        y = self.f2(torch.cat([self.up3(x3), x2], 1))
        y = self.f1(torch.cat([self.up2(y), x1], 1))
        return self.cls(y)


def count_macs(model, size=(224, 400)):
    """Multiply-accumulates of conv layers for one image (h, w)."""
    macs = [0]

    def hook(mod, inp, out):
        k = mod.kernel_size[0] * mod.kernel_size[1]
        if isinstance(mod, nn.ConvTranspose2d):
            macs[0] += inp[0].numel() // inp[0].shape[0] * mod.out_channels * k
        else:
            macs[0] += out.numel() // out.shape[0] * mod.in_channels // mod.groups * k

    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, *size, device=next(model.parameters()).device))
    model.train(was)
    for h in hs:
        h.remove()
    return macs[0]
