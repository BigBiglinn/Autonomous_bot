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
RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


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


class BasicBlock(nn.Module):
    """ResNet basic block. Same parameter names as torchvision (so ImageNet weights load),
    but with two separate ReLUs: the Vitis AI quantizer does not like reused modules."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu2 = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                            nn.BatchNorm2d(c_out))

    def forward(self, x):
        y = self.bn2(self.conv2(self.relu1(self.bn1(self.conv1(x)))))
        return self.relu2(y + (x if self.downsample is None else self.downsample(x)))


class ResNetEncoder(nn.Module):
    """ResNet18 trunk; blocks=(2, 2, 2, 1) drops the last block of layer4 to save compute."""

    def __init__(self, blocks=(2, 2, 2, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        c_in = 64
        for k, (c, n) in enumerate(zip((64, 128, 256, 512), blocks)):
            layer = [BasicBlock(c_in, c, 1 if k == 0 else 2)] + [BasicBlock(c, c) for _ in range(n - 1)]
            setattr(self, f"layer{k + 1}", nn.Sequential(*layer))
            c_in = c

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x4 = self.layer1(x)
        x8 = self.layer2(x4)
        x16 = self.layer3(x8)
        return x4, x8, x16, self.layer4(x16)

    def load_imagenet(self):
        """Load torchvision's ResNet18 ImageNet weights (45 MB, downloaded once)."""
        sd = torch.hub.load_state_dict_from_url(RESNET18_URL, map_location="cpu", weights_only=True)
        self.load_matching(sd)

    def load_matching(self, sd):
        own = self.state_dict()
        missing = [k for k in own if k not in sd and not k.endswith("num_batches_tracked")]
        if missing:
            raise RuntimeError(f"pretrained weights lack {missing[:5]}")
        self.load_state_dict({k: sd.get(k, v) for k, v in own.items()})


class ResNetSegNet(nn.Module):
    """v3 camera net: ResNet18 encoder + small U-Net decoder. Same input (400x224) and
    output (11 x 56 x 100) as CameraSegNet, so painting and the board code do not change.
    Sees the whole of a near truck/bus; CameraSegNet's view is only ~135 px wide."""

    def __init__(self, num_classes=11, dec=(96, 64, 48), blocks=(2, 2, 2, 1)):
        super().__init__()
        d0, d1, d2 = dec
        self.cfg = {"arch": "resnet18", "num_classes": num_classes, "dec": list(dec), "blocks": list(blocks)}
        self.encoder = ResNetEncoder(blocks)
        # /32 map is 7x13 and /16 is 14x25: kernel 3 / pad 1 in x gives exactly 25 columns, no cropping
        self.up4 = nn.Sequential(nn.ConvTranspose2d(512, d0, (2, 3), 2, (0, 1), bias=False),
                                 nn.BatchNorm2d(d0), nn.ReLU(inplace=True))
        self.l3 = cbr(256, d0, 1)
        self.f3 = cbr(2 * d0, d0)
        self.up3 = up(d0, d1)
        self.l2 = cbr(128, d1, 1)
        self.f2 = cbr(2 * d1, d1)
        self.up2 = up(d1, d2)
        self.l1 = cbr(64, d2, 1)
        self.f1 = cbr(2 * d2, d2)
        self.cls = nn.Conv2d(d2, num_classes, 1)

    def forward(self, x):
        x4, x8, x16, x32 = self.encoder(x)
        y = self.f3(torch.cat([self.up4(x32), self.l3(x16)], 1))
        y = self.f2(torch.cat([self.up3(y), self.l2(x8)], 1))
        y = self.f1(torch.cat([self.up2(y), self.l1(x4)], 1))
        return self.cls(y)


def build_seg(cfg):
    """Model from a checkpoint's cfg. Checkpoints before v3 have no "arch" key."""
    if cfg.get("arch", "small") == "resnet18":
        return ResNetSegNet(cfg["num_classes"], cfg["dec"], cfg["blocks"])
    return CameraSegNet(cfg["num_classes"], cfg["widths"], cfg["dec"])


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
