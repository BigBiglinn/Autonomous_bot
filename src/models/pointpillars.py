"""PointPillars with an anchor-free CenterPoint-style head.

Why a centre head instead of stock PointPillars anchors:
  - no anchors, no rotated-IoU matching, no CUDA NMS op -> pure PyTorch,
    trains on Windows today with no OpenPCDet build
  - decoding is a 3x3 max-pool + top-k, which is cheap on the FPGA's ARM side
  - every layer is conv/BN/ReLU/deconv -> DPU-friendly
"""
import torch
from torch import nn

from src.models.lidar_encoder import PillarFeatureNet, PointPillarsScatter
from src.preprocessing.lidar import grid_size

REG_CHANNELS = 8   # dx_off, dy_off, z, log l, log w, log h, sin yaw, cos yaw (+ vx, vy with velocity)


def conv_bn_relu(c_in, c_out, k=3, stride=1):
    return [nn.Conv2d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
            nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.1), nn.ReLU(inplace=True)]


class Backbone2D(nn.Module):
    """SECOND-style RPN: 3 downsampling stages, each upsampled back to the
    first stage's resolution and concatenated."""

    def __init__(self, in_channels, layer_nums, layer_strides, num_filters,
                 upsample_strides, num_upsample_filters):
        super().__init__()
        self.blocks, self.deblocks = nn.ModuleList(), nn.ModuleList()
        c_in = in_channels
        for n, s, f, u, uf in zip(layer_nums, layer_strides, num_filters,
                                  upsample_strides, num_upsample_filters):
            layers = conv_bn_relu(c_in, f, 3, s)
            for _ in range(n):
                layers += conv_bn_relu(f, f, 3)
            self.blocks.append(nn.Sequential(*layers))
            if u == 1:
                up = conv_bn_relu(f, uf, 1)
            else:
                up = [nn.ConvTranspose2d(f, uf, u, stride=u, bias=False),
                      nn.BatchNorm2d(uf, eps=1e-3, momentum=0.1), nn.ReLU(inplace=True)]
            self.deblocks.append(nn.Sequential(*up))
            c_in = f
        self.out_channels = sum(num_upsample_filters)

    def forward(self, x):
        outs = []
        for block, deblock in zip(self.blocks, self.deblocks):
            x = block(x)
            outs.append(deblock(x))
        return torch.cat(outs, dim=1)


def _branch(c_in, c_mid, c_out, final_bias=0.0):
    seq = nn.Sequential(*conv_bn_relu(c_in, c_mid, 3), nn.Conv2d(c_mid, c_out, 1))
    nn.init.constant_(seq[-1].bias, final_bias)
    return seq


class CenterHead(nn.Module):
    def __init__(self, in_channels, num_classes, shared_channels=64, reg_channels=REG_CHANNELS):
        super().__init__()
        self.shared = nn.Sequential(*conv_bn_relu(in_channels, shared_channels, 3))
        # bias -2.19 -> initial sigmoid ~0.1, standard CenterNet trick for a stable start
        self.heatmap = _branch(shared_channels, shared_channels, num_classes, -2.19)
        self.reg = _branch(shared_channels, shared_channels, reg_channels)

    def forward(self, x):
        x = self.shared(x)
        return {"heatmap": self.heatmap(x), "reg": self.reg(x)}


class PointPillars(nn.Module):
    def __init__(self, model_cfg, pc_range, pillar_size):
        super().__init__()
        self.pc_range = list(pc_range)
        self.pillar_size = list(pillar_size)
        self.out_stride = model_cfg["head"]["out_stride"]
        self.classes = list(model_cfg["head"]["classes"])
        nx, ny = grid_size(pc_range, pillar_size)
        p, b = model_cfg["pfn"], model_cfg["backbone"]
        self.pfn = PillarFeatureNet(p["in_channels"], p["out_channels"])
        self.scatter = PointPillarsScatter(nx, ny)
        self.backbone = Backbone2D(p["out_channels"], b["layer_nums"], b["layer_strides"],
                                   b["num_filters"], b["upsample_strides"],
                                   b["num_upsample_filters"])
        self.velocity = bool(model_cfg["head"].get("velocity", False))
        self.head = CenterHead(self.backbone.out_channels, len(self.classes),
                               model_cfg["head"]["shared_channels"],
                               REG_CHANNELS + 2 * self.velocity)

    def forward(self, batch):
        """batch: pillars (P,N,F), num_points (P,), coords (P,3) long, batch_size int."""
        feats = self.pfn(batch["pillars"], batch["num_points"])
        bev = self.scatter(feats, batch["coords"], batch["batch_size"])
        return self.head(self.backbone(bev))


def count_params_and_macs(model, batch):
    """Params and multiply-accumulates of the conv layers for one forward pass.
    MACs depend on the number of pillars only in the PFN; the 2D part is fixed."""
    macs = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            k = mod.kernel_size[0] * mod.kernel_size[1] * (mod.in_channels // mod.groups)
            macs[0] += out.numel() * k
        elif isinstance(mod, nn.ConvTranspose2d):
            macs[0] += inp[0].numel() * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1]

    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    with torch.no_grad():
        model(batch)
    for h in hs:
        h.remove()
    params = sum(p.numel() for p in model.parameters())
    return params, macs[0] / max(batch["batch_size"], 1)
