"""PointPillars encoder: pillar feature net (PFN) + scatter to a BEV pseudo-image.

The PFN is a 1x1 Conv2d + BatchNorm2d on a (1, C, P, N) tensor rather than
Linear + BatchNorm1d. Same maths, but it's the form the Vitis AI PointPillars
example uses, so the weights quantize for the DPU without rewriting.
"""
import torch
from torch import nn


class PillarFeatureNet(nn.Module):
    def __init__(self, in_channels=9, out_channels=64):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.1)
        self.out_channels = out_channels

    def forward(self, pillars, num_points):
        """pillars (P, N, C_in), num_points (P,) -> features (P, C_out)."""
        n = pillars.shape[1]
        x = pillars.permute(2, 0, 1).unsqueeze(0)              # (1, C_in, P, N)
        x = torch.relu(self.bn(self.conv(x)))                  # (1, C_out, P, N)
        # zero the padded slots; ReLU output is >= 0 so they can't win the max
        real = torch.arange(n, device=pillars.device)[None, :] < num_points[:, None]
        x = x * real[None, None].to(x.dtype)
        return x.max(dim=3).values[0].t().contiguous()        # (P, C_out)


class PointPillarsScatter(nn.Module):
    """Put each pillar's feature vector back at its (ix, iy) grid cell."""

    def __init__(self, nx, ny):
        super().__init__()
        self.nx, self.ny = nx, ny

    def forward(self, features, coords, batch_size):
        """features (P, C); coords (P, 3) long = (batch, ix, iy) -> (B, C, ny, nx).
        Row = iy (y), column = ix (x)."""
        c = features.shape[1]
        canvas = features.new_zeros(batch_size, c, self.ny * self.nx)
        flat = coords[:, 2] * self.nx + coords[:, 1]
        canvas[coords[:, 0], :, flat] = features
        return canvas.view(batch_size, c, self.ny, self.nx)
