"""Phase 4a: does the model map onto the ZCU102 DPU (DPUCZDX8G, B4096)?

Run INSIDE the Vitis AI PyTorch docker (Linux), from the repo root:
    python tools/vai_inspect.py                     # inspect both DPU parts (random weights)
    python tools/vai_inspect.py --set "model.backbone.layer_nums=[3,3,3]" ...   # same overrides as training
    python tools/vai_inspect.py --ckpt outputs/checkpoints/<run>/best.pt        # use a trained run's config + weights
    python tools/vai_inspect.py --ckpt <fused best.pt> --seg-ckpt <seg best.pt>  # full fused system (+ camera net)
    python tools/vai_inspect.py --compile           # + quick random-calib PTQ and vai_c_xir compile test

With --seg-ckpt there is a third DPU part:
  DPU : CameraSegNet (1, 3, 224, 400) -> class scores (1, 11, 56, 100), run once per camera view

The network is split the way it will run on the board:
  ARM : points -> pillars (pad each pillar by REPEATING one of its real points, not zeros)
  DPU : PFNDeploy   (1, C_in, P, N) -> conv1x1/BN/ReLU -> maxpool(1, N) -> (1, 64, P, 1)
  ARM : scatter pillar features onto the BEV grid
  DPU : BEVDeploy   (1, 64, ny, nx) -> backbone + centre head -> heatmap, reg
  ARM : sigmoid + 3x3 max-pool peak picking + top-k decode
Repeating a real point gives exactly the same max as the training-time zero mask
(ReLU >= 0), so no mask multiply is needed on the DPU.

Outputs go to outputs/vai/<tag>/: inspect_*.txt per part (look for ops assigned to CPU),
and with --compile the quantized + compiled .xmodel files.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, project_path, set_overrides   # noqa: E402
from src.models.camera_encoder import CameraSegNet                 # noqa: E402
from src.models.pointpillars import PointPillars                   # noqa: E402
from src.preprocessing.lidar import grid_size                      # noqa: E402

DEFAULT_ARCH = "/opt/vitis_ai/compiler/arch/DPUCZDX8G/ZCU102/arch.json"


def nuscenes_model_cfg(mcfg, dcfg):
    try:
        from src.training.nuscenes_torch import nuscenes_model_cfg as f
        return f(mcfg, dcfg)
    except Exception:                       # docker may lack the training deps; same logic inline
        n = dcfg["nuscenes"]
        mcfg["head"]["classes"] = list(n["classes"])
        mcfg["head"]["velocity"] = bool(n.get("use_velocity", True))
        mcfg["pfn"]["in_channels"] = 10
        return mcfg


class PFNDeploy(nn.Module):
    def __init__(self, pfn, n_points):
        super().__init__()
        self.conv, self.bn = pfn.conv, pfn.bn
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d((1, n_points))

    def forward(self, x):                   # (1, C_in, P, N)
        return self.pool(self.relu(self.bn(self.conv(x))))


class BEVDeploy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone, self.head = model.backbone, model.head

    def forward(self, x):                   # (1, 64, ny, nx)
        out = self.head(self.backbone(x))
        return out["heatmap"], out["reg"]


def build(args):
    ck = None
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu")
        set_overrides(args.set or ck.get("overrides", []))
    else:
        set_overrides(args.set)
    dcfg = load_config("dataset")
    n = dcfg["nuscenes"]
    if ck is not None:
        mcfg, pc_range, pillar = ck["model_cfg"], ck["pc_range"], ck["pillar_size"]
    else:
        mcfg = nuscenes_model_cfg(load_config("model"), dcfg)
        pc_range, pillar = n["point_cloud_range"], n["pillar"]["size"]
    model = PointPillars(mcfg, pc_range, pillar)
    if ck is not None:
        model.load_state_dict(ck["model"])
    model.eval()
    nx, ny = grid_size(pc_range, pillar)
    P, N = n["pillar"]["max_pillars"], n["pillar"]["max_points_per_pillar"]
    c_in, c_pfn = mcfg["pfn"]["in_channels"], mcfg["pfn"]["out_channels"]
    parts = {
        "pfn": (PFNDeploy(model.pfn, N).eval(), torch.rand(1, c_in, P, N)),
        "bev": (BEVDeploy(model).eval(), torch.rand(1, c_pfn, ny, nx)),
    }
    print(f"grid {nx}x{ny}, pillars {P}x{N}, pfn {c_in}->{c_pfn}")
    if args.seg_ckpt:
        sk = torch.load(args.seg_ckpt, map_location="cpu")
        cfg = sk["cfg"]
        seg = CameraSegNet(cfg["num_classes"], cfg["widths"], cfg["dec"])
        seg.load_state_dict(sk["model"])
        parts["seg"] = (seg.eval(), torch.rand(1, 3, 224, 400))
        print(f"seg net: {cfg}")
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--ckpt")
    ap.add_argument("--seg-ckpt", help="also check the camera seg net from this checkpoint")
    ap.add_argument("--target", default="DPUCZDX8G_ISA1_B4096")
    ap.add_argument("--arch", default=DEFAULT_ARCH)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--tag", default=None, help="output folder name (default: ckpt run name or 'default')")
    args = ap.parse_args()

    tag = args.tag or (Path(args.ckpt).parent.name if args.ckpt else "default")
    out = project_path(f"outputs/vai/{tag}"); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    parts = build(args)

    from pytorch_nndct.apis import Inspector
    for name, (mod, x) in parts.items():
        print(f"\n=== inspect {name}: input {tuple(x.shape)} ===")
        Inspector(args.target).inspect(mod, (x,), device=dev, output_dir=str(out / f"inspect_{name}"))

    if not args.compile:
        print(f"\ndone. read outputs/vai/{tag}/inspect_*/inspect_{args.target}.txt"
              " -> every op should be assigned to DPU")
        return

    from pytorch_nndct.apis import torch_quantizer
    for name, (mod, x) in parts.items():
        qdir = out / f"quant_{name}"
        print(f"\n=== random-calib PTQ + compile {name} (compile check only, not real accuracy) ===")
        q = torch_quantizer("calib", mod, (x,), output_dir=str(qdir), device=dev, target=args.target)
        for _ in range(4):
            q.quant_model(torch.rand_like(x))
        q.export_quant_config()
        q = torch_quantizer("test", mod, (x,), output_dir=str(qdir), device=dev, target=args.target)
        q.quant_model(x)
        q.export_xmodel(output_dir=str(qdir), deploy_check=False)
        xm = qdir / f"{mod.__class__.__name__}_int.xmodel"
        cdir = out / f"compiled_{name}"
        r = subprocess.run(["vai_c_xir", "-x", str(xm), "-a", args.arch, "-o", str(cdir), "-n", f"pp_{name}"])
        print(f"{name}: vai_c_xir exit code {r.returncode}"
              + ("" if r.returncode else f"  -> {cdir}/pp_{name}.xmodel"))


if __name__ == "__main__":
    main()
