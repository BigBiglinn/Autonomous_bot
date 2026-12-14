"""Fusion step 2: run the trained seg net on every cached frame (all 6 cameras)
and store its class scores, so painting during training is just a lookup.

    python -m src.fusion.paint_cache --ckpt outputs/checkpoints/seg_<run>/best.pt --tag <tag>

Writes <cache>/<version>/paint/<tag>/<sample_token>.npy  (6, 11, 56, 100) uint8 = softmax * 255
(~370 kB per frame, ~9 GB for all of trainval). Skips frames already done, so
run it again after caching new blobs.
"""
import argparse
import json
import time

import numpy as np
import torch

from src.config import load_config
from src.data.nuscenes_dataset import NuScenesCache
from src.fusion.seg_data import load_seg_image, to_tensor
from src.models.camera_encoder import CameraSegNet


class FrameImages(torch.utils.data.Dataset):
    def __init__(self, cache, tokens):
        self.dir, self.cams, self.tokens = cache.dir, list(cache.cameras), tokens

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, i):
        tok = self.tokens[i]
        return torch.stack([to_tensor(load_seg_image(self.dir, c, tok)) for c in self.cams]), i


def load_seg(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = CameraSegNet(cfg["num_classes"], cfg["widths"], cfg["dec"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True, help="name of this painting (used by train_painted --paint)")
    ap.add_argument("--batch-frames", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, ck = load_seg(args.ckpt, device)
    cache = NuScenesCache("all", cfg=load_config("dataset"))
    out = cache.dir / "paint" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    meta = {"ckpt": str(args.ckpt), "seg_run": ck.get("run"), "classes": ck["classes"],
            "cameras": list(cache.cameras), "shape": [len(cache.cameras), ck["cfg"]["num_classes"], 56, 100],
            "dtype": "uint8 softmax*255"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    todo = [t for t in cache.tokens if not (out / f"{t}.npy").is_file()]
    print(f"{len(cache.tokens)} cached frames, {len(todo)} to paint -> {out}")
    if not todo:
        return
    dl = torch.utils.data.DataLoader(FrameImages(cache, todo), args.batch_frames,
                                     num_workers=args.workers, pin_memory=device.type == "cuda")
    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    t0, done = time.time(), 0
    with torch.no_grad():
        for imgs, idx in dl:
            b, ncam = imgs.shape[:2]
            x = imgs.flatten(0, 1).to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                logits = model(x)
            prob = torch.softmax(logits.float(), 1)
            q = (prob * 255).round().clamp_(0, 255).to(torch.uint8).view(b, ncam, *prob.shape[1:]).cpu().numpy()
            for k, i in enumerate(idx.tolist()):
                tmp = out / f"{todo[i]}.tmp.npy"
                np.save(tmp, q[k])
                tmp.replace(out / f"{todo[i]}.npy")
            done += b
            if done % 1000 < b:
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(todo)}  {rate:.1f} frames/s, ~{(len(todo) - done) / rate / 60:.0f} min left")
    print(f"painted {done} frames in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
