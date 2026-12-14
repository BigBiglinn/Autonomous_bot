"""Visual check of the camera seg net: for a few val frames, all 6 cameras with
labels (top) and predictions (bottom). Without --ckpt it shows labels only.

    python -m src.fusion.check_seg --ckpt outputs/checkpoints/seg_<run>/best.pt --frames 3
Writes outputs/visualizations/seg_check_<frame>.jpg
"""
import argparse

import numpy as np
import torch
from PIL import Image

from src.config import project_path
from src.fusion.projection import IGNORE
from src.fusion.seg_data import CameraSegDataset, load_seg_image, to_tensor

PALETTE = np.array([[0, 0, 0], [255, 0, 0], [255, 128, 0], [200, 200, 0], [0, 200, 255],
                    [160, 0, 255], [128, 128, 128], [255, 0, 200], [0, 255, 0], [0, 128, 255],
                    [255, 255, 255]], np.float32)


def overlay(img, lab):
    big = np.kron(lab, np.ones((4, 4), dtype=lab.dtype))[:img.shape[0], :img.shape[1]]
    col = PALETTE[np.where(big == IGNORE, 6, np.minimum(big, 10))]
    m = ((big > 0) & (big != IGNORE))[..., None] | (big == IGNORE)[..., None]
    return np.where(m, 0.5 * img + 0.5 * col, img).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    ds = CameraSegDataset("val")
    model = None
    if args.ckpt:
        from src.fusion.paint_cache import load_seg
        model, _ = load_seg(args.ckpt, torch.device(args.device))
    out = project_path("outputs/visualizations")
    out.mkdir(parents=True, exist_ok=True)
    for i in np.linspace(0, len(ds.cache) - 1, args.frames).astype(int):
        tok = ds.cache.tokens[i]
        top, bot = [], []
        for c, cam in enumerate(ds.cameras):
            img = load_seg_image(ds.dir, cam, tok)
            top.append(overlay(img, ds.label(i, c)))
            if model is not None:
                with torch.no_grad():
                    p = model(to_tensor(img)[None].to(args.device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
                bot.append(overlay(img, p))
        rows = [np.concatenate(top[:3], 1), np.concatenate(top[3:], 1)]
        if bot:
            rows += [np.concatenate(bot[:3], 1), np.concatenate(bot[3:], 1)]
        path = out / f"seg_check_{tok[:8]}.jpg"
        Image.fromarray(np.concatenate(rows, 0)).save(path, quality=85)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
