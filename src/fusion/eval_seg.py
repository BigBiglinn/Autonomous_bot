"""Compare camera seg nets on val: IoU per class, and what each class gets mistaken for.

    python -m src.fusion.eval_seg --ckpt outputs/checkpoints/seg_v2/best.pt outputs/checkpoints/seg_v3/best.pt

Uses every val image (6,019 frames x 6 cameras) by default; --val-images 1500 gives the
subset train_seg uses to pick best.pt. Labels are projected 3D boxes, not pixel masks.
Writes outputs/metrics/seg_eval_<runs>.json
"""
import argparse
import json

import numpy as np
import torch

from src.config import project_path
from src.fusion.paint_cache import load_seg
from src.fusion.seg_data import CameraSegDataset
from src.fusion.train_seg import confusion, iou_from


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--val-images", type=int, help="evenly spaced subset; default = all")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    ds = CameraSegDataset("val")
    names = ["background"] + ds.classes
    n = min(args.val_images or len(ds), len(ds))
    sub = torch.utils.data.Subset(ds, np.linspace(0, len(ds) - 1, n).astype(int).tolist())
    dl = torch.utils.data.DataLoader(sub, args.batch_size, num_workers=args.workers)
    print(f"{n} val images")
    res = {}
    for path in args.ckpt:
        model, ck = load_seg(path, device)
        run = ck.get("run") or path
        cm = confusion(model, dl, device, amp)
        iou = iou_from(cm)
        res[run] = {"ckpt": path, "images": n, "miou_objects": float(np.nanmean(iou[1:])),
                    "iou": dict(zip(names, iou.tolist())), "confusion": cm.tolist()}
        print(f"\n{run}: mIoU objects {np.nanmean(iou[1:]):.3f}")
        for c in range(1, len(names)):
            row = cm[c] / max(cm[c].sum(), 1)
            wrong = [k for k in np.argsort(-row) if k != c][:2]
            prec = cm[c, c] / max(cm[:, c].sum(), 1)
            print(f"  {names[c]:<22}IoU {iou[c]:.3f}  recall {row[c]:.2f}  precision {prec:.2f}  "
                  + "mistaken for: " + ", ".join(f"{names[k]} {100 * row[k]:.0f}%" for k in wrong))
    if len(res) > 1:
        print("\n" + " " * 22 + "".join(f"{r:>12}" for r in res))
        for c in names[1:]:
            print(f"{c:<22}" + "".join(f"{v['iou'][c]:12.3f}" for v in res.values()))
        print(f"{'mIoU objects':<22}" + "".join(f"{v['miou_objects']:12.3f}" for v in res.values()))
    out = project_path("outputs/metrics") / ("seg_eval_" + "_".join(r.replace("seg_", "") for r in res) + ".json")
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
