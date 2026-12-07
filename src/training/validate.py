"""Evaluation: BEV centre-distance AP (the nuScenes-style detection metric).

A prediction is a true positive if its (x, y) centre lies within `threshold`
metres of a not-yet-matched GT box of the same class. AP is the 40-point
interpolated area under the precision-recall curve (KITTI's R40 sampling).

This is NOT KITTI's official 3D-IoU AP, so numbers aren't directly comparable
to published PointPillars tables. Phase 2's OpenPCDet run gives those.
"""
import numpy as np
import torch

from src.training.targets import decode
from src.training.torch_dataset import to_device


def average_precision(tp, scores, num_gt, recall_points=40):
    if num_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = np.asarray(tp, dtype=np.float64)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / num_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    ap = 0.0
    for r in np.linspace(1 / recall_points, 1, recall_points):
        p = precision[recall >= r - 1e-9]
        ap += p.max() if len(p) else 0.0
    return ap / recall_points


def match_by_distance(preds, gts, cls, threshold):
    """Greedy, highest score first. Returns (tp flags, scores, num_gt)."""
    entries = []   # (score, frame, xy)
    for f, p in enumerate(preds):
        sel = p["labels"] == cls
        for s, b in zip(p["scores"][sel], p["boxes"][sel]):
            entries.append((float(s), f, b[:2]))
    entries.sort(key=lambda e: -e[0])
    gt_xy = [g["boxes"][g["labels"] == cls][:, :2] for g in gts]
    used = [np.zeros(len(g), dtype=bool) for g in gt_xy]
    tp, scores = [], []
    for s, f, xy in entries:
        g = gt_xy[f]
        hit = 0
        if len(g):
            d = np.hypot(*(g - xy).T)
            d[used[f]] = np.inf
            j = int(np.argmin(d))
            if d[j] <= threshold:
                used[f][j] = True
                hit = 1
        tp.append(hit)
        scores.append(s)
    return tp, np.array(scores), sum(len(g) for g in gt_xy)


def evaluate_detections(preds, gts, classes, thresholds=(0.5, 1.0, 2.0, 4.0)):
    """preds/gts: per-frame dicts with numpy boxes (n,7) and labels (n,) (+ scores for preds)."""
    res = {}
    for c, name in enumerate(classes):
        per_t = {}
        for t in thresholds:
            tp, sc, n_gt = match_by_distance(preds, gts, c, t)
            per_t[f"{t:g}m"] = average_precision(tp, sc, n_gt)
        vals = [v for v in per_t.values() if not np.isnan(v)]
        per_t["mean"] = float(np.mean(vals)) if vals else float("nan")
        per_t["num_gt"] = int(sum((g["labels"] == c).sum() for g in gts))
        res[name] = per_t
    means = [v["mean"] for v in res.values() if not np.isnan(v["mean"])]
    res["mAP"] = float(np.mean(means)) if means else float("nan")
    return res


def filter_by_range(dets, class_range):
    """Drop detections farther than class_range[label] metres (nuScenes eval rule)."""
    if class_range is None:
        return dets
    lim = np.asarray(class_range, dtype=np.float64)
    out = []
    for d in dets:
        keep = np.hypot(d["boxes"][:, 0], d["boxes"][:, 1]) <= lim[d["labels"]]
        out.append({k: v[keep] for k, v in d.items()})
    return out


@torch.no_grad()
def run_eval(model, loader, device, decode_cfg, thresholds, amp_dtype=None, class_range=None):
    """class_range: optional per-class max distance list (index = label)."""
    model.eval()
    preds, gts = [], []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(batch)
        preds += filter_by_range(decode(out, model.pc_range, model.pillar_size, model.out_stride,
                                        decode_cfg["score_threshold"], decode_cfg["max_detections"]),
                                 class_range)
        gts += [{"boxes": b, "labels": l} for b, l in zip(batch["gt_boxes"], batch["gt_labels"])]
    model.train()
    return evaluate_detections(preds, gts, model.classes, thresholds), preds


def format_metrics(res):
    lines = []
    for name, v in res.items():
        if name == "mAP":
            continue
        ths = "  ".join(f"{k}:{v[k]:.3f}" for k in v if k.endswith("m"))
        lines.append(f"  {name:<11} AP {v['mean']:.3f}   ({ths})   n_gt={v['num_gt']}")
    lines.append(f"  mAP {res['mAP']:.3f}")
    return "\n".join(lines)
