"""Official nuScenes evaluation (mAP + NDS) for a trained checkpoint.

    python -m src.inference.nuscenes_eval --ckpt outputs/checkpoints/<run>/best.pt
    python -m src.inference.nuscenes_eval --ckpt ... --version v1.0-mini --max-frames 50

1. Runs the model on the cached val split.
2. Converts boxes to the global frame and writes a standard nuScenes results JSON
   (same format as a leaderboard submission).
3. Runs nuscenes-devkit's DetectionEval on it. Needs `pip install nuscenes-devkit`
   and the version's metadata (v1.0-*/ JSONs); no sensor blobs needed.

If only part of val is cached (blobs still downloading), the GT is restricted to
the frames that were predicted, and the result is marked "partial val".
"""
import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from src.config import load_config, project_path, set_overrides
from src.data.nuscenes_db import rot_to_quat
from src.inference.predict import load_model
from src.training.nuscenes_torch import NuScenesDetection
from src.training.targets import decode
from src.training.torch_dataset import collate, to_device
from src.training.validate import filter_by_range

VEHICLES = {"car", "truck", "bus", "trailer", "construction_vehicle"}


def default_attribute(name, speed):
    """Attribute guess from speed (same rule commonly used for LiDAR detectors)."""
    moving = speed > 0.2
    if name in VEHICLES:
        return "vehicle.moving" if moving else "vehicle.parked"
    if name in ("bicycle", "motorcycle"):
        return "cycle.with_rider" if moving else "cycle.without_rider"
    if name == "pedestrian":
        return "pedestrian.moving" if moving else "pedestrian.standing"
    return ""


def to_nuscenes_boxes(det, token, classes, T_global_from_lidar):
    """One frame's detections (lidar frame) -> list of nuScenes result dicts (global frame)."""
    R, t = T_global_from_lidar[:3, :3], T_global_from_lidar[:3, 3]
    vel = det.get("velocity", np.zeros((len(det["boxes"]), 2)))
    out = []
    for b, sc, lab, v in zip(det["boxes"], det["scores"], det["labels"], vel):
        x, y, z, l, w, h, yaw = (float(a) for a in b)
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        vg = R @ np.array([float(v[0]), float(v[1]), 0.0])
        name = classes[int(lab)]
        out.append({"sample_token": token,
                    "translation": (R @ [x, y, z] + t).tolist(),
                    "size": [w, l, h],
                    "rotation": rot_to_quat(R @ Rz).tolist(),
                    "velocity": vg[:2].tolist(),
                    "detection_name": name,
                    "detection_score": float(sc),
                    "attribute_name": default_attribute(name, float(np.hypot(*vg[:2])))})
    return out


@torch.no_grad()
def predict_split(model, ds, device, decode_cfg, class_range, batch_size=4, workers=2):
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                                     collate_fn=collate)
    results = {}
    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    for k, batch in enumerate(dl):
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            out = model(batch)
        dets = filter_by_range(decode(out, model.pc_range, model.pillar_size, model.out_stride,
                                      decode_cfg["score_threshold"], decode_cfg["max_detections"]),
                               class_range)
        for det, tok, T in zip(dets, batch["frame_id"], batch["lidar_to_global"]):
            results[tok] = to_nuscenes_boxes(det, tok, model.classes, T)
        if k % 50 == 0:
            print(f"  {min((k + 1) * batch_size, len(ds))}/{len(ds)} frames")
    return results


def run_devkit(results_path, version, dataroot, out_dir, tokens):
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.common.data_classes import EvalBoxes
    import nuscenes.eval.detection.evaluate as ev

    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=False)
    eval_set = "mini_val" if version == "v1.0-mini" else "val"
    keep = set(tokens)
    orig_load_gt = ev.load_gt
    partial = [False]

    def load_gt_subset(nusc_, eval_set_, box_cls, verbose=False):
        gt = orig_load_gt(nusc_, eval_set_, box_cls, verbose=verbose)
        partial[0] = len(keep) < len(gt.sample_tokens)
        sub = EvalBoxes()
        for tok in gt.sample_tokens:
            if tok in keep:
                sub.add_boxes(tok, gt[tok])
        return sub

    ev.load_gt = load_gt_subset
    try:
        de = ev.DetectionEval(nusc, config_factory("detection_cvpr_2019"), str(results_path),
                              eval_set, output_dir=str(out_dir), verbose=False)
        metrics, _ = de.evaluate()
    finally:
        ev.load_gt = orig_load_gt
    m = metrics.serialize()
    m["partial_val"] = partial[0]
    m["num_frames"] = len(keep)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--version", help="default: dataset.yaml nuscenes.version")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-devkit", action="store_true", help="only write the results JSON")
    ap.add_argument("--results", help="score an existing results_nusc.json (skips prediction); --ckpt still needed for metadata")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.results:
        res_path = Path(args.results)
        out_dir = res_path.parent
        with open(res_path) as f:
            results = json.load(f)["results"]
        ds_cfg = load_config("dataset")
        ncfg = ds_cfg["nuscenes"]
        version = args.version or ncfg["version"]
        print(f"scoring {res_path} ({len(results)} frames)")
    else:
        res_path = None
    if res_path is None:
        device = torch.device(args.device)
        model, ck = load_model(args.ckpt, device)
        set_overrides(ck.get("overrides", []))      # same pillar size / sweeps as the run was trained with
        if ck.get("overrides"):
            print("run overrides: " + "  ".join(ck["overrides"]))
        ds_cfg = load_config("dataset")
        ncfg = ds_cfg["nuscenes"]
        version = args.version or ncfg["version"]
        ds = NuScenesDetection("val", augment=False, version=version, max_frames=args.max_frames,
                               ds_cfg=ds_cfg)
        class_range = [ncfg["class_range"][c] for c in model.classes]
        print(f"predicting {len(ds)} {version} val frames with {args.ckpt}")
        dec = dict(ck["model_cfg"]["decode"]); dec["score_threshold"] = min(dec["score_threshold"], 0.05)
        results = predict_split(model, ds, device, dec, class_range, args.batch_size, args.workers)

        out_dir = project_path(f"outputs/nuscenes_eval/{ck.get('run', 'run')}_{datetime.now():%m%d_%H%M}")
        out_dir.mkdir(parents=True, exist_ok=True)
        res_path = out_dir / "results_nusc.json"
        with open(res_path, "w") as f:
            json.dump({"meta": {"use_camera": False, "use_lidar": True, "use_radar": False,
                                "use_map": False, "use_external": False}, "results": results}, f)
        print(f"wrote {res_path}")
    if args.no_devkit:
        return

    dataroot = project_path(ncfg.get("raw_roots", {}).get(version, ds_cfg["paths"]["nuscenes_root"]))
    m = run_devkit(res_path, version, dataroot, out_dir, results.keys())
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=1))
    tag = " (PARTIAL val: only cached frames)" if m["partial_val"] else ""
    print(f"\nnuScenes {version} val{tag}, {m['num_frames']} frames")
    print(f"  mAP {m['mean_ap']:.4f}   NDS {m['nd_score']:.4f}")
    errs = m["tp_errors"]
    print("  mATE {:.3f}  mASE {:.3f}  mAOE {:.3f}  mAVE {:.3f}  mAAE {:.3f}".format(
        errs["trans_err"], errs["scale_err"], errs["orient_err"], errs["vel_err"], errs["attr_err"]))
    for c, ap_ in m["mean_dist_aps"].items():
        print(f"  {c:<22}AP {ap_:.3f}")
    print(f"saved {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
