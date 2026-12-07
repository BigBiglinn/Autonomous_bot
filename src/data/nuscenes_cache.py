"""Build the compact nuScenes cache: raw dataset -> one small file per keyframe.

This is what makes chunked downloading work: download a chunk of blobs, run
this, check it, delete the raw chunk, repeat. Training only reads the cache.

    python -m src.data.nuscenes_cache                          # version from configs/dataset.yaml
    python -m src.data.nuscenes_cache --version v1.0-trainval --workers 8
    python -m src.data.nuscenes_cache --limit 20               # quick try
    python -m src.data.nuscenes_cache --status                 # what's cached vs what's in the metadata

It only builds samples whose raw files are on disk and skips samples already
cached, so run it again after every chunk download.

Per keyframe sample it writes
    <cache>/<version>/samples/<sample_token>.npz
        xyz_cm        (N, 3) int16   points in the keyframe LIDAR_TOP frame, centimetres
        intensity     (N,)   uint8
        sweep_counts  (S,)   int32   points per sweep; sweep 0 = keyframe, points stored in sweep order
        sweep_dt      (S,)   float32 seconds before the keyframe (0 for the keyframe)
        gt_boxes      (M, 7) float32 x, y, z, dx(length), dy(width), dz(height), yaw  (lidar frame, z = centre)
        gt_velocity   (M, 2) float32 vx, vy in the lidar frame, m/s (NaN if unknown)
        gt_names      (M,)   str     detection class (devkit mapping); other categories are dropped
        gt_num_lidar_pts, gt_num_radar_pts (M,) int32
        gt_attr, gt_token (M,) str
        lidar_to_ego, ego_to_global (4, 4)  to convert predictions back for the devkit eval
        cam_intrinsic (6, 3, 3) for the resized images; lidar_to_cam (6, 4, 4); cam_size (2,) w, h
    <cache>/<version>/images/<CAM>/<sample_token>.jpg     6 cameras, resized
    <cache>/<version>/index.json                           meta + one entry per cached sample

Storage: xyz as int16 cm (0.5 cm max error) + uint8 intensity = 7 bytes/point
instead of 20 in the raw .pcd.bin, and no camera sweeps / radar at all.
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import PROJECT_ROOT, load_config, project_path
from src.data.nuscenes_db import (CAMERAS, DETECTION_MAP, NuScenesDB, invert, quat_to_rot,
                                  transform_points, yaw_of)

BUILDER_VERSION = 1
SPLIT_KEYS = {"v1.0-mini": ("mini_train", "mini_val"), "v1.0-trainval": ("train", "val"),
              "v1.0-test": ("test",)}


# ---------------------------------------------------------------- splits
def load_split_map(version):
    """scene name -> 'train' / 'val' / 'test' for this version."""
    with open(PROJECT_ROOT / "configs" / "nuscenes_splits.json", encoding="utf-8") as f:
        splits = json.load(f)
    out = {}
    for key in SPLIT_KEYS[version]:
        name = key.replace("mini_", "")
        for scene in splits[key]:
            out[scene] = name
    return out


# ---------------------------------------------------------------- points
def load_pcd_bin(path):
    """(N, 4) float32 x, y, z, intensity (drops the ring index)."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :4]


def gather_sweeps(db, key_sd, nsweeps):
    """Keyframe + up to nsweeps-1 previous lidar sweeps (newest first).
    Returns list of (sample_data, dt_seconds)."""
    out = [(key_sd, 0.0)]
    sd = key_sd
    while len(out) < nsweeps and sd["prev"]:
        sd = db.get("sample_data", sd["prev"])
        out.append((sd, 1e-6 * (key_sd["timestamp"] - sd["timestamp"])))
    return out


def merged_points(db, key_sd, nsweeps, crop_range, min_range):
    """Points of all sweeps in the keyframe lidar frame, cropped.
    Returns (xyz float32 (N,3), intensity float32 (N,), counts, dts, n_missing)."""
    T_key_from_global = invert(db.sensor_to_global(key_sd))
    x0, y0, z0, x1, y1, z1 = crop_range
    xyz_all, int_all, counts, dts, missing = [], [], [], [], 0
    for sd, dt in gather_sweeps(db, key_sd, nsweeps):
        path = db.root / sd["filename"]
        if not path.is_file():
            missing += 1
            continue
        pts = load_pcd_bin(path)
        # drop returns from our own car roof, in the sweep's own sensor frame
        pts = pts[np.hypot(pts[:, 0], pts[:, 1]) >= min_range]
        T = T_key_from_global @ db.sensor_to_global(sd)
        xyz = transform_points(T, pts[:, :3].astype(np.float64))
        keep = ((xyz[:, 0] >= x0) & (xyz[:, 0] < x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y1) &
                (xyz[:, 2] >= z0) & (xyz[:, 2] < z1))
        xyz_all.append(xyz[keep].astype(np.float32))
        int_all.append(pts[keep, 3])
        counts.append(int(keep.sum()))
        dts.append(dt)
    return (np.concatenate(xyz_all), np.concatenate(int_all),
            np.array(counts, np.int32), np.array(dts, np.float32), missing)


def encode_points(xyz, intensity):
    xyz_cm = np.round(xyz * 100.0)
    if np.abs(xyz_cm).max(initial=0) > 32767:
        raise ValueError("point outside int16 cm range - crop range too large")
    return xyz_cm.astype(np.int16), np.clip(np.round(intensity), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- boxes
def annotations_in_lidar(db, sample, key_sd):
    T = invert(db.sensor_to_global(key_sd))          # lidar <- global
    R = T[:3, :3]
    boxes, vels, names, nl, nr, attrs, toks = [], [], [], [], [], [], []
    for ann in db.anns_by_sample.get(sample["token"], []):
        name = DETECTION_MAP.get(db.category_name(ann))
        if name is None:
            continue
        centre = transform_points(T, np.array([ann["translation"]], dtype=np.float64))[0]
        yaw = yaw_of(R @ quat_to_rot(ann["rotation"]))
        w, l, h = ann["size"]
        boxes.append([*centre, l, w, h, yaw])
        vels.append((R @ db.box_velocity(ann))[:2])
        names.append(name)
        nl.append(ann["num_lidar_pts"])
        nr.append(ann["num_radar_pts"])
        attrs.append(db.attribute_name(ann))
        toks.append(ann["token"])
    return {
        "gt_boxes": np.array(boxes, np.float32).reshape(-1, 7),
        "gt_velocity": np.array(vels, np.float32).reshape(-1, 2),
        "gt_names": np.array(names, dtype="<U20"),
        "gt_num_lidar_pts": np.array(nl, np.int32),
        "gt_num_radar_pts": np.array(nr, np.int32),
        "gt_attr": np.array(attrs, dtype="<U40"),
        "gt_token": np.array(toks, dtype="<U32"),
    }


# ---------------------------------------------------------------- cameras
def scaled_intrinsic(K, s):
    """Intrinsics after resizing the image by s (pixel-centre convention)."""
    S = np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1.0]])
    return S @ K


def write_image(src, dst, scale, quality):
    with Image.open(src) as im:
        im = im.convert("RGB")
        if scale == 0.5:
            im = im.reduce(2)                          # exact 2x2 box average
        elif scale != 1.0:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BILINEAR)
        tmp = dst.with_suffix(".tmp")
        im.save(tmp, format="JPEG", quality=quality)
        os.replace(tmp, dst)
        return im.width, im.height


# ---------------------------------------------------------------- one sample
def raw_files_present(db, sample):
    lidar = db.sample_data_by_channel.get((sample["token"], "LIDAR_TOP"))
    if lidar is None or not (db.root / lidar["filename"]).is_file():
        return False
    for cam in CAMERAS:
        sd = db.sample_data_by_channel.get((sample["token"], cam))
        if sd is None or not (db.root / sd["filename"]).is_file():
            return False
    return True


def build_sample(db, sample, out_dir, cc, with_images=True):
    tok = sample["token"]
    key_sd = db.sample_data_by_channel[(tok, "LIDAR_TOP")]
    xyz, inten, counts, dts, missing = merged_points(db, key_sd, cc["nsweeps"], cc["range"],
                                                     cc["min_range"])
    xyz_cm, inten_u8 = encode_points(xyz, inten)
    data = {"xyz_cm": xyz_cm, "intensity": inten_u8, "sweep_counts": counts, "sweep_dt": dts,
            "lidar_to_ego": db.sensor_to_ego(key_sd), "ego_to_global": db.ego_to_global(key_sd),
            **annotations_in_lidar(db, sample, key_sd)}

    s = cc["image_scale"]
    Ks, Ts, size = [], [], (0, 0)
    lidar_to_global = db.sensor_to_global(key_sd)
    for cam in CAMERAS:
        sd = db.sample_data_by_channel[(tok, cam)]
        Ks.append(scaled_intrinsic(db.intrinsic(sd), s))
        Ts.append(invert(db.sensor_to_global(sd)) @ lidar_to_global)
        if with_images:
            dst = out_dir / "images" / cam / f"{tok}.jpg"
            size = write_image(db.root / sd["filename"], dst, s, cc["jpeg_quality"])
        else:
            size = (round(sd["width"] * s), round(sd["height"] * s))
    data.update(cam_intrinsic=np.array(Ks, np.float32), lidar_to_cam=np.array(Ts, np.float32),
                cam_size=np.array(size, np.int32))

    dst = out_dir / "samples" / f"{tok}.npz"
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        (np.savez_compressed if cc["compress"] else np.savez)(f, **data)
    os.replace(tmp, dst)

    names, n = np.unique(data["gt_names"], return_counts=True)
    return {"file": f"samples/{tok}.npz", "num_points": int(len(xyz_cm)),
            "num_sweeps": int(len(counts)), "missing_sweeps": int(missing),
            "boxes": {str(k): int(v) for k, v in zip(names, n)}}


# ---------------------------------------------------------------- index
def index_path(out_dir):
    return out_dir / "index.json"


def load_index(out_dir):
    p = index_path(out_dir)
    if p.is_file():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def save_index(out_dir, index):
    tmp = index_path(out_dir).with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    os.replace(tmp, index_path(out_dir))


def sample_meta(db, sample, split_map):
    scene = db.scene_of(sample)
    desc = scene["description"].lower()
    return {"scene": scene["name"], "split": split_map.get(scene["name"], "unknown"),
            "location": db.location_of(scene), "timestamp": sample["timestamp"],
            "night": "night" in desc, "rain": "rain" in desc}


# ---------------------------------------------------------------- main
def cache_settings(ds_cfg):
    c = ds_cfg["nuscenes"]["cache"]
    return {"nsweeps": int(c["nsweeps"]), "range": [float(v) for v in c["range"]],
            "min_range": float(c["min_range"]), "image_scale": float(c["image_scale"]),
            "jpeg_quality": int(c["jpeg_quality"]), "compress": bool(c["compress"])}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version")
    ap.add_argument("--root", help="raw nuScenes root (default: dataset.yaml nuscenes.raw_roots)")
    ap.add_argument("--out", help="cache root (default: dataset.yaml nuscenes.cache_root)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="build at most N new samples")
    ap.add_argument("--no-images", action="store_true", help="LiDAR + labels only")
    ap.add_argument("--status", action="store_true", help="report coverage and exit")
    ap.add_argument("--force", action="store_true", help="rebuild samples that are already cached")
    return ap.parse_args()


def main():
    args = parse_args()
    ds_cfg = load_config("dataset")
    ncfg = ds_cfg["nuscenes"]
    version = args.version or ncfg["version"]
    raw = ncfg.get("raw_roots", {}).get(version, ds_cfg["paths"]["nuscenes_root"])
    root = Path(args.root) if args.root else project_path(raw)
    out_dir = (Path(args.out) if args.out else project_path(ncfg["cache_root"])) / version
    cc = cache_settings(ds_cfg)

    t0 = time.time()
    db = NuScenesDB(root, version)
    split_map = load_split_map(version)
    print(f"metadata {version}: {len(db.tables['scene'])} scenes, {len(db.tables['sample'])} samples "
          f"({time.time() - t0:.0f} s to load)")

    index = load_index(out_dir)
    if index is not None and index["meta"]["settings"] != cc and not args.force:
        raise SystemExit(f"cache at {out_dir} was built with different settings:\n"
                         f"  cache: {index['meta']['settings']}\n  config: {cc}\n"
                         "use a new --out folder, or --force to rebuild everything")
    if index is None or args.force:
        index = {"meta": {"version": version, "builder_version": BUILDER_VERSION, "settings": cc,
                          "cameras": list(CAMERAS)}, "samples": {}}

    samples = db.tables["sample"]
    present = [s for s in samples if raw_files_present(db, s)]
    todo = [s for s in present if s["token"] not in index["samples"]]
    if args.status:
        cached_split = {}
        for e in index["samples"].values():
            cached_split[e["split"]] = cached_split.get(e["split"], 0) + 1
        print(f"cached: {len(index['samples'])}/{len(samples)} samples  {cached_split}")
        print(f"raw files on disk for {len(present)} samples, {len(todo)} not cached yet")
        return

    if args.limit:
        todo = todo[:args.limit]
    print(f"raw on disk: {len(present)}/{len(samples)} samples | already cached: "
          f"{len(index['samples'])} | to build: {len(todo)} -> {out_dir}")
    if not todo:
        return
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    if not args.no_images:
        for cam in CAMERAS:
            (out_dir / "images" / cam).mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    done, missing_sweeps, failures = [0], [0], []

    def work(sample):
        try:
            entry = build_sample(db, sample, out_dir, cc, with_images=not args.no_images)
        except Exception as e:                       # keep going, report at the end
            with lock:
                failures.append((sample["token"], repr(e)))
            return
        entry.update(sample_meta(db, sample, split_map))
        entry["images"] = not args.no_images
        with lock:
            index["samples"][sample["token"]] = entry
            missing_sweeps[0] += entry["missing_sweeps"]
            done[0] += 1
            if done[0] % 100 == 0:
                save_index(out_dir, index)
                rate = done[0] / (time.time() - t1)
                print(f"  {done[0]}/{len(todo)}  ({rate:.1f} samples/s, "
                      f"~{(len(todo) - done[0]) / rate / 60:.0f} min left)")

    t1 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(work, todo))
    save_index(out_dir, index)

    size = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    n = len(index["samples"])
    print(f"built {done[0]} samples in {time.time() - t1:.0f} s | cache now {n} samples, "
          f"{size / 1e9:.2f} GB ({size / max(n, 1) / 1e6:.2f} MB/sample)")
    if missing_sweeps[0]:
        print(f"warning: {missing_sweeps[0]} lidar sweeps were missing on disk (those samples have fewer sweeps)")
    if failures:
        print(f"FAILED {len(failures)} samples, first few:")
        for tok, err in failures[:5]:
            print(f"  {tok}: {err}")


if __name__ == "__main__":
    main()
