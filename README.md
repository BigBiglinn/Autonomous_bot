# Autonomous_Bot

Car-mounted 360 deg camera + LiDAR perception unit, BEV detection (PointPillars), deployed on an FPGA.

Plan: train in float (nuScenes) -> camera fusion -> shrink for FPGA -> INT8 quantize (Vitis AI) -> deploy (ZCU102, ZCU104 fallback).
Full plan: claude/roadmap.md in the Claude project.

## Layout
- `configs/` - dataset paths and preprocessing params (repo-relative paths)
- `src/preprocessing/` - point cloud prep (crop, ground removal, pillars)
- `src/models/`, `src/training/`, `src/inference/` - model code
- `fpga/` - quantization, HLS/RTL, simulation, deployment
- `src/data/` - nuScenes reader (no devkit needed) + compact cache builder/reader
- `src/fusion/`, `camera_*` files - camera fusion (next phase)

## Setup (Windows, phases 0-1)
    conda activate E:\AUTONOMOUS_BOT\.conda
    pip install -r requirements.txt
    pytest

## Train the detector (works on Windows now, pure PyTorch)
Model: PointPillars encoder + SECOND backbone + anchor-free CenterPoint-style head
(`src/models/`). No OpenPCDet / custom CUDA ops needed.

    # 1. sanity check (~5 min): must reach val mAP ~1.0 on the frames it trained on
    python -m src.training.train --overfit 16 --epochs 60 --eval-every 20
    # 2. full KITTI run (train 3712 / val 3769 frames)
    python -m src.training.train
    # 3. curves + BEV prediction plots for the report
    python -m src.visualization.plot_curves outputs/logs/<run>/train_log.csv
    python -m src.inference.predict --ckpt outputs/checkpoints/<run>/best.pt --num 10

Metric: BEV centre-distance AP (0.5/1/2/4 m, R40), nuScenes-style. Not KITTI's
3D-IoU AP; the OpenPCDet baseline in phase 2 gives numbers comparable to papers.

Vitis AI quantization and the OpenPCDet reference baseline move to Linux.

## nuScenes (main dataset)
Raw data goes in `data/nuscenes/` (maps, samples, sweeps, v1.0-*). Training never reads it:
it reads a compact cache (~1.6 MB/sample incl. 6 resized images; mini = 0.66 GB, full trainval ~55 GB).
Workflow for the big dataset: download a chunk of blobs -> build cache -> check -> delete raw -> next chunk.

    # 1. build / extend the cache (skips samples already cached, only builds what's on disk)
    python -m src.data.nuscenes_cache --version v1.0-mini --workers 8
    python -m src.data.nuscenes_cache --status
    # 2. eyeball it: boxes must sit on the point clusters and line up in the 6 cameras
    python -m src.visualization.nuscenes_check --split val --index 0 20 40
    # 3. GT database for copy-paste augmentation (rebuild after caching new blobs)
    python -m src.data.nuscenes_gtdb --version v1.0-trainval
    # 4. sanity overfit (must reach mAP ~1.0), then train
    python -m src.training.train --dataset nuscenes --overfit 2 --epochs 60 --eval-every 30 --batch-size 2
    python -m src.training.train --dataset nuscenes     # settings: training.yaml -> nuscenes
    # 5. official nuScenes mAP / NDS (devkit) on the cached val frames
    python -m src.inference.nuscenes_eval --ckpt outputs/checkpoints/<run>/best.pt

Cache settings (sweeps, range, image size) live in `configs/dataset.yaml` under `nuscenes.cache`;
changing them needs a rebuild, so they're set wider than training uses.
nuScenes LIDAR_TOP frame: y = forward, x = right (KITTI is x forward).
Training uses class-balanced frame sampling (CBGS-style, `src/training/cbgs.py`) and GT-sampling
(pastes rare objects from the GT database; switched off for the last `fade_epochs`).
Metric printed during training: centre-distance AP with the nuScenes thresholds and class ranges
(approximates the official mAP). `nuscenes_eval` gives the official mAP/NDS via the devkit; with only
part of val cached it evaluates those frames only (marked PARTIAL), and classes with no GT count as 0 AP.
