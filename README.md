# Autonomous_Bot

LiDAR bird's-eye-view perception (PointPillars) for an autonomous bot fully controlled on an FPGA.

Plan: train in float -> shrink for FPGA -> INT8 quantize (Vitis AI) -> deploy (KV260 default) -> navigation.

## Layout
- `configs/` - dataset paths and preprocessing params (repo-relative paths)
- `src/preprocessing/` - point cloud prep (crop, ground removal, pillars)
- `src/models/`, `src/training/`, `src/inference/` - model code
- `fpga/` - quantization, HLS/RTL, simulation, deployment
- `src/fusion/`, `camera_*` files - parked (LiDAR-only for now)

## Setup (Windows, phases 0-1)
    conda activate E:\AUTONOMOUS_BOT\.conda
    pip install -r requirements.txt
    pytest

Phase 2 onwards (training, Vitis AI) moves to Linux.
