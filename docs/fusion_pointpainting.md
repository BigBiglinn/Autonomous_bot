# Side task: camera + LiDAR fusion (PointPainting)

The main path (LiDAR-only, config B) is not touched. Everything here lives in
`src/fusion/` + `src/models/camera_encoder.py` and only imports main-path code.

## Idea
1. A small camera CNN labels every image pixel: background / car / truck / ... (11 classes).
2. Every LiDAR point is projected into the 6 cameras and gets those 11 class scores
   as extra features ("painting"). Points no camera sees get zeros.
3. The same PointPillars (config B) trains on the painted points: 21 pillar features
   instead of 10. Nothing else in the detector changes.

On the board: camera net on the DPU (6 images) -> painting in C++ on the ARM ->
PointPillars on the DPU. Camera net ~2 GMAC/image (~12 GMAC for 6), all Conv/BN/ReLU/ConvTranspose.

## Camera labels
nuScenes has no pixel labels for these images, so labels come from the 3D boxes:
each box is projected into the camera (clipped at the near plane), its outline is filled,
near boxes drawn over far ones. Boxes no LiDAR point hit = "ignore". Rough, but painting
only needs "which class is this point", not perfect masks.
Check: `outputs/visualizations/seg_label_check.jpg`.

## Steps (run from the repo root, env active)
| # | Command | Time (rough) |
|---|---|---|
| 0 | `python -m src.fusion.train_seg --max-train 50 --max-val 20 --epochs 1 --epoch-size 200 --workers 0 --run-name smoke` | 2 min |
| 1 | `python -m src.fusion.train_seg --run-name v1` | 2-4 h |
| 1b | `python -m src.fusion.check_seg --ckpt outputs/checkpoints/seg_v1/best.pt` | 1 min |
| 2 | `python -m src.fusion.paint_cache --ckpt outputs/checkpoints/seg_v1/best.pt --tag v1` | ~45 min, ~13 GB |
| 3 | `python -m src.fusion.painted_gtdb --paint v1` | ~15 min, ~19 GB (16 cols vs 5 in the 6 GB LiDAR db) |
| 4 | `python -m src.fusion.train_painted --paint v1 --dataset nuscenes ...` (same flags as B) | like B |
| 5 | `python -m src.fusion.eval_painted --paint v1 --ckpt outputs/checkpoints/<run>/best.pt` | 10 min |

Compare step 5 against B's official eval on the same cache: that difference is what the camera buys.

## Camera net v3 (17 Dec)
v2 stops at 0.362 object mIoU. Measured on 300 val + 300 train frames:
- 0.49 on training frames vs 0.37 on val: it overfits (random init, weak augmentation).
- Big vehicles are missed or confused with each other: recall trailer 38 %, construction vehicle 30 %, truck 53 %.
- v2's receptive field is ~135 px of a 400 px wide image, so it never sees a whole near truck.
- Not the cause: score calibration (class biases tuned on one half give only +0.3 to +1.0 pt on the other half).

v3 = ResNet18 encoder with ImageNet weights (last block dropped) + small decoder, zoom/crop augmentation with
labels re-rendered from the boxes, rare-class image sampling, cross-entropy + Lovasz loss, weight averaging.
3.32 GMAC/image, 19.9 for 6 cameras (v2: 11.7). Same input and output shape, so painting is unchanged.

    python -m src.fusion.train_seg --run-name v3
    python -m src.fusion.eval_seg --ckpt outputs/checkpoints/seg_v2/best.pt outputs/checkpoints/seg_v3/best.pt

A better camera net does not change the boxes by itself: repaint (`--tag v3`), rebuild the painted GT database
and fine-tune the detector again.

## Known limits
- Older LiDAR sweeps (up to 0.45 s old) are painted with the keyframe images: moving objects get slightly shifted paint. Standard in PointPainting.
- GT-sampling pastes objects with the paint from their source frame (the camera "saw" them there).
- After new blobs are cached: rerun step 2 (skips done frames) and step 3.
