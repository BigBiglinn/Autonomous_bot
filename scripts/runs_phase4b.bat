@echo off
REM Phase 4b overnight runs on the blobs 1-3 cache (same data as run A).
REM Run from E:\AUTONOMOUS_BOT:   scripts\runs_phase4b.bat
REM A run that crashes does not stop the next one.
set PY=E:\AUTONOMOUS_BOT\.conda\python.exe -m src.training.train --dataset nuscenes --epochs 10 --eval-every 2

set B6=--set "model.backbone.layer_nums=[3,3,3]" --set "model.backbone.num_filters=[48,96,192]" --set "model.backbone.num_upsample_filters=[64,64,64]" --set "model.head.shared_channels=48"
set C2=--set "dataset.nuscenes.pillar.size=[0.256,0.256,8.0]" --set "model.backbone.layer_nums=[3,3,3]" --set "model.backbone.num_upsample_filters=[64,64,64]"
set ONESWEEP=--set "dataset.nuscenes.nsweeps=1" --set "dataset.nuscenes.use_velocity=false"

REM B: 0.2 m pillars, narrower + shallower net (~25 GMAC)
call %PY% %B6% --run-name B_thin_0.2m_10sw_lr2e-3
REM C: 0.256 m pillars (400x400 grid), full width, shallower (~25 GMAC)
call %PY% %C2% --run-name C_coarse_0.256m_10sw_lr2e-3
REM D: B's model with 1 sweep, no velocity (how much do multi-sweep + IMU buy us?)
call %PY% %B6% %ONESWEEP% --run-name D_thin_0.2m_1sw_lr2e-3
REM E: B's model, lower LR
call %PY% %B6% --lr 0.001 --run-name E_thin_0.2m_10sw_lr1e-3
echo all phase 4b runs finished
