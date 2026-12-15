# Fused model, fine-tune path (~11 h unattended): seg check, paint all frames, painted GT db,
# smoke, fine-tune painted B from LiDAR-only B (15 ep), official eval, backup.
# Run from E:\AUTONOMOUS_BOT with the env active:   .\scripts\fusion_finetune.ps1
# Steps already done are skipped by the tools themselves (paint_cache resumes per frame).
# Resume the training step after a stop:
#   python -m src.fusion.train_painted --paint v2 --resume outputs/checkpoints/fusion_ft_B_15ep/last.pt
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force outputs\logs | Out-Null
Start-Transcript -Path outputs\logs\fusion_finetune.log -Append | Out-Null
function Step($name, [scriptblock]$cmd) {
    Write-Host "`n===== $name  ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
}
$B = @("--set", "model.backbone.layer_nums=[3,3,3]", "--set", "model.backbone.num_filters=[48,96,192]",
       "--set", "model.backbone.num_upsample_filters=[64,64,64]", "--set", "model.head.shared_channels=48")
$RUN = "fusion_ft_B_15ep"
$INIT = "outputs/checkpoints/final_B_40ep/best.pt"

# 0. safety copy of the LiDAR-only baseline (fallback model) before anything else
$bk = "outputs\backups\final_B_40ep"
if (-not (Test-Path "$bk\best.pt")) {
    New-Item -ItemType Directory -Force $bk | Out-Null
    Copy-Item outputs\checkpoints\final_B_40ep\* $bk
    Get-ChildItem $bk | ForEach-Object { $_.IsReadOnly = $true }
    Write-Host "baseline B backed up to $bk"
}

Step "seg check (seg v2)" { python -m src.fusion.check_seg --ckpt outputs/checkpoints/seg_v2/best.pt --frames 4 }
Step "paint all frames (seg v2)" { python -m src.fusion.paint_cache --ckpt outputs/checkpoints/seg_v2/best.pt --tag v2 }
Step "painted GT database" { python -m src.fusion.painted_gtdb --paint v2 }
Step "smoke: painted fine-tune" { python -m src.fusion.train_painted --paint v2 --dataset nuscenes --epochs 1 --max-train 40 --max-val 20 @B --init-from $INIT --run-name smoke_fusion_ft }
Step "fine-tune fused B from LiDAR-only B, 15 epochs" { python -m src.fusion.train_painted --paint v2 --dataset nuscenes --epochs 15 --lr 1e-3 --eval-every 5 @B --init-from $INIT --run-name $RUN }
Step "official eval: fused B (fine-tuned)" { python -m src.fusion.eval_painted --paint v2 --ckpt outputs/checkpoints/$RUN/best.pt }

# backup of the fine-tuned model + its eval, so a later scratch run can't touch it
$stamp = Get-Date -Format MMdd_HHmm
$fb = "outputs\backups\${RUN}_$stamp"
New-Item -ItemType Directory -Force $fb | Out-Null
Copy-Item outputs\checkpoints\$RUN\* $fb
Copy-Item outputs\logs\$RUN\train_log.csv $fb -ErrorAction SilentlyContinue
Get-ChildItem outputs\nuscenes_eval -Directory | Sort-Object LastWriteTime | Select-Object -Last 1 |
    ForEach-Object { Copy-Item "$($_.FullName)\metrics.json" "$fb\eval_metrics.json" -ErrorAction SilentlyContinue }
Write-Host "fine-tuned model backed up to $fb"
Write-Host "`nfusion fine-tune done ($(Get-Date -Format HH:mm)). Compare with B: mAP 0.480, NDS 0.563" -ForegroundColor Green
Stop-Transcript | Out-Null
