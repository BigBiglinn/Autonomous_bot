# Fusion part 2 (~18-24 h, unattended): paint all frames, painted GT db, train fused B, official eval.
# Run from E:\AUTONOMOUS_BOT with the env active:   .\scripts\fusion_part2.ps1
# Resume after a stop:  python -m src.fusion.train_painted --paint v2 --resume outputs/checkpoints/fusion_B_40ep/last.pt
$ErrorActionPreference = "Stop"
Start-Transcript -Path outputs\logs\fusion_part2.log -Append | Out-Null
function Step($name, [scriptblock]$cmd) {
    Write-Host "`n===== $name  ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
}
$B = @("--set", "model.backbone.layer_nums=[3,3,3]", "--set", "model.backbone.num_filters=[48,96,192]",
       "--set", "model.backbone.num_upsample_filters=[64,64,64]", "--set", "model.head.shared_channels=48")
Step "paint all frames (seg v2)" { python -m src.fusion.paint_cache --ckpt outputs/checkpoints/seg_v2/best.pt --tag v2 }
Step "painted GT database" { python -m src.fusion.painted_gtdb --paint v2 }
Step "smoke: painted training" { python -m src.fusion.train_painted --paint v2 --dataset nuscenes --epochs 1 --max-train 40 --max-val 20 @B --run-name smoke_fusion }
Step "train fused B, 40 epochs" { python -m src.fusion.train_painted --paint v2 --dataset nuscenes --epochs 40 --eval-every 5 @B --run-name fusion_B_40ep }
Step "official eval: fused B" { python -m src.fusion.eval_painted --paint v2 --ckpt outputs/checkpoints/fusion_B_40ep/best.pt }
Write-Host "`nfusion done ($(Get-Date -Format HH:mm))" -ForegroundColor Green
Stop-Transcript | Out-Null
