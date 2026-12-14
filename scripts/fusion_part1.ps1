# Fusion part 1 (~45 min): official eval of the LiDAR-only baseline, camera net v2, visual check.
# Run from E:\AUTONOMOUS_BOT with the env active:   .\scripts\fusion_part1.ps1
# Stops at the first failing step. Output is also saved to outputs\logs\fusion_part1.log
$ErrorActionPreference = "Stop"
Start-Transcript -Path outputs\logs\fusion_part1.log -Append | Out-Null
function Step($name, [scriptblock]$cmd) {
    Write-Host "`n===== $name  ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name" -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }
}
Step "official eval: LiDAR-only final B (baseline)" { python -m src.inference.nuscenes_eval --ckpt outputs/checkpoints/final_B_40ep/best.pt }
Step "camera seg net v2" { python -m src.fusion.train_seg --run-name v2 }
Step "visual check v2" { python -m src.fusion.check_seg --ckpt outputs/checkpoints/seg_v2/best.pt --frames 4 }
Write-Host "`npart 1 done - send the seg_check images, then run scripts\fusion_part2.ps1" -ForegroundColor Green
Stop-Transcript | Out-Null
