# Fine-tune garment YOLO on Ryzen 5 + AMD Radeon (Windows).
# Uses CPU (all Ryzen cores) — YOLO training does not reliably use AMD GPU on Windows.
# Estimated time: several hours for 30 epochs on ~12k images.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = Join-Path $Root "sandbox_vestir_new_pipeline 2\backend\.venv\Scripts\python.exe"
$LogDir = Join-Path $Root "data\models\garment-classifier"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "train.log"

Write-Host "Garment YOLO training — Ryzen CPU profile" -ForegroundColor Green
Write-Host "Log: $LogFile" -ForegroundColor Yellow
Write-Host "This runs for several hours. Keep this window open." -ForegroundColor Yellow
Write-Host ""

& $Python scripts/train_garment_yolo.py --profile amd-ryzen --epochs 30 2>&1 | Tee-Object -FilePath $LogFile
