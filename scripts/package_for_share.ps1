# Create shareable bundles for Vestir (live scan + training).
#
# Output (in repo root):
#   vestir_share_code_YYYYMMDD.zip     — source only (~80MB), no node_modules/venv
#   data/garment-classifier-extracted.zip — compressed dataset folder (if extracted)
#
# Also keep (already present): garment-classifier.v1i.yolov8.zip — original Roboflow export
#
# Usage: powershell -ExecutionPolicy Bypass -File scripts/package_for_share.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Stamp = Get-Date -Format "yyyyMMdd"
$CodeZip = Join-Path $Root "vestir_share_code_$Stamp.zip"

Write-Host "Vestir share packager (split bundles)" -ForegroundColor Cyan
Write-Host "Root: $Root"

# --- 1. Compress extracted dataset folder (non-zip) ---
$ExtractedDataset = Join-Path $Root "data\datasets\garment-classifier"
$DatasetArchive = Join-Path $Root "data\garment-classifier-extracted.zip"

if (Test-Path $ExtractedDataset) {
    $needsZip = -not (Test-Path $DatasetArchive)
    if (-not $needsZip) {
        $needsZip = (Get-Item $ExtractedDataset).LastWriteTime -gt (Get-Item $DatasetArchive).LastWriteTime
    }
    if ($needsZip) {
        Write-Host "[zip] data/datasets/garment-classifier -> data/garment-classifier-extracted.zip" -ForegroundColor Yellow
        if (Test-Path $DatasetArchive) { Remove-Item $DatasetArchive -Force }
        # tar streams better than Compress-Archive on large trees
        tar -acf $DatasetArchive -C (Split-Path $ExtractedDataset -Parent) (Split-Path $ExtractedDataset -Leaf)
        $mb = [math]::Round((Get-Item $DatasetArchive).Length / 1048576, 1)
        Write-Host "      Done (${mb} MB). You can delete the extracted folder to save disk." -ForegroundColor Green
    } else {
        Write-Host "[skip] data/garment-classifier-extracted.zip up to date" -ForegroundColor DarkGray
    }
} else {
    Write-Host "[skip] no extracted dataset folder" -ForegroundColor DarkGray
}

# --- 2. Code bundle via tar (memory-safe) ---
if (Test-Path $CodeZip) { Remove-Item $CodeZip -Force }

$TarExcludes = @(
    "--exclude=node_modules",
    "--exclude=.venv",
    "--exclude=venv",
    "--exclude=__pycache__",
    "--exclude=.git",
    "--exclude=.cursor",
    "--exclude=dist",
    "--exclude=.pytest_cache",
    "--exclude=agent-transcripts",
    "--exclude=terminals",
    "--exclude=*.pyc",
    "--exclude=.env",
    "--exclude=*.mp4",
    "--exclude=WhatsApp*",
    "--exclude=vestir",
    "--exclude=vestir-app",
    "--exclude=fitted_tryon",
    "--exclude=finish_my_fit_final",
    "--exclude=chefic's_codex_version",
    "--exclude=chefic's_codex_version.zip",
    "--exclude=data/storage",
    "--exclude=data/datasets/garment-classifier",
    "--exclude=data/vector",
    "--exclude=wardrobe.db",
    "--exclude=*.pt",
    "--exclude=vestir_share_*.zip",
    "--exclude=vestir_share_code_*.zip"
)

$IncludePaths = @(
    "pipeline_next",
    "sandbox_vestir_new_pipeline 2",
    "scripts",
    "docs",
    "chrome-extension",
    "live_garments_detection",
    "SHARE_CONTEXT.md",
    "SETUP_AFTER_UNZIP.md",
    "README_AI.md",
    "AGENTS.md",
    "CONTEXT.md",
    "ARCHITECTURE.md",
    "DECISIONS.md",
    "TASKS.md",
    "PROJECT_STRUCTURE.md",
    "start_live_scan_dev.ps1",
    "start_garment_training.ps1",
    "start.ps1",
    "start.sh",
    "Dockerfile",
    "render.yaml",
    ".gitignore",
    ".dockerignore"
)

# Filter to paths that exist
$Existing = @()
foreach ($p in $IncludePaths) {
    if (Test-Path (Join-Path $Root $p)) { $Existing += $p }
}

Write-Host "[zip] Creating code bundle: $CodeZip" -ForegroundColor Yellow
Write-Host "      Excludes: node_modules, .venv, legacy trees, runtime data, .pt weights"

$tarArgs = @("-acf", $CodeZip) + $TarExcludes + $Existing
& tar @tarArgs

if (-not (Test-Path $CodeZip)) {
    Write-Error "Code zip failed to create"
}

$codeMb = [math]::Round((Get-Item $CodeZip).Length / 1048576, 1)
Write-Host "      Code bundle: ${codeMb} MB" -ForegroundColor Green

# --- 3. Summary ---
Write-Host ""
Write-Host "=== Share these files ===" -ForegroundColor Cyan
Write-Host "  1. SHARE_CONTEXT.md (read first, also in code zip)"
Write-Host ("  2. {0}" -f $CodeZip)
if (Test-Path (Join-Path $Root "garment-classifier.v1i.yolov8.zip")) {
    $dsMb = [math]::Round((Get-Item (Join-Path $Root "garment-classifier.v1i.yolov8.zip")).Length / 1048576, 1)
    Write-Host ("  3. garment-classifier.v1i.yolov8.zip ({0} MB) - dataset" -f $dsMb)
}
if (Test-Path $DatasetArchive) {
    $exMb = [math]::Round((Get-Item $DatasetArchive).Length / 1048576, 1)
    Write-Host ("     data/garment-classifier-extracted.zip ({0} MB) - same dataset, alt format" -f $exMb)
}
$best = Join-Path $Root "data\models\garment-classifier\weights\best.pt"
if (Test-Path $best) {
    $bMb = [math]::Round((Get-Item $best).Length / 1048576, 1)
    Write-Host ("  4. best.pt ({0} MB) - optional trained weights" -f $bMb)
}
Write-Host ""
Write-Host "New machine: unzip code, npm install, pip install, copy .env, extract ONE dataset zip." -ForegroundColor DarkGray
