# Vestir — backend for mobile / LAN device testing (listens on all interfaces)
# Run from frontend folder:  .\start-mobile.ps1
# Then set Settings → Backend URL to http://<your-pc-lan-ip>:8011 on the phone

$ErrorActionPreference = "Stop"
$REPO_ROOT = (Resolve-Path (Join-Path $PSScriptRoot "..\..") -ErrorAction Stop).Path
$BACKEND_DIR = Join-Path $PSScriptRoot "..\backend"
$VENV_PYTHON = Join-Path (Join-Path $BACKEND_DIR ".venv\Scripts") "python.exe"

if (-not (Test-Path $VENV_PYTHON)) {
    Write-Host "Virtual env not found. Run ..\start.ps1 once to create it."
    exit 1
}

$lan = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike '127.*' -and $_.PrefixOrigin -ne 'WellKnown' } |
    Select-Object -First 1 -ExpandProperty IPAddress

Write-Host "Starting Vestir API on 0.0.0.0:8011 (reachable from phone on same Wi-Fi)"
if ($lan) {
    Write-Host "Set app Backend URL to: http://${lan}:8011"
} else {
    Write-Host "Could not detect LAN IP. Use ipconfig and set Backend URL manually."
}
Write-Host "Press Ctrl+C to stop."
Write-Host ""

Set-Location $REPO_ROOT
& $VENV_PYTHON -m uvicorn pipeline_next.main:app --host 0.0.0.0 --port 8011
