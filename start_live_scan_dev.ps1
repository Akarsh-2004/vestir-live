# Start backend for local live-scan testing (no login).
# Uses API keys from vestir/.env (GEMINI, etc.) but disables auth gates.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$env:SUPABASE_AUTH_REQUIRED = "0"
$env:REVENUECAT_SUBSCRIPTION_REQUIRED = "0"
$env:DEV_SKIP_AUTH = "1"

$Python = Join-Path $Root "sandbox_vestir_new_pipeline 2\backend\.venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Error "Venv not found at $Python"
}

Write-Host "Backend: http://127.0.0.1:8011 (auth OFF, keys from vestir/.env)" -ForegroundColor Green
Write-Host "In another terminal:" -ForegroundColor Yellow
Write-Host '  cd "sandbox_vestir_new_pipeline 2\frontend"; npm run dev' -ForegroundColor Yellow
Write-Host "Then open http://localhost:5188 -> + -> Live scan" -ForegroundColor Yellow
Write-Host ""

# Free port 8011 if an old backend is still running
$existing = netstat -ano | Select-String ":8011.*LISTENING"
if ($existing) {
    $pidOnPort = ($existing -replace '\s+', ' ').ToString().Trim().Split(' ')[-1]
    if ($pidOnPort -match '^\d+$') {
        Write-Host "Stopping old process on port 8011 (PID $pidOnPort)..." -ForegroundColor Yellow
        Stop-Process -Id ([int]$pidOnPort) -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 1
    }
}

& $Python -m uvicorn pipeline_next.main:app --host 127.0.0.1 --port 8011
