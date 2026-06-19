param(
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$SANDBOX_DIR = Join-Path $SCRIPT_DIR "sandbox_vestir_new_pipeline 2"
$FRONTEND_DIR = Join-Path $SANDBOX_DIR "frontend"
$VENV_DIR = Join-Path (Join-Path $SANDBOX_DIR "backend") ".venv"
$BACKEND_LOG = Join-Path $env:TEMP "vestir-backend.log"
$BACKEND_ERR_LOG = Join-Path $env:TEMP "vestir-backend.err.log"
$FRONTEND_LOG = Join-Path $env:TEMP "vestir-frontend.log"
$FRONTEND_ERR_LOG = Join-Path $env:TEMP "vestir-frontend.err.log"

function Test-PortListening {
    param([int]$Port)
    try {
        $conn = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
        if ($conn.Count -gt 0) { return $true }
    } catch { }
    return [bool](netstat -ano 2>$null | Select-String -Pattern "127\.0\.0\.1:$Port\s+.*LISTENING" -Quiet)
}

function Wait-ForPort {
    param(
        [int]$Port,
        [string]$Label,
        [int]$TimeoutSec = 180
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-PortListening -Port $Port) {
            Write-Host "$Label is listening on port $Port."
            return $true
        }
        Start-Sleep -Seconds 2
    }
    return $false
}

function Start-NpmDev {
    param(
        [string]$WorkingDirectory,
        [string]$StdoutLog,
        [string]$StderrLog
    )
    $env:NODE_OPTIONS = "--max-old-space-size=4096"
    $common = @{
        WorkingDirectory = $WorkingDirectory
        RedirectStandardOutput = $StdoutLog
        RedirectStandardError = $StderrLog
        PassThru = $true
        WindowStyle = 'Hidden'
    }
    if ($env:OS -eq 'Windows_NT') {
        return Start-Process -FilePath 'cmd.exe' -ArgumentList @('/c', 'npm run dev') @common
    }
    $npm = (Get-Command npm -ErrorAction Stop).Source
    return Start-Process -FilePath $npm -ArgumentList @('run', 'dev') @common
}

function Stop-AllServices {
    Write-Host "Stopping services..."
    & (Join-Path $SCRIPT_DIR "stop-ports.ps1") -Aggressive | Out-Host
}

Write-Host "=========================================================="
Write-Host "Vestir AI - Updated Pipeline (pipeline_next) Startup"
Write-Host "=========================================================="

$PYTHON_CMD = ""
foreach ($cmd in @("python", "py")) {
    $ver = & $cmd --version 2>$null
    if ($LASTEXITCODE -eq 0 -and $ver -match "Python 3") {
        $PYTHON_CMD = $cmd
        break
    }
}
if (-not $PYTHON_CMD) {
    Write-Host "Python 3 was not found. Install Python 3.11+ and add it to PATH."
    exit 1
}
Write-Host "Using Python: $PYTHON_CMD"

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "npm was not found. Install Node.js 20+ and add it to PATH."
    exit 1
}
Write-Host "Using npm: $(npm --version)"

$VENV_PYTHON = Join-Path (Join-Path $VENV_DIR "Scripts") "python.exe"
if (-not (Test-Path $VENV_PYTHON)) {
    Write-Host "Virtual environment missing. Creating at $VENV_DIR ..."
    & $PYTHON_CMD -m venv --clear $VENV_DIR
    $req = Join-Path (Join-Path $SANDBOX_DIR "backend") "requirements.txt"
    & $VENV_PYTHON -m pip install -r $req
    if ($LASTEXITCODE -ne 0) { exit 1 }
} else {
    Write-Host "Virtual environment already exists."
}

$NODE_MODULES = Join-Path $FRONTEND_DIR "node_modules"
if (-not (Test-Path $NODE_MODULES)) {
    Push-Location $FRONTEND_DIR
    try { npm install } finally { Pop-Location }
} else {
    Write-Host "Node packages are already installed."
}

# Clear logs and free ports (use -Aggressive if ports stay busy)
& (Join-Path $SCRIPT_DIR "stop-ports.ps1") -Aggressive

"" | Set-Content $BACKEND_LOG -Encoding UTF8
"" | Set-Content $BACKEND_ERR_LOG -Encoding UTF8

Write-Host ""
Write-Host "Starting FastAPI backend (pipeline_next) at http://127.0.0.1:8011 ..."
Write-Host "  First start can take 1-2 minutes while models load."

$BACKEND_PROC = Start-Process `
    -FilePath $VENV_PYTHON `
    -ArgumentList @("-m", "uvicorn", "pipeline_next.main:app", "--host", "127.0.0.1", "--port", "8011") `
    -WorkingDirectory $SCRIPT_DIR `
    -RedirectStandardOutput $BACKEND_LOG `
    -RedirectStandardError $BACKEND_ERR_LOG `
    -PassThru -WindowStyle Hidden

if (-not $BACKEND_PROC) {
    Write-Host "Failed to launch backend process." -ForegroundColor Red
    exit 1
}

if (-not (Wait-ForPort -Port 8011 -Label "Backend" -TimeoutSec 180)) {
    Write-Host "ERROR: Backend did not start on port 8011." -ForegroundColor Red
    if (Test-Path $BACKEND_ERR_LOG) {
        Write-Host "--- backend err log ---"
        Get-Content $BACKEND_ERR_LOG -Tail 25
    }
    Stop-Process -Id $BACKEND_PROC.Id -Force -ErrorAction SilentlyContinue
    exit 1
}

try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:8011/health" -TimeoutSec 15
    if (-not $health.vestir_addon) {
        Write-Host "ERROR: /api/vestir-addon missing on this backend." -ForegroundColor Red
        Write-Host "  app_module=$($health.debug.app_module)"
        Stop-Process -Id $BACKEND_PROC.Id -Force -ErrorAction SilentlyContinue
        exit 1
    }
    Write-Host "vestir-addon API: OK (app_module=$($health.debug.app_module))"
} catch {
    Write-Host "ERROR: /health failed on http://127.0.0.1:8011/health" -ForegroundColor Red
    if (Test-Path $BACKEND_ERR_LOG) { Get-Content $BACKEND_ERR_LOG -Tail 25 }
    Stop-Process -Id $BACKEND_PROC.Id -Force -ErrorAction SilentlyContinue
    exit 1
}

Write-Host "Starting Vite frontend at http://127.0.0.1:5188 ..."
$FRONTEND_PROC = Start-NpmDev -WorkingDirectory $FRONTEND_DIR -StdoutLog $FRONTEND_LOG -StderrLog $FRONTEND_ERR_LOG
if (-not $FRONTEND_PROC) {
    Write-Host "Failed to start frontend." -ForegroundColor Red
    Stop-Process -Id $BACKEND_PROC.Id -Force -ErrorAction SilentlyContinue
    exit 1
}

if (-not (Wait-ForPort -Port 5188 -Label "Frontend" -TimeoutSec 90)) {
    Write-Host "ERROR: Frontend did not start on port 5188." -ForegroundColor Red
    if (Test-Path $FRONTEND_ERR_LOG) { Get-Content $FRONTEND_ERR_LOG -Tail 20 }
    Stop-AllServices
    exit 1
}

Write-Host ""
Write-Host "Both services are up."
Write-Host "  App:      http://127.0.0.1:5188"
Write-Host "  API:      http://127.0.0.1:8011"
Write-Host "  Health:   http://127.0.0.1:8011/health"
Write-Host "  Logs:     $BACKEND_ERR_LOG"
Write-Host ""
Write-Host "Press Ctrl+C to stop."

try {
    while ($true) {
        if (-not (Get-Process -Id $BACKEND_PROC.Id -ErrorAction SilentlyContinue)) {
            Write-Host "Backend exited. See $BACKEND_ERR_LOG"
            break
        }
        if (-not (Test-PortListening -Port 8011)) {
            Write-Host "Backend port closed. See $BACKEND_ERR_LOG"
            break
        }
        if (-not (Test-PortListening -Port 5188)) {
            Write-Host "Frontend stopped. See $FRONTEND_ERR_LOG"
            break
        }
        Start-Sleep -Seconds 2
    }
} finally {
    Stop-AllServices
    Write-Host "All services stopped."
}
