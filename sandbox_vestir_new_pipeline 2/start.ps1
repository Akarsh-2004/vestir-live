# Vestir sandbox - start backend (8011) + frontend (5188)
# Run:  .\start.ps1
# Stop: Ctrl+C

param(
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$SCRIPT_DIR = $PSScriptRoot
$REPO_ROOT = (Resolve-Path (Join-Path $SCRIPT_DIR "..") -ErrorAction Stop).Path
$BACKEND_DIR = Join-Path $SCRIPT_DIR "backend"
$FRONTEND_DIR = Join-Path $SCRIPT_DIR "frontend"
$VENV_DIR = Join-Path $BACKEND_DIR ".venv"
$VENV_PYTHON = Join-Path (Join-Path $VENV_DIR "Scripts") "python.exe"
$REQ_FILE = Join-Path $BACKEND_DIR "requirements.txt"
$BACKEND_LOG = Join-Path $env:TEMP "vestir-sandbox-backend.log"
$BACKEND_ERR_LOG = Join-Path $env:TEMP "vestir-sandbox-backend.err.log"
$FRONTEND_LOG = Join-Path $env:TEMP "vestir-sandbox-frontend.log"
$FRONTEND_ERR_LOG = Join-Path $env:TEMP "vestir-sandbox-frontend.err.log"

function Test-PortListening {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return ($null -ne $conn -and $conn.Count -gt 0)
}

function Stop-PortListeners {
    param([int]$Port)
    Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Host "-> Releasing port $Port (PID $($_.OwningProcess))..."
        Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "=========================================================="
Write-Host "Vestir Sandbox - Backend + Frontend"
Write-Host "=========================================================="
Write-Host "Root: $SCRIPT_DIR"

$PYTHON_EXE = ""
if (Get-Command py -ErrorAction SilentlyContinue) {
    $ver = & py -3 --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        $PYTHON_EXE = "py"
        $PYTHON_ARGS = @("-3")
    }
}
if (-not $PYTHON_EXE -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $ver = & python --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        $PYTHON_EXE = "python"
        $PYTHON_ARGS = @()
    }
}
if (-not $PYTHON_EXE) {
    Write-Host "Python 3 not found. Install Python 3.11+ and add it to PATH."
    exit 1
}
Write-Host "Using: $PYTHON_EXE"

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "npm not found. Install Node.js 20+."
    exit 1
}

if (-not $SkipInstall) {
    if (-not (Test-Path $VENV_PYTHON)) {
        Write-Host "[1/3] Creating virtual environment..."
        if ($PYTHON_ARGS.Count -gt 0) {
            & $PYTHON_EXE @PYTHON_ARGS -m venv $VENV_DIR
        } else {
            & $PYTHON_EXE -m venv $VENV_DIR
        }
        if (-not (Test-Path $VENV_PYTHON)) {
            Write-Host "Failed to create venv at $VENV_DIR"
            Write-Host "Tip: pause OneDrive sync or move the project outside OneDrive, then retry."
            exit 1
        }
    } else {
        Write-Host "[1/3] Virtual environment OK."
    }

    Write-Host "Installing Python packages (may take a while on first run)..."
    & $VENV_PYTHON -m pip install -q -r $REQ_FILE
    if ($LASTEXITCODE -ne 0) { exit 1 }

    $NODE_MODULES = Join-Path $FRONTEND_DIR "node_modules"
    if (-not (Test-Path $NODE_MODULES)) {
        Write-Host "[2/3] Installing frontend packages..."
        Push-Location $FRONTEND_DIR
        try { npm install } finally { Pop-Location }
    } else {
        Write-Host "[2/3] Frontend packages OK."
    }
} else {
    Write-Host "[1-2/3] Skipping install."
    if (-not (Test-Path $VENV_PYTHON)) {
        Write-Host "venv missing at $VENV_PYTHON. Run .\start.ps1 without SkipInstall first."
        exit 1
    }
}

Write-Host "[3/3] Starting services..."
Stop-PortListeners -Port 8011
Stop-PortListeners -Port 5188
Start-Sleep -Seconds 3
foreach ($port in @(8011, 5188)) {
    if (Test-PortListening -Port $port) {
        Stop-PortListeners -Port $port
        Start-Sleep -Seconds 2
    }
}

Write-Host "Backend:  http://127.0.0.1:8011  (pipeline_next, logs: $BACKEND_LOG)"
$BACKEND_PROC = Start-Process `
    -FilePath $VENV_PYTHON `
    -ArgumentList @("-m", "uvicorn", "pipeline_next.main:app", "--host", "127.0.0.1", "--port", "8011") `
    -WorkingDirectory $REPO_ROOT `
    -RedirectStandardOutput $BACKEND_LOG `
    -RedirectStandardError $BACKEND_ERR_LOG `
    -PassThru -WindowStyle Hidden

Write-Host "Frontend: http://127.0.0.1:5188  (logs: $FRONTEND_LOG)"
$env:NODE_OPTIONS = "--max-old-space-size=4096"
# npm on Windows is a .cmd shim; Start-Process needs cmd.exe
$FRONTEND_PROC = Start-Process `
    -FilePath "cmd.exe" `
    -ArgumentList @(
        "/c", "npm run dev -- --host 127.0.0.1 --port 5188"
    ) `
    -WorkingDirectory $FRONTEND_DIR `
    -RedirectStandardOutput $FRONTEND_LOG `
    -RedirectStandardError $FRONTEND_ERR_LOG `
    -PassThru -WindowStyle Hidden

Write-Host ""
Write-Host "Open http://127.0.0.1:5188 in your browser."
Write-Host "API docs: http://127.0.0.1:8011/docs"
Write-Host "Press Ctrl+C to stop both servers."
Write-Host "=========================================================="

$deadline = (Get-Date).AddSeconds(120)
while ((Get-Date) -lt $deadline) {
    if ((Test-PortListening -Port 8011) -and (Test-PortListening -Port 5188)) {
        Write-Host "Both services are up."
        break
    }
    if (-not (Get-Process -Id $BACKEND_PROC.Id -ErrorAction SilentlyContinue)) {
        Write-Host "Backend exited early. See: $BACKEND_ERR_LOG"
        Get-Content $BACKEND_ERR_LOG -Tail 30 -ErrorAction SilentlyContinue
        exit 1
    }
    Start-Sleep -Milliseconds 750
}

if (-not (Test-PortListening -Port 8011)) {
    Write-Host "Backend did not start. Last lines of error log:"
    Get-Content $BACKEND_ERR_LOG -Tail 40 -ErrorAction SilentlyContinue
    exit 1
}

try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:8011/health" -TimeoutSec 10
    if (-not $health.vestir_addon) {
        Write-Host "ERROR: /api/vestir-addon is not on this backend (Add items will 404)." -ForegroundColor Red
        Write-Host "  Stop all Python on port 8011, then run this script again."
        Write-Host "  app_module=$($health.app_module)"
        exit 1
    }
    Write-Host "vestir-addon API: OK"
} catch {
    Write-Host "ERROR: Could not reach /health on 8011" -ForegroundColor Red
    exit 1
}

try {
    while ($true) {
        if (-not (Test-PortListening -Port 8011)) {
            Write-Host "Backend stopped. See $BACKEND_ERR_LOG"
            break
        }
        if (-not (Test-PortListening -Port 5188)) {
            Write-Host "Frontend stopped. See $FRONTEND_ERR_LOG"
            break
        }
        Start-Sleep -Seconds 2
    }
} finally {
    Stop-PortListeners -Port 8011
    Stop-PortListeners -Port 5188
    Write-Host "All services stopped."
}
