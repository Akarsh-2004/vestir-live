#!/usr/bin/env bash
# Starts Vestir backend (pipeline_next) + frontend (Vite).
# Usage: ./start.sh
#   Git Bash / WSL / macOS / Linux

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SANDBOX_DIR="$SCRIPT_DIR/sandbox_vestir_new_pipeline 2"
FRONTEND_DIR="$SANDBOX_DIR/frontend"
VENV_DIR="$SANDBOX_DIR/backend/.venv"
BACKEND_LOG="${TMPDIR:-/tmp}/vestir-backend.log"
BACKEND_ERR_LOG="${TMPDIR:-/tmp}/vestir-backend.err.log"
FRONTEND_LOG="${TMPDIR:-/tmp}/vestir-frontend.log"
FRONTEND_ERR_LOG="${TMPDIR:-/tmp}/vestir-frontend.err.log"
BACKEND_URL="http://127.0.0.1:8011"
FRONTEND_URL="http://127.0.0.1:5188"

export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=4096}"

echo "=========================================================="
echo "Vestir — start backend + frontend"
echo "=========================================================="

command_exists() { command -v "$1" >/dev/null 2>&1; }

python_cmd() {
  if command_exists py; then echo "py -3"
  elif command_exists python3; then echo "python3"
  elif command_exists python; then echo "python"
  else echo ""; fi
}

PYTHON_CMD="$(python_cmd)"
if [ -z "$PYTHON_CMD" ]; then
  echo "Python 3 not found. Install Python 3.11+."
  exit 1
fi

if [ -f "$VENV_DIR/Scripts/python.exe" ]; then
  VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
elif [ -f "$VENV_DIR/bin/python" ]; then
  VENV_PYTHON="$VENV_DIR/bin/python"
else
  echo "Creating Python venv..."
  $PYTHON_CMD -m venv --clear "$VENV_DIR"
  if [ -f "$VENV_DIR/Scripts/python.exe" ]; then
    VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
  else
    VENV_PYTHON="$VENV_DIR/bin/python"
  fi
  "$VENV_PYTHON" -m pip install -r "$SANDBOX_DIR/backend/requirements.txt"
fi

if ! command_exists npm; then
  echo "npm not found. Install Node.js 20+."
  exit 1
fi

if [ ! -d "$FRONTEND_DIR/node_modules" ]; then
  echo "Installing frontend packages..."
  (cd "$FRONTEND_DIR" && npm install)
fi

free_port() {
  local port=$1
  if command_exists lsof; then
    for pid in $(lsof -ti :"$port" 2>/dev/null || true); do
      echo "-> Freeing port $port (PID $pid)"
      kill -9 "$pid" 2>/dev/null || true
    done
  fi
}

wait_for_url() {
  local url=$1
  local label=$2
  local i=0
  while [ "$i" -lt 90 ]; do
    if command_exists curl && curl -sf "$url" >/dev/null 2>&1; then
      echo "$label ready: $url"
      return 0
    fi
    sleep 1
    i=$((i + 1))
  done
  echo "$label did not start in time ($url)"
  return 1
}

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "Stopping services..."
  [ -n "${BACKEND_PID:-}" ] && kill "$BACKEND_PID" 2>/dev/null || true
  [ -n "${FRONTEND_PID:-}" ] && kill "$FRONTEND_PID" 2>/dev/null || true
  free_port 8011
  free_port 5188
  echo "Done."
  exit 0
}
trap cleanup EXIT INT TERM

free_port 8011
free_port 5188
sleep 0.5

echo "Starting backend at $BACKEND_URL ..."
(cd "$SCRIPT_DIR" && "$VENV_PYTHON" -m uvicorn pipeline_next.main:app --host 127.0.0.1 --port 8011) \
  >"$BACKEND_LOG" 2>"$BACKEND_ERR_LOG" &
BACKEND_PID=$!

echo "Starting frontend at $FRONTEND_URL ..."
(cd "$FRONTEND_DIR" && npm run dev -- --host 127.0.0.1 --port 5188) \
  >"$FRONTEND_LOG" 2>"$FRONTEND_ERR_LOG" &
FRONTEND_PID=$!

echo ""
echo "Frontend:  $FRONTEND_URL"
echo "Backend:   $BACKEND_URL"
echo "API docs:  $BACKEND_URL/docs"
echo "Logs:      $BACKEND_LOG | $FRONTEND_LOG"
echo "Press Ctrl+C to stop both."
echo ""

wait_for_url "$BACKEND_URL/health" "Backend" || {
  echo "Backend error log:"
  tail -n 20 "$BACKEND_ERR_LOG" 2>/dev/null || true
  exit 1
}

# Vite has no /health; wait for TCP port via curl root
wait_for_url "$FRONTEND_URL/" "Frontend" || {
  echo "Frontend error log:"
  tail -n 20 "$FRONTEND_ERR_LOG" 2>/dev/null || true
  exit 1
}

echo "Both services running."
wait "$BACKEND_PID" "$FRONTEND_PID"
