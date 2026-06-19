#!/usr/bin/env bash
# Fine-tune garment YOLO on Apple Silicon (MPS) or CPU fallback.
# Output: data/models/garment-classifier/weights/best.pt

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PYTHON="${ROOT}/sandbox_vestir_new_pipeline 2/backend/.venv/bin/python"
LOG_DIR="${ROOT}/data/models/garment-classifier"
DATASET_DIR="${ROOT}/data/datasets/garment-classifier"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/train.log"

if [[ ! -x "$PYTHON" ]]; then
  echo "Venv not found. Run first:"
  echo '  cd "sandbox_vestir_new_pipeline 2/backend" && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt'
  exit 1
fi

HAS_DATASET=0
if [[ -d "${ROOT}/garment-classifier.v1i.yolov11" && -f "${ROOT}/garment-classifier.v1i.yolov11/data.yaml" ]]; then
  HAS_DATASET=1
elif [[ -f "${ROOT}/garment-classifier.v1i.yolov11.zip" ]]; then
  HAS_DATASET=1
elif [[ -f "${ROOT}/garment-classifier.v1i.yolov8.zip" ]]; then
  HAS_DATASET=1
elif [[ -f "${ROOT}/data/garment-classifier-extracted.zip" ]]; then
  HAS_DATASET=1
elif [[ -f "${DATASET_DIR}/data.yaml" && -d "${DATASET_DIR}/train/images" ]]; then
  HAS_DATASET=1
fi

if [[ "$HAS_DATASET" -eq 0 ]]; then
  echo "Garment training dataset not found."
  echo ""
  echo "Copy ONE of these from your share bundle:"
  echo "  • garment-classifier.v1i.yolov11.zip   → repo root"
  echo "  • garment-classifier.v1i.yolov11/      → extracted folder in repo root"
  echo "  • garment-classifier.v1i.yolov8.zip    → repo root (legacy export)"
  echo "  • data/garment-classifier-extracted.zip  → data/"
  echo ""
  echo "Already trained elsewhere? Skip training and copy weights to:"
  echo "  data/models/garment-classifier/weights/best.pt"
  echo ""
  echo "See SHARE_CONTEXT.md for details."
  exit 1
fi

RESUME_FLAG=""
if [[ -f "${ROOT}/data/models/garment-classifier/weights/last.pt" ]]; then
  RESUME_FLAG="--resume"
  echo "Resuming from checkpoint (epoch progress in train.log)"
fi

EPOCHS="${TRAIN_EPOCHS:-8}"

echo "Garment YOLO training — Apple Silicon profile (${EPOCHS} epochs)"
echo "Log: $LOG_FILE"
echo "Override epochs: TRAIN_EPOCHS=20 ./start_garment_training.sh"
echo "This may take 1–3 hours on M4. Keep this terminal open."
echo ""

"$PYTHON" scripts/train_garment_yolo.py --profile apple-silicon --epochs "$EPOCHS" $RESUME_FLAG 2>&1 | tee -a "$LOG_FILE"
