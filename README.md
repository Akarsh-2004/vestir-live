# Vestir Live

Continuous live wardrobe scan for [Vestir](https://github.com/Akarsh-2004/vestir-live) — point your camera at clothes, auto-capture stable detections, process in the background, and build a filmstrip closet without tap-to-save friction.

## What's in this repo

| Path | Purpose |
|------|---------|
| `pipeline_next/` | Primary FastAPI backend — live scan, perception, wardrobe ingest |
| `sandbox_vestir_new_pipeline 2/pipeline/` | Mirror of backend (`pipeline.*` imports) |
| `sandbox_vestir_new_pipeline 2/frontend/` | React UI — `LiveScanStage.tsx`, filmstrip tray |
| `scripts/train_garment_yolo.py` | Fine-tune YOLO11 on Roboflow garment dataset (88 classes) |
| `data/models/garment-classifier/weights/best.pt` | Fine-tuned detector (auto-loaded when present) |
| `docs/live_scan_maturity_plan.md` | Product + engineering roadmap |

## Quick start

### Backend

```bash
cd "sandbox_vestir_new_pipeline 2/backend"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cd ../..
DEV_SKIP_AUTH=1 "sandbox_vestir_new_pipeline 2/backend/.venv/bin/python" \
  -m uvicorn pipeline_next.main:app --host 127.0.0.1 --port 8011
```

### Frontend

```bash
cd "sandbox_vestir_new_pipeline 2/frontend"
npm install
npm run dev
```

Open the app → **+ → Live scan**.

### Health check

```bash
curl http://127.0.0.1:8011/health
```

## Live scan API

| Endpoint | Purpose |
|----------|---------|
| `POST /api/vestir-addon/live-scan/start` | Create session |
| `POST /api/vestir-addon/live-scan/{job_id}/frame` | Send camera frame |
| `GET /api/vestir-addon/live-scan/{job_id}/tray` | Filmstrip tray (detected → saved) |
| `POST /api/vestir-addon/live-scan/{job_id}/close` | End session |

## Garment YOLO training

Dataset is **not** in this repo (~1.5 GB). Download `garment-classifier.v1i.yolov11.zip` from Roboflow and place at repo root, then:

```bash
./start_garment_training.sh          # Mac — 8 epochs default
TRAIN_EPOCHS=20 ./start_garment_training.sh   # extend from checkpoint
```

Output: `data/models/garment-classifier/weights/best.pt` — restart backend to load.

## Key env vars

```env
LIVE_SCAN_CAPTURE_MODE=auto
LIVE_SCAN_STABLE_FRAMES=3
LIVE_SCAN_AUTO_STABLE_FRAMES=8
LIVE_SCAN_DEV_OVERLAY=0
DEV_SKIP_AUTH=1
GEMINI_API_KEY=...   # optional, for metadata on save
```

## Verify

```bash
python "sandbox_vestir_new_pipeline 2/verify_live_scan.py" --unit-only
```

## Docs

- `SHARE_CONTEXT.md` — handoff overview
- `README_AI.md` — agent / contributor quick reference
- `AGENTS.md` — coding conventions (dual-tree mirror rule)
