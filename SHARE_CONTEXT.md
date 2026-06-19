# Vestir — Share / Handoff Context (Live Scan + Garment Training)

> **Read this first** if you open this repo in another IDE or on another machine.  
> Last updated: June 2026 — covers live wardrobe scan, perception stack, and YOLO fine-tuning.

---

## What We Were Building

**Live wardrobe scan** — tap-to-save flow in the Vestir app:

```
Camera → detect/track garments → user taps box → crop + validate + Gemini → save to wardrobe
```

No batch review step. User opens **+ → Live scan**, points camera at clothes, taps a highlighted box, confirms AI metadata, saves.

---

## Active Codebase (what matters)

| Path | Role |
|------|------|
| `pipeline_next/` | **Primary backend** — FastAPI, all live-scan logic |
| `sandbox_vestir_new_pipeline 2/pipeline/` | Mirror of `pipeline_next/` (`pipeline.*` imports) |
| `sandbox_vestir_new_pipeline 2/frontend/` | React UI — `LiveScanStage.tsx`, vestir-addon flow |
| `scripts/train_garment_yolo.py` | Fine-tune YOLO on Roboflow garment dataset |
| `garment-classifier.v1i.yolov8.zip` | Roboflow dataset (88 classes, ~13k images) — **keep this zip** |
| `start_live_scan_dev.ps1` | Backend on `:8011`, auth off |
| `start_garment_training.ps1` | CPU training profile for Ryzen / AMD Windows |

**Ignore for day-to-day work:** `vestir/`, `vestir-app/`, `fitted_tryon/`, `finish_my_fit_final/` — legacy/duplicate trees (~GB each).

---

## Live Scan API

| Endpoint | Purpose |
|----------|---------|
| `POST /api/vestir-addon/live-scan/start` | Create session → `job_id` |
| `POST /api/vestir-addon/live-scan/{job_id}/frame` | JPEG frame → detections + guidance |
| `POST /api/vestir-addon/live-scan/{job_id}/select` | User tapped box → crop + Gemini |
| `POST /api/vestir-addon/live-scan/{job_id}/save` | Confirm → wardrobe ingest |

---

## Perception Stack (implemented)

```
Frame loop (fast):
  FashionDetector / YOLO11-seg → scene filter → ByteTrack → heuristic validation → quality score → UI overlays

On tap (heavy):
  FastSAM/GrabCut → matting → CLIP validate → completeness → category → dedup → Gemini metadata
```

### Key backend modules (`pipeline_next/live_scan/`)

| File | Purpose |
|------|---------|
| `session.py` | Frame loop orchestration |
| `fashion_detector.py` | Fine-tuned YOLO if weights exist, else COCO YOLO-seg |
| `fashion_yolo.py` | Loads `data/models/garment-classifier/weights/best.pt` |
| `fashion_taxonomy.py` | Maps 88 Roboflow labels → Vestir categories |
| `held_garment.py` | CV detect for **plain shirts held toward camera** |
| `scene_filter.py` | Reject faces, walls, bottles; allow held garments |
| `scene_modes.py` | `hanging_rack`, `held_garment`, `worn_person`, `mirror_selfie` |
| `garment_validator.py` | CLIP on tap; fast heuristics on frame loop |
| `quality_gate.py` | Multi-dim score + guidance hints |
| `frame_buffer.py` | Best frame per track on tap |
| `perception.py` | Full pipeline on `/select` |
| `live_scan_service.py` | API orchestration (in `vestir_addon/`) |

### Frontend

| File | Purpose |
|------|---------|
| `frontend/src/features/vestir-addon/stages/LiveScanStage.tsx` | Camera, polygon overlays, tap handler |
| `frontend/src/features/vestir-addon/stages/GarmentDetailPanel.tsx` | Slide-up metadata panel |
| `frontend/src/features/vestir-addon/hooks/useVestirAddon.ts` | API hooks |

---

## Config (`.env` or env vars)

```env
GEMINI_API_KEY=...                    # optional; offline fallback exists
DEV_SKIP_AUTH=1                       # local dev
LIVE_SCAN_DETECTOR_BACKEND=fashion
LIVE_SCAN_TRACKER_BACKEND=bytetrack
LIVE_SCAN_VALIDATOR_BACKEND=clip
LIVE_SCAN_HEAVY_MODELS_ON=tap_only    # CLIP/FastSAM only on tap (keeps frame loop fast)
LIVE_SCAN_FASHION_YOLO_PATH=          # auto: data/models/garment-classifier/weights/best.pt
```

---

## Garment YOLO Training

**Dataset:** `garment-classifier.v1i.yolov8.zip` (Roboflow, 88 fashion classes)  
**Extracted folder:** `data/datasets/garment-classifier/` — **do not share loose**; use zip(s) only.

```powershell
# Extract + train (Ryzen CPU — AMD Radeon does not train YOLO reliably on Windows)
python scripts/train_garment_yolo.py --profile amd-ryzen --epochs 30

# Output
data/models/garment-classifier/weights/best.pt
```

After training, restart backend — live scan auto-loads fine-tuned weights.

---

## Local Dev Quickstart

```powershell
# Terminal 1 — backend
.\start_live_scan_dev.ps1

# Terminal 2 — frontend
cd "sandbox_vestir_new_pipeline 2\frontend"
npm install
npm run dev

# Browser: http://localhost:5188 → + → Live scan
```

```powershell
# Verify (no camera)
python "sandbox_vestir_new_pipeline 2/verify_live_scan.py" --with-gemini
```

### Python setup (fresh machine)

```powershell
cd "sandbox_vestir_new_pipeline 2\backend"
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### Weights to download (not in share bundle)

| File | How |
|------|-----|
| `yolo11s-seg.pt` | Auto-download on first YOLO run |
| `yolo11n.pt` | Auto-download for training base |
| CLIP ViT-B/32 | Auto-download on first CLIP use (~400MB) |
| `FastSAM-s.pt` | Auto-download if segmentation backend = fastsam |

Copy `.env` from `vestir/.env` or root `.env` — **never commit secrets**.

---

## Dual-Tree Rule (critical)

Any backend logic change:

1. Edit `pipeline_next/...`
2. Mirror to `sandbox_vestir_new_pipeline 2/pipeline/...`
3. Replace `pipeline_next.` → `pipeline.` in imports

Frontend-only changes: `sandbox_vestir_new_pipeline 2/frontend/` only.

---

## Known Issues / Limitations

1. **Plain black shirts + person in frame** — fixed via `held_garment.py`; needs good lighting
2. **First CLIP load** — slow on CPU (~30–60s); frame loop uses fast heuristics by default
3. **AMD GPU training** — not supported; use `--profile amd-ryzen` (CPU)
4. **Fine-tuned YOLO** — bbox only (no seg masks); polygons from bbox or FastSAM on tap
5. **Backend restart** — clears in-memory live-scan sessions; re-enter live scan for new `job_id`
6. **COCO YOLO** — weak on fashion until `best.pt` training completes

---

## Share Bundle Contents

Created by `scripts/package_for_share.ps1`:

- Source code (`pipeline_next`, sandbox frontend + pipeline, scripts, docs)
- `garment-classifier.v1i.yolov8.zip` (dataset)
- `data/garment-classifier-extracted.zip` (optional pre-extracted dataset — same content)
- `SHARE_CONTEXT.md`, `README_AI.md`, `AGENTS.md`, `CONTEXT.md`

**Excluded:** `node_modules`, `.venv`, `__pycache__`, `.git`, duplicate legacy trees, runtime `data/storage/`, model `.pt` files, secrets (`.env`).

---

## File Map for Continuation

```
pipeline_next/
  api/vestir_addon.py          # live-scan routes
  vestir_addon/live_scan_service.py
  live_scan/                   # full perception stack
  config.py                    # LIVE_SCAN_* settings
  analysis/gemini_analyzer.py  # Gemini prompt for live scan

sandbox_vestir_new_pipeline 2/
  frontend/src/features/vestir-addon/
  pipeline/live_scan/          # mirror of pipeline_next/live_scan
  verify_live_scan.py
```

---

## Docs to Read Next

1. `README_AI.md` — project overview
2. `AGENTS.md` — agent/coding rules
3. `CONTEXT.md` — full pipeline (S1–S4 scenarios)
4. `ARCHITECTURE.md` — module diagrams
5. `DECISIONS.md` — tradeoffs

---

## Contact / Session Notes

- Live scan UX: **effortless closet filming** — observe → auto-capture → background process → filmstrip (see `docs/live_scan_maturity_plan.md`)
- Scene filter intentionally strict for rack scanning; **held_garment** mode added for plain shirts
- Training was started with `--profile amd-ryzen --epochs 30`; check `data/models/garment-classifier/` for `best.pt` and training logs
