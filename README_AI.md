# Vestir — AI Agent Quickstart

## What This Project Does
Vestir is an AI fashion pipeline: upload clothing photos → detect garments → extract transparent crops → enrich with metadata (Gemini or offline) → store in SQLite + vector index → compose outfits on aligned canvas → expose via FastAPI + React.

## How It Is Structured
```
vestir_final/
├── pipeline_next/          ← PRIMARY BACKEND (FastAPI, Python)
│   ├── api/                HTTP endpoints
│   ├── analysis/           Gemini + offline metadata extraction
│   ├── composer/           Canvas alignment + Gemini image ops
│   ├── database/           SQLite schema + CRUD
│   ├── detectors/          YOLO, SCHP, GrabCut, face blur
│   ├── parsing/            Semantic parsing pipeline
│   ├── scenarios/          S1-S4 ingestion flows
│   ├── services/           Storage, model registry, cache, vector store
│   └── vision/             Standalone face blur
├── sandbox_vestir_new_pipeline 2/  ← SANDBOX (mirrors pipeline_next) + FRONTEND
│   ├── pipeline/           Identical structure, pipeline.* namespace
│   ├── frontend/           React 19 + Vite 8 + Tailwind 4
│   └── backend/            Launcher + requirements.txt
├── start.sh / start.ps1    Launcher scripts
└── data/                   Uploads, crops, aligned, DB, vectors
```

## Important Modules (pipeline_next/)

| Module | Key File | What It Does |
|--------|----------|--------------|
| Upload | `api/upload.py` | File upload, scene routing, job creation |
| Scene routing | `detectors/scene_classifier.py` | S1-S4 classification (rule-based) |
| YOLO detection | `detectors/yolo_detector.py` | Person + flat-lay garment detection |
| SCHP parsing | `parsing/schp/inference.py` | CE2P semantic human parsing |
| Semantic map | `parsing/semantic_mapper.py` | LIP → Vestir category mapping |
| Fine parser | `parsing/fine_parser.py` | 8-stage granular human parsing |
| Gemini analysis | `analysis/gemini_client.py` | Fashion metadata (API + offline fallback) |
| Colors | `analysis/oklch_scorer.py` | OKLCH color extraction + harmony |
| Tags/embeddings | `analysis/siglip_tagger.py` | Heuristic tags + 256-d embeddings |
| Vector search | `services/vector_store.py` | Cosine similarity search |
| Composer | `composer/alignment.py` | 1024×1024 canvas alignment |
| Group photo | `scenarios/group_photo.py` | S4: multi-person selection + parsing |

## Critical Constraints

1. **Dual tree**: `pipeline_next/` uses `pipeline_next.*` imports; sandbox uses `pipeline.*` — edit BOTH
2. **No real SAM2**: "SAM2SegmenterFallback" is GrabCut — do not document as actual SAM2
3. **Gemini is optional**: Set `GEMINI_API_KEY` in `.env` for distinct per-garment metadata. Without it, offline rules assign color-based subtypes (e.g. `blue shirt`) with `brand: Unknown` — not identical retail labels.
4. **Garment cleanup (Stage 2.5)**: `parsing/garment_cleanup.py` subtracts SCHP/YCrCb body parts from masks before wardrobe RGBA export (SegFormer + fine_parser + SCHP builder).
5. **In-memory cache only**: S2/S4 staged jobs lost on server restart
6. **SCHP seated-person blind spot**: Models don't detect pants/shoes for seated persons; geometric fallback exists
7. **AVIF on Windows**: OpenCV can't read .avif — PIL fallback in `storage_service.load_image()`
8. **Frontend is minimal**: Single `App.tsx` component, no router, no state library, no tests
9. **Heuristic embeddings**: "SigLIP" tagger is pure heuristic — no neural network, despite the name

## Current Development Focus
- Making the pipeline run reliably on Windows (AVIF loading, SCHP checkpoint handling)
- Improving seated person parsing (centroid relaxation, geometric bottom/shoe fallback)
- Suppressing SCHP false-positive "scarf" detections for shirt collar/tie regions
- Both `pipeline_next/` and sandbox need synchronized changes

## Startup
- Backend: `uvicorn pipeline_next.main:app --host 127.0.0.1 --port 8011` (from project root)
- Frontend: `npm run dev` from `sandbox_vestir_new_pipeline 2/frontend/`
- Windows: `.\start.ps1` (handles everything)
- Backend URL: `http://127.0.0.1:8011`, Frontend URL: `http://127.0.0.1:5188`
- **Mobile / iOS**: Capacitor bundle — see `docs/MOBILE.md`; `npm run build:mobile` + `npx cap sync`; LAN backend via `frontend/start-mobile.ps1`

## Key Files to Read First
1. `pipeline_next/config.py` — all settings with defaults
2. `pipeline_next/router.py` — API route inventory
3. `pipeline_next/database/models.py` — DB schema
4. `pipeline_next/scenarios/group_photo.py` — most complex ingestion flow
5. `context.md` — detailed pipeline context (being replaced by these docs)
