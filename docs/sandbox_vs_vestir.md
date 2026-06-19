# Sandbox vs Vestir — Comparison

## What Are These Two Systems?

The terminology can be confusing. Let's be precise:

| Term | What It Really Means |
|------|---------------------|
| **Vestir** (the product) | The overall AI wardrobe digitization product — everything in this repo |
| **pipeline_next/** | The **upgraded** backend codebase (`pipeline_next.*` namespace) — primary |
| **sandbox_vestir_new_pipeline 2/** | The **sandbox** — contains the **same backend** (mirrored as `pipeline.*`) PLUS the **frontend** |
| **vestir/** subdirectory | The **legacy prototypes** — Express.js, Three.js, YOLOv3 experiments |

So really the comparison is: **`pipeline_next/` (upgraded) vs `sandbox_vestir_new_pipeline 2/pipeline/` (sandbox mirror)**

---

## Architecture Comparison

| Dimension | pipeline_next/ (Upgraded) | sandbox_vestir_new_pipeline 2/pipeline/ |
|-----------|--------------------------|----------------------------------------|
| **Python namespace** | `pipeline_next.*` | `pipeline.*` |
| **Entry point** | `pipeline_next/main.py` | `backend/app.py` → `pipeline.main` |
| **Port** | 8011 | 8011 (same, only one runs at a time) |
| **Frontend** | ❌ No frontend bundled | ✅ React 19 + Vite 8 + Tailwind 4 |
| **Code mirror** | Primary (changes promoted here) | ~95% identical to pipeline_next |
| **Purpose** | Production-grade, clean namespace | Development/testing + UI host |

---

## Backend Comparison

Both backends are functionally identical. They differ only in import namespace:

```python
# pipeline_next/ uses:
from pipeline_next.config import settings
from pipeline_next.detectors.yolo_detector import yolo_detector

# sandbox pipeline/ uses:
from pipeline.config import settings
from pipeline.detectors.yolo_detector import yolo_detector
```

**Any logic change must be applied to BOTH trees** — this is the critical maintenance burden documented in `AGENTS.md`.

---

## Frontend Comparison

Only the sandbox has a frontend. `pipeline_next/` has no UI.

| Aspect | React Frontend (sandbox) |
|--------|------------------------|
| Framework | React 19 + TypeScript 5 |
| Build tool | Vite 8 |
| CSS | Tailwind CSS 4 |
| Icons | Lucide React |
| State | Local useState (no Redux/Zustand) |
| Router | None (view switching via useState) |
| Tests | None |
| Bundle | ~160KB gzipped (estimate) |
| Dev port | 5188 |

**3 views:**
1. **Capture** (Ingest): Upload → SVG person hover/click → SegFormer parsing → job poll
2. **Wardrobe**: Grid with filters/search/delete
3. **Try On (Studio)**: Layered 1024×1024 PNG stacking

---

## Models Used (Both Systems)

| Model | Source | Used For | GPU Required? | Fallback |
|-------|--------|----------|--------------|----------|
| YOLO11-seg | Ultralytics auto-download | Person + garment detection | No (CPU ok) | CV Otsu threshold |
| SegFormer-B2 | HuggingFace `mattmdjaga/segformer_b2_clothes` | Clothing label segmentation (S4 stage 2) | Preferred CPU ok | SCHP CE2P |
| SCHP CE2P | Custom checkpoint | 20-class human body parsing | No (CPU ok) | Geometric splits |
| GrabCut | OpenCV built-in | Boundary refinement | No | Polygon mask |
| Gemini 1.5 Flash | Google REST API | Fashion metadata analysis | No (API call) | Offline rule engine |
| Gemini 2.5 Flash | Google REST API | Image cutout extraction | No (API call) | Gemini 3.1 → Imagen → fallback |
| Haar Cascade | OpenCV built-in | Face detection | No | Skip (no blur) |
| YOLOv8 accessories | HuggingFace `akahana/yolov8n-accessories` | Wrist accessories (optional) | No | Skip |

---

## Data Flow Comparison

Both systems produce identical output data structures. The flow is identical because the code is mirrored.

```
Upload → Scene Classification → Scenario Pipeline
→ Garment Detection → Segmentation → Transparent Crop
→ Color Analysis (OKLCH) → Visual Tags + 256-d Embedding
→ Gemini/Rule Metadata → SQLite Insert → Canvas Alignment
→ Vector Index Update
```

---

## Performance Characteristics

| Operation | Typical Duration | Notes |
|-----------|-----------------|-------|
| S1 Flat Single (Gemini) | 5-8 seconds | Gemini cutout + metadata |
| S1 Flat Single (offline) | 2-4 seconds | YOLO + GrabCut + rule engine |
| S3 Single Worn | 8-15 seconds | SCHP + GrabCut + Gemini ×2-4 |
| S4 Stage 1 | 1-2 seconds | YOLO + face blur (sync) |
| S4 Stage 2 (SegFormer) | 10-30 seconds | SegFormer + Gemini ×3 |
| S4 Stage 2 (Gemini) | 8-20 seconds | Gemini cutout ×3 + metadata ×3 |
| Gemini Direct | 3-6 seconds | Single cutout + metadata |
| Canvas Alignment | < 0.5 seconds | Pure Pillow, no ML |
| Text Search | < 0.1 seconds | In-memory Python loop |
| Vector Search | < 0.1 seconds | NumPy cosine, ~1K items |
| Try-On | 5-15 seconds | Gemini composite |

---

## Feature Differences

| Feature | pipeline_next | sandbox/pipeline |
|---------|--------------|-----------------|
| S1-S4 ingestion | ✅ | ✅ |
| Gemini direct upload | ✅ | ✅ |
| Outfit composer | ✅ | ✅ |
| Try-on API | ✅ | ✅ |
| Matching/search | ✅ | ✅ |
| Finish My Fit | ✅ | ✅ |
| Style outfit | ✅ | ✅ |
| React UI | ❌ | ✅ |
| Chrome Extension | Shares backend | Shares backend |

---

## Shared Concepts (Both Systems)

1. **Four ingestion scenarios** (S1/S2/S3/S4) with identical business logic
2. **Fallback chain** at every layer (no hard failures)
3. **1024×1024 canvas alignment** with fixed Y-anchors
4. **OKLCH color scoring** for harmony
5. **256-d heuristic embedding** for similarity
6. **SQLite + JSON vector store** for persistence
7. **In-memory cache** for staged (S2/S4) jobs
8. **Gemini API optional** — full offline operation

---

## Reusable Components (Cross-System)

These modules are effectively shared (same code, different namespace):

| Module | Reuse Opportunity |
|--------|-----------------|
| `analysis/gemini_client.py` | Could become a shared package |
| `analysis/oklch_scorer.py` | Pure algorithm, namespace-independent |
| `analysis/siglip_tagger.py` | Pure CV, namespace-independent |
| `composer/alignment.py` | Pure Pillow/OpenCV, namespace-independent |
| `database/models.py` | SQL schema is identical |
| `services/vector_store.py` | JSON cosine search, generic |
| `services/matching.py` | Domain logic, portable |

---

## Migration Opportunities

1. **Merge into single package**: Remove the dual-tree complexity by making `pipeline_next/` the only backend, kept in sync automatically. Remove `sandbox/pipeline/` entirely.

2. **Move frontend**: The React frontend doesn't need to live inside the sandbox folder — it can be a top-level `frontend/` directory.

3. **Shared library**: Extract `analysis/`, `composer/alignment.py`, `services/matching.py` into a shared `vestir_core` package imported by both backends.

4. **SegFormer as default**: Now that SegFormer is integrated and tested, make it the default (not opt-in) parser for S3 as well as S4.

---

## Integration Opportunities

### Chrome Extension ↔ Backend
The extension connects directly to the backend (`http://127.0.0.1:8011`). It currently:
- Reads wardrobe items
- Does text search
- Runs try-on compositing
- Shows "Finish My Fit" suggestions

**Missing:** The extension could also trigger uploads (currently manual). Adding a "Save to Vestir" button for detected product images on e-commerce pages.

### Legacy `vestir/vestir-prototype/` ↔ Current System
The prototype uses Express.js with its own embedding sidecar, tryon sidecar, and vision sidecar. **None of these are active** — they are archived reference implementations. Migration path: replace with current FastAPI endpoints.

---

## Technical Debt

| Issue | Location | Impact | Priority |
|-------|----------|--------|----------|
| Dual code tree | `pipeline_next/` vs `sandbox/pipeline/` | Every logic change = double edit | HIGH |
| SCHP checkpoint download | `parsing/schp/model_loader.py` | Offline use requires manual setup | HIGH |
| In-memory cache for staged jobs | `services/cache.py` | S2/S4 state lost on restart | MEDIUM |
| Heuristic "SigLIP" tagger | `analysis/siglip_tagger.py` | Name misleading; quality limited | MEDIUM |
| No frontend tests | `frontend/` | Can't catch regressions | MEDIUM |
| Monolithic App.tsx | `frontend/src/App.tsx` | ~580 lines, hard to extend | LOW |
| SAM2 naming | `detectors/sam2_segmenter.py` | Misleading; it's GrabCut not SAM2 | LOW |
| AVIF loading Windows | `services/storage_service.py` | PIL fallback exists, fragile | LOW |

---

## Strengths vs Weaknesses

### Strengths
- **Robust fallback chain** — never fails hard, always produces a result
- **Zero mandatory dependencies** — runs fully offline with no API keys
- **Comprehensive scenario coverage** — handles all practical clothing photography scenarios
- **Clean layer architecture** — routes → scenarios → detectors → services
- **Composer is genuinely useful** — stacking 4 transparent PNGs is elegant and fast

### Weaknesses
- **Dual maintenance burden** — two identical codebases to keep in sync
- **No production readiness** — no auth, no multi-user, no cloud deployment
- **Heuristic embeddings** — "SigLIP" is misleading; similarity search quality is limited
- **Seated person blind spot** — SCHP doesn't detect pants/shoes for seated persons
- **In-memory stage cache** — S2/S4 state lost on server restart (user must re-upload)
- **Browser only** — no mobile app, no API SDK
- **No batch processing UI** — S2 confirmation UI requires custom frontend handling
