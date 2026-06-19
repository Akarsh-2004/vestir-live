# Executive Summary

## 1. What is Sandbox?

The **Sandbox** (`sandbox_vestir_new_pipeline 2/`) is the **active development environment** for Vestir. It contains two parts:

**Backend (`pipeline/`)**: A near-identical mirror of `pipeline_next/` but under the `pipeline.*` Python namespace. It runs the same FastAPI server on port 8011 and implements the full S1-S4 ingestion pipelines, outfit composer, try-on, and matching features.

**Frontend (`frontend/`)**: A React 19 + Vite 8 + Tailwind CSS 4 single-page application. This is the only UI in the entire repository. It provides three views:
- **Capture**: Upload images, see blurred SVG polygon overlay, click to parse a person's clothing
- **Wardrobe**: Browse, filter, search, and delete ingested garments
- **Try On (Studio)**: Stack four aligned transparent PNG layers (hat/top/bottom/shoes) to compose outfits

The sandbox is *not* a toy — it is the working product that users interact with.

---

## 2. What is Vestir?

**Vestir** is an **AI-powered wardrobe digitization and outfit composition system**. It is the overall product name for everything in this repository.

Core capabilities:
- **Photograph any clothing** → automatically extract it as a transparent RGBA PNG
- **AI metadata enrichment** → get garment type, brand, material, style, occasion, season, pairing suggestions
- **Digital wardrobe** → searchable SQLite database + 256-dimensional vector similarity index
- **Outfit composer** → stack hat/top/bottom/shoes as 1024×1024 transparent layers without a mannequin
- **AI styling** → Gemini picks the best outfit from your closet; offline rule engine when no key
- **Chrome extension** → browse wardrobe, try-on, and "Finish My Fit" from any browser tab

---

## 3. What Problem Does Each Solve?

**Problem Vestir solves:** Physical wardrobes are invisible. People don't know what they own, struggle to compose outfits, and can't "try on" e-commerce products before buying.

**What Vestir delivers:**
- Turn a phone camera photo into a searchable garment record in 5-30 seconds
- Compose outfits without a physical mannequin or 3D model
- AI styling that picks harmonious combinations from what you actually own
- E-commerce try-on that composites garments onto user photos

**What the Sandbox specifically solves:** Provides a complete, runnable development environment with a frontend UI for testing the entire pipeline end-to-end without building a production deployment.

---

## 4. How Does Each Pipeline Work?

### S1 — Single Flat Lay (most common)
```
Upload flat garment photo
→ YOLO detects garment bbox
→ GrabCut refines boundaries
→ Save as transparent RGBA PNG
→ K-Means extracts 3 dominant OKLCH colors
→ Heuristic tagger creates 256-d embedding + visual tags
→ Gemini 1.5 Flash (or offline rules) analyzes metadata
→ Save to SQLite + vector index + aligned 1024×1024 PNG
```
Duration: 5-8 seconds (Gemini), 2-4 seconds (offline)

### S2 — Multi Flat Lay (user confirms items)
```
Upload → YOLO detects N garments → UI shows confirmation → user selects → background batch
```

### S3 — Single Worn Outfit
```
Upload portrait photo
→ YOLO detects person → face blurred
→ SCHP CE2P parses body into upper/lower/shoes
→ GrabCut refines each layer boundary
→ Per-layer: colors + tags + Gemini metadata
→ 2-4 garments saved to wardrobe
```
Duration: 8-15 seconds

### S4 — Group Photo (two-stage, most complex)
```
Stage 1 (sync):
  Upload → YOLO detects N persons → face blurred
  → SVG polygon overlay returned to UI

User clicks a person →

Stage 2 (background):
  SegFormer-B2 parses clothing labels for that person
  → OR SCHP fine parser (if SegFormer not loaded)
  → OR Gemini extracts top/bottom/shoes cutouts
  → Per-garment: colors + tags + Gemini metadata
  → Save to wardrobe
```
Duration: Stage 1: 1-2s, Stage 2: 10-30s

---

## 5. Most Important Services

| Service | File | What It Does |
|---------|------|-------------|
| **Gemini Client** | `analysis/gemini_client.py` | Provides fashion metadata via multimodal AI; complete offline rule engine fallback |
| **Storage Service** | `services/storage_service.py` | All file I/O; AVIF format fallback for Windows; path management |
| **Model Registry** | `services/model_registry.py` | Lazy-loads SegFormer-B2; repairs Windows/OneDrive HuggingFace cache corruption |
| **Vector Store** | `services/vector_store.py` | JSON-backed cosine similarity search for 256-d embeddings |
| **Matching Service** | `services/matching.py` | Text search, hybrid similarity scoring, finish-fit, style-outfit |
| **Upload Cache** | `services/cache.py` | In-memory TTL storage for S2/S4 staged jobs (lost on restart) |
| **Database** | `database/storage.py` | All SQLite CRUD — jobs + wardrobe items |

---

## 6. Most Important Models

| Model | Purpose | Type | Notes |
|-------|---------|------|-------|
| **YOLO11-seg** | Person + garment detection + segmentation | Neural network (Ultralytics) | Auto-downloaded; weights at `yolo11s-seg.pt`; fallback: Otsu CV |
| **SegFormer-B2** | 18-class clothing label segmentation | Neural network (HuggingFace) | `mattmdjaga/segformer_b2_clothes`; best quality for S4 |
| **SCHP CE2P** | 20-class LIP human body parsing | Neural network (ResNet-101) | Requires checkpoint in `data/storage/checkpoints/`; fallback: geometric splits |
| **Gemini 1.5 Flash** | Fashion metadata analysis (multimodal) | REST API | Requires `GEMINI_API_KEY`; fallback: offline rule engine |
| **Gemini 2.5 Flash** | Image cutout extraction + try-on compositing | REST API | Cascade fallback: 3.1 → 3.0 → Imagen 4.0 |
| **GrabCut (OpenCV)** | Boundary refinement | Classical CV | Named "SAM2SegmenterFallback" — NOT actual SAM2 |
| **Haar Cascade** | Face detection for privacy blur | Classical CV | OpenCV built-in |
| **K-Means (OpenCV)** | Dominant color clustering | Classical CV | OKLCH space, 3 clusters |
| **Heuristic "SigLIP"** | 256-d visual embedding + tags | Pure Python | NOT a neural net despite the name |

---

## 7. How Does Data Move Through the System?

```
UPLOAD                              STORAGE
──────                              ───────
File bytes ──→ save_upload()   ──→  data/storage/uploads/{uuid}.png
                                    
DETECTION                           
─────────                           
uploads/{uuid}.png ──→ YOLO    ──→  [{box, polygon, confidence}]
                   ──→ SceneClassifier ──→ scene_type (S1/S2/S3/S4)
                   
SEGMENTATION                        
────────────                        
{polygon} ──→ GrabCut          ──→  binary mask
binary mask ──→ extract_crop() ──→  RGBA numpy array
RGBA array ──→ save_crop()     ──→  data/storage/crops/{item_id}.png

ANALYSIS
────────
RGBA ──→ K-Means               ──→  [{rgb, weight, oklch}]          → colors
RGBA ──→ heuristic tagger      ──→  [tags], embedding[256]          → tags + vector
RGBA ──→ Gemini multimodal     ──→  {garment_type, brand, style, …} → metadata

PERSISTENCE
───────────
metadata + colors + tags + image_path ──→ wardrobe.db (wardrobe_items)
embedding[256] ──→ data/vector/embeddings.json

POST-PROCESSING
──────────────
crops/{item_id}.png ──→ align_to_canvas() ──→ data/storage/aligned/{item_id}.png
                    ──→ update_wardrobe_item_alignment() in DB

SERVING
───────
/data/storage/* static mount serves all PNG files to frontend
/api/wardrobe   returns DB rows with relative file paths
```

---

## 8. Files a New Engineer Must Read First

**In order:**

1. **`README_AI.md`** — 5-minute quickstart, startup commands, key constraints
2. **`CONTEXT.md`** — Product purpose, terminology (S1-S4, SCHP, LIP, OKLCH, etc.)
3. **`ARCHITECTURE.md`** — System diagram with all components and relationships
4. **`pipeline_next/config.py`** — All configurable values; understand paths and thresholds
5. **`pipeline_next/router.py`** — Complete API surface at a glance
6. **`pipeline_next/database/models.py`** — The data schema everything is built on
7. **`docs/pipeline_inventory.md`** (this documentation) — Each scenario pipeline explained
8. **`pipeline_next/scenarios/single_flat.py`** — Simplest ingestion; the canonical pattern
9. **`pipeline_next/scenarios/group_photo.py`** — Most complex; reveals all module dependencies
10. **`pipeline_next/analysis/gemini_client.py`** — AI layer + offline fallback rule engine

---

## 9. Technical Debt

| Issue | Severity | Location | Notes |
|-------|----------|----------|-------|
| **Dual code tree** (pipeline_next vs sandbox/pipeline) | 🔴 HIGH | Both pipeline trees | Every change = double edit with namespace swap |
| **SCHP checkpoint not bundled** | 🔴 HIGH | `parsing/schp/model_loader.py` | Must be manually downloaded; no auto-download |
| **In-memory S2/S4 cache** | 🟡 MEDIUM | `services/cache.py` | Stage state lost on server restart |
| **Misleading "SigLIP" name** | 🟡 MEDIUM | `analysis/siglip_tagger.py` | Pure heuristic, no neural net |
| **Seated person blind spot** | 🟡 MEDIUM | `parsing/schp/inference.py` | SCHP doesn't detect pants/shoes for seated people |
| **Misleading "SAM2" name** | 🟡 MEDIUM | `detectors/sam2_segmenter.py` | It's GrabCut, not SAM2 |
| **AVIF loading on Windows** | 🟡 MEDIUM | `services/storage_service.py` | PIL fallback exists but brittle |
| **Monolithic App.tsx** | 🟢 LOW | `frontend/src/App.tsx` | ~580 lines; hard to extend |
| **No frontend tests** | 🟢 LOW | `frontend/` | Regressions caught manually |
| **SCHP false-positive scarf** | 🟢 LOW | `parsing/semantic_mapper.py` | Shirt collar detected as scarf |

---

## 10. What Should Be Improved First?

**Priority 1 — Merge the dual code tree**
The `pipeline_next/` vs `sandbox_vestir_new_pipeline 2/pipeline/` split is the largest source of ongoing maintenance overhead. Every logic fix requires editing two near-identical files. The fix: make `pipeline_next/` the one backend, move the React frontend to `frontend/` at the root, and delete `sandbox/pipeline/` entirely.

**Priority 2 — SCHP checkpoint distribution**
The SCHP CE2P model requires a manually downloaded checkpoint. Add auto-download logic (like YOLO11-seg) or document the exact download URL and expected path clearly in a setup script.

**Priority 3 — Persist staged job cache to SQLite**
S2 and S4 staging state (garment polygons, person polygons) is stored in an in-memory dict. This is lost on server restart, forcing users to re-upload. Fix: serialize `upload_cache` entries to a `staged_jobs` SQLite table.

**Priority 4 — Rename misleading modules**
- `sam2_segmenter.py` → `grabcut_segmenter.py`
- `siglip_tagger.py` → `heuristic_tagger.py`
Preserving the `SAM2SegmenterFallback` class name (as noted in `AGENTS.md`) documents upgrade intent, but the file name should still be honest.

**Priority 5 — Add real semantic embeddings**
Replace the heuristic 256-d embedding with a real image encoder (CLIP, SigLIP, or SegFormer feature extractor). This would dramatically improve similarity search quality.
