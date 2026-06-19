# Sandbox Architecture

## Overview

The **Sandbox** (`sandbox_vestir_new_pipeline 2/`) is a full-stack application that:
1. Runs the same backend as `pipeline_next/` but under the `pipeline.*` Python namespace
2. Hosts the **React frontend** — the only frontend that connects to the API
3. Serves as the active development/testing environment before changes are promoted to `pipeline_next/`

The sandbox is the **working product** — it is not a toy or experiment. It is the fully functional application the user interacts with.

---

## Core Features

### Backend (pipeline/)
- Identical feature set to `pipeline_next/` — S1/S2/S3/S4 ingestion, composer, matching, try-on
- Entry point: `backend/app.py` → `pipeline.main:app`
- Port: **8011** (same as pipeline_next — only one runs at a time)
- All imports use `pipeline.*` namespace instead of `pipeline_next.*`

### Frontend (frontend/src/)
- **React 19** + **Vite 8** + **Tailwind CSS 4**
- Single-file monolith: `App.tsx` (~580 lines) handles all 3 views
- No state management library (no Redux/Zustand) — local `useState` only
- No router — uses `useState<View>` switching between `'ingest' | 'wardrobe' | 'studio'`
- Lucide React icons only — no component library
- API base URL: relative paths (proxied by Vite dev server to `http://127.0.0.1:8011`)

---

## User Flow

```
1. User opens http://127.0.0.1:5188 (Vite dev) or opens extension sidepanel
2. [CAPTURE VIEW]
   a. Click "Choose Image" → file input
   b. POST /api/upload/gemini-stage
      - If no people: direct Gemini cutout → auto-redirect to Wardrobe
      - If people: blurred image + SVG polygon overlay rendered
   c. Hover polygons highlight, click triggers:
      POST /api/select-person/segformer
   d. Frontend polls GET /api/job/{id} every 1400ms
   e. On "completed" → load wardrobe + show success card
3. [WARDROBE VIEW]
   - Grid of item cards with color swatches
   - Filter chips: all/hat/top/outerwear/bottom/shoes
   - Text search across tags/material/style
   - Delete button per item
4. [TRY ON (STUDIO) VIEW]
   - Canvas: 4 stacked absolute-position PNGs (hat/top/bottom/shoes)
   - Layer picker: horizontal scroll rows per category
   - Click thumbnail → activates that layer
```

---

## Backend Flow (request lifecycle)

```
Frontend → POST /api/upload/gemini-stage
  ↓ (backend)
storage_service.save_upload()
load_image() [AVIF → PIL fallback on Windows]
yolo_detector.detect_people()
  ↓
If people:
  create_job(status="queued", scene_type="group_photo")
  detect_group_photo(img_path, job_id)
    face_blurrer.blur_faces()
    yolo_detector.detect_people()
    upload_cache.set({img_path, people})
    update_job(status="requires_selection")
  Return {mode:"select_person", detected_items:[...]}
Else:
  _ingest_gemini_bytes() → direct crop + metadata
  Return {mode:"direct", id:..., item:...}
  ↓
Frontend → POST /api/select-person/segformer {job_id, x, y}
  ↓
find_clicked_person() → cv2.pointPolygonTest()
[BACKGROUND] ingest_selected_group_person_segformer()
  model_registry.get_segformer() → SegFormer-B2
  segformer_parser.parse_clothing_layers()
  For each garment layer:
    save_crop_rgba()
    extract_dominant_colors()
    siglip_tagger.extract_visual_features()
    gemini_client.analyze_garment()
    insert_wardrobe_item() → auto-runs align_item()
  update_job(status="completed")
  ↓
Frontend polls GET /api/job/{id} → gets "completed"
  refreshAll() → GET /api/wardrobe + GET /api/composer/all
```

---

## Frontend Flow

### `App.tsx` — State Variables

| State | Type | Purpose |
|-------|------|---------|
| `view` | `'ingest' \| 'wardrobe' \| 'studio'` | Active view tab |
| `uploading` | `boolean` | File upload in progress |
| `parsing` | `boolean` | Background job in progress |
| `error` | `string \| null` | Error message display |
| `uploadData` | `UploadResponse \| null` | Response from /upload/gemini-stage |
| `jobData` | `JobData \| null` | Latest job poll response |
| `hoveredPerson` | `number \| null` | Polygon hover state |
| `activePerson` | `number \| null` | Clicked/processing person |
| `wardrobe` | `WardrobeItem[]` | All wardrobe items |
| `search` | `string` | Text search query |
| `category` | filter category | Wardrobe filter |
| `composerItems` | `Record<ComposerCategory, ComposerItem[]>` | All aligned items per slot |
| `activeLayers` | `Record<ComposerCategory, ComposerItem \| null>` | Active layer per slot |

### Polling Logic

```typescript
// When jobData has a job_id and status is NOT terminal:
useEffect(() => {
  const timer = setInterval(async () => {
    const next = await fetch(`/api/job/${jobData.job_id}`).json();
    setJobData(next);
    if (next.status === 'completed') refreshAll();
    if (next.status === 'failed') setError(next.error);
  }, 1400);
  return () => clearInterval(timer);
}, [jobData?.job_id, jobData?.status]);
```

### SVG Person Overlay

```typescript
// SVG overlaid on the blurred photo with viewBox matching original dimensions
// Polygon points from YOLO detection polygon
// onMouseEnter/Leave → hover highlight
// onClick → calls /api/select-person/segformer with SVG coordinate transformation
const point = svgRef.current.createSVGPoint();
point.x = event.clientX; point.y = event.clientY;
const transformed = point.matrixTransform(svgRef.current.getScreenCTM()!.inverse());
// transformed.x, transformed.y are in original image pixel coordinates
```

---

## AI/ML Components

| Component | Implementation | Purpose |
|-----------|---------------|---------|
| YOLO11-seg | `ultralytics` lib | Person/garment detection + segmentation |
| SegFormer-B2 | HuggingFace `transformers` | 18-class clothing label segmentation |
| SCHP CE2P | Custom PyTorch | 20-class LIP human body parsing |
| GrabCut | OpenCV | Foreground/background boundary refinement |
| Gemini 1.5 Flash | REST API | Garment metadata analysis (multimodal) |
| Gemini 2.5 Flash | REST API | Image generation and cutout extraction |
| Haar Cascade | OpenCV | Face detection for blur + try-on |
| K-Means | OpenCV | Dominant color clustering |
| Heuristic tagger | Pure Python | "SigLIP" 256-d embedding (no neural net) |

---

## Storage

| Location | Content | Format |
|----------|---------|--------|
| `data/storage/uploads/` | Original uploaded images | PNG/JPEG |
| `data/storage/crops/` | RGBA garment cutouts | PNG (transparent) |
| `data/storage/aligned/` | 1024×1024 composer PNGs | PNG (transparent) |
| `data/storage/cutouts/` | S4 person RGBA cutouts | PNG (transparent) |
| `data/storage/avatars/` | User avatar photos | PNG |
| `data/storage/tryon/` | Try-on composites | PNG |
| `data/storage/gemini_cache/` | Gemini API response cache | JSON |
| `data/vector/embeddings.json` | Item ID → 256-d vector | JSON |
| `wardrobe.db` | SQLite database | SQLite3 |
| `data/models/segformer/` | SegFormer-B2 HuggingFace cache | safetensors |

---

## State Management

**No external state library.** All state is local `useState` in `App.tsx`.

Key state decisions:
- `composerItems`: per-category arrays fetched fresh on every `refreshAll()`
- `activeLayers`: picks first item in each category slot on initial load; persists user selections across refresh
- Job polling: uses `useEffect` with `setInterval`, cleaned up via effect return
- Cache: S2/S4 staged jobs use in-memory `upload_cache` (TTL 30 min) — **lost on server restart**

---

## Data Models (TypeScript)

```typescript
interface WardrobeItem {
  id: string;
  garment_type: string;
  fit?: string; material?: string; pattern?: string;
  subtype?: string; brand?: string; style?: string;
  colors: ColorProfile[];
  tags: string[];
  image_path: string;
  aligned_image_path?: string;
  composer_category?: ComposerCategory;
  scene_type?: string;
}

interface ComposerItem {
  id: string;
  category: ComposerCategory;
  aligned_url: string;          // 1024×1024 aligned PNG
  image_url?: string;           // original crop PNG
  name?: string; brand?: string; subtype?: string;
  colors: ColorProfile[];
}

interface DetectedPerson {
  id: number;
  confidence?: number;
  box?: number[];               // [x1, y1, x2, y2]
  polygon: number[][];          // [[x,y], ...]
}
```

---

## Critical Files (Sandbox)

| File | Purpose | Key Logic |
|------|---------|-----------|
| `backend/app.py` | Entry point | Imports `pipeline.main:app`, port 8011 |
| `backend/requirements.txt` | Python deps | fastapi, uvicorn, opencv, torch, ultralytics, transformers, pillow |
| `frontend/src/App.tsx` | Entire React UI | 3-view SPA, upload flow, wardrobe grid, composer studio |
| `frontend/src/MannequinStudio.tsx` | Studio extension | Additional 3D composer (if used) |
| `pipeline/main.py` | FastAPI backend | Same as pipeline_next/main.py |
| `pipeline/scenarios/group_photo.py` | Most complex flow | S4 person detection + 3 ingestion paths |
| `pipeline/composer/alignment.py` | Canvas layout | 1024×1024 slot geometry |
| `pipeline/analysis/gemini_client.py` | AI metadata | REST + offline rule engine |
| `frontend/package.json` | Frontend deps | react 19, typescript, vite 8, tailwindcss 4 |
