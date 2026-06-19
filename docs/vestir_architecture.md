# Vestir Architecture

## Product Goal

Vestir is an **AI-powered wardrobe digitization and outfit composition system**. The product goal is:

> "Take a photo of clothing (flat, worn, group) → automatically extract each garment as a transparent RGBA cutout → enrich with fashion metadata → build a searchable digital closet → compose outfits on a virtual canvas → suggest styling combinations."

The system operates **fully offline** (no Gemini API key required) and degrades gracefully at every step.

---

## User Journey

```
1. User has physical clothing
     ↓
2. Photograph it in one of four ways:
   - Flat lay single garment (S1)
   - Multiple flat lay garments (S2)
   - Person wearing outfit (S3)
   - Group photo with multiple people (S4)
     ↓
3. Upload via React UI or Chrome Extension sidepanel
     ↓
4. Vestir auto-classifies the scene and routes to the right pipeline
     ↓
5. AI extracts garment(s) as transparent PNGs
     ↓
6. Gemini (or offline rule engine) analyzes: type, material, brand, style, etc.
     ↓
7. Garments saved to digital wardrobe (SQLite + vector index)
     ↓
8. User can:
   - Browse wardrobe with filters/search
   - Compose outfits in the layered studio (hat/top/bottom/shoes)
   - Get AI styling suggestions (Gemini or offline)
   - "Finish My Fit" — find complementary items
   - Try-on compositing (place garment on user photo)
   - Search wardrobe via text or visual similarity
```

---

## Upload Pipeline

See `docs/pipeline_inventory.md` for full per-scenario flows.

**Entry point:** `pipeline_next/api/upload.py`

**Scene classification logic:**
```
persons > 1  → group_photo (S4)
persons == 1 → single_person (S3)
persons == 0 and garments > 1 → flat_multi (S2)
else          → flat_single (S1)
```

**Key design decision:** S1 and S3 run as FastAPI `BackgroundTasks` (async, non-blocking). S2 and S4 have a two-stage flow: synchronous detection returns immediately to the UI, then a user interaction triggers the background ingestion.

---

## Wardrobe Management

**Storage:** SQLite (`wardrobe.db`) with two tables:

**`wardrobe_items`** — main item store:
```sql
id TEXT PRIMARY KEY,
garment_type TEXT,     -- top | bottom | shoes | outerwear | accessory | dress
fit TEXT,              -- slim | regular | relaxed | oversized
material TEXT,         -- cotton | denim | leather | wool | knit | nylon | linen
construction TEXT,     -- knit | woven | canvas | jersey
pattern TEXT,          -- solid | striped | checkered | graphic | textured
subtype TEXT,          -- t-shirt | hoodie | jeans | sneakers | cap | etc.
brand TEXT,            -- Uniqlo | Carhartt WIP | etc.
style TEXT,            -- minimalist | streetwear | gorpcore | etc.
occasion TEXT,         -- daily | formal | outdoor | nightout | sports
season TEXT,           -- all-season | summer | winter | spring/autumn
archetype TEXT,        -- minimalist | utilitarian | classic | skater
layering_role TEXT,    -- base | mid | outer | standalone
pairing_suggestions TEXT, -- JSON array
colors TEXT,           -- JSON [{rgb, weight, oklch}]
tags TEXT,             -- JSON string array
image_path TEXT,       -- relative: data/storage/crops/...
aligned_image_path TEXT, -- relative: data/storage/aligned/...
composer_category TEXT, -- hat | top | bottom | shoes
scene_type TEXT        -- how it was ingested
```

**`jobs`** — processing job tracker:
```sql
job_id TEXT PRIMARY KEY,
status TEXT, -- queued → processing → requires_confirmation/selection → completed/failed
scene_type TEXT,
original_image_path TEXT,
detected_items TEXT, -- JSON (S2: detection list, S4: person list)
result TEXT,         -- JSON ingested items
error TEXT
```

**Vector store:** `data/vector/embeddings.json` — flat dictionary `{item_id: [256 floats]}`. Cosine similarity implemented in pure NumPy.

---

## Composer Logic

The **Outfit Composer** is Vestir's signature feature: stack garment cutouts without a mannequin.

**Principle:** Every garment gets aligned to a shared 1024×1024 transparent canvas so the frontend can layer four images (hat/top/bottom/shoes) with simple CSS `position: absolute`.

**Category slot layout:**
```
Canvas (1024×1024)
  y=45,  h=145px → HAT    (cap, beanie, bucket hat)
  y=185, h=315px → TOP    (shirts, hoodies, jackets, outerwear)
  y=430, h=390px → BOTTOM (pants, jeans, shorts, skirts)  [min_width=300px]
  y=805, h=145px → SHOES  (sneakers, boots, loafers)
```

**Alignment algorithm:**
1. Trim stray alpha islands (connected components, keep largest 1-2)
2. Find tight alpha bounding box
3. Compute scale: anchor by height to fit slot, cap perpendicular axis
4. Special case: if bottom garment too narrow, widen to 300px min
5. Paste centered horizontally at slot Y

**Composer category resolution:**
```python
"top" → "top"
"outerwear" → "top"  (outerwear shares top slot)
"bottom" → "bottom"
"shoes" → "shoes"
"accessory" + subtype contains (cap/hat/beanie/headwear/bucket) → "hat"
other → None (not composable, e.g. bags)
```

---

## Try-On Logic

Three modes, all using Gemini image generation as primary:

1. **Wardrobe composite** (`/api/tryon/composite`): Aligned garment PNG + user photo → Gemini compositing
2. **E-commerce try-on** (`/api/tryon/ecommerce`): Product image → Gemini cutout → user photo → Gemini composite → face identity preservation
3. **Offline fallback** (`_composite_offline`): Scale garment to ~60% of user photo size, center vertically, alpha-blend

**Identity preservation:** Haar cascade detects face in user photo and blends it onto the composite result (for e-commerce mode).

---

## Backend Services

| Service | File | Description |
|---------|------|-------------|
| StorageService | `services/storage_service.py` | All file I/O, AVIF→PIL fallback, path management |
| ModelRegistry | `services/model_registry.py` | Lazy singleton for SegFormer-B2, repairs Windows/OneDrive HF cache |
| UploadCache | `services/cache.py` | In-memory TTL dict for S2/S4 staged jobs |
| VectorStore | `services/vector_store.py` | JSON-backed cosine similarity index |
| Matching | `services/matching.py` | Text search, hybrid similarity, finish-fit, style-outfit |
| SeedData | `services/seed_data.py` | Static garment definitions for offline seeding |
| PlaceholderGenerator | `services/placeholder_generator.py` | Generates placeholder images for missing crops |

---

## Frontend Components

The frontend lives entirely in `sandbox_vestir_new_pipeline 2/frontend/src/`.

| File | Purpose | Notes |
|------|---------|-------|
| `App.tsx` | Monolithic main component | 3-view SPA (Ingest/Wardrobe/Studio), ~580 lines |
| `MannequinStudio.tsx` | Extended studio view | Additional outfit composition UI |
| `main.tsx` | React entry point | Renders `<App />` into `#root` |
| `components/ErrorBoundary.tsx` | Error boundary | Catches render errors |
| `components/SafeImage.tsx` | Image with fallback | Handles broken image URLs |
| `pages/Extensions.tsx` | Extension info page | Chrome extension download/info |

**No routing library** — view switching is `useState<'ingest' | 'wardrobe' | 'studio'>`.

**No state management library** — all state in `App.tsx` local `useState`.

**CSS approach:** Tailwind CSS 4 utility classes + custom CSS (likely in index.css).

---

## Database Models

See `pipeline_next/database/models.py` for the canonical SQL schema.

**JSON serialization:** `colors`, `tags`, `pairing_suggestions` are stored as JSON strings in SQLite text columns. All read helpers deserialize them (`json.loads`). 

**Migrations:** `MIGRATION_COLUMNS` list in `models.py` drives idempotent `ALTER TABLE` migrations on startup.

---

## Critical Files (Vestir)

| Rank | File | Purpose | Why Important |
|------|------|---------|---------------|
| 1 | `pipeline_next/main.py` | FastAPI entry | App bootstrap, CORS, static mount, DB init |
| 2 | `pipeline_next/config.py` | All settings | Single source of truth for all paths/keys/thresholds |
| 3 | `pipeline_next/router.py` | Route registry | Shows all available API routes at a glance |
| 4 | `pipeline_next/database/storage.py` | DB CRUD | Every data read/write in the system |
| 5 | `pipeline_next/scenarios/group_photo.py` | S4 flow | Most complex pipeline, 3 ingestion paths |
| 6 | `pipeline_next/scenarios/single_flat.py` | S1 flow | Core/simplest ingestion pattern |
| 7 | `pipeline_next/scenarios/single_worn.py` | S3 flow | Worn outfit multi-layer ingestion |
| 8 | `pipeline_next/detectors/scene_classifier.py` | Scene routing | All upload paths start here |
| 9 | `pipeline_next/analysis/gemini_client.py` | AI metadata | With full offline fallback rule engine |
| 10 | `pipeline_next/composer/alignment.py` | Canvas layout | Core composer geometry |
| 11 | `pipeline_next/services/storage_service.py` | File I/O | All file reads/writes go through here |
| 12 | `pipeline_next/services/model_registry.py` | Model lifecycle | SegFormer lazy loading with Windows OneDrive fix |
| 13 | `pipeline_next/detectors/yolo_detector.py` | Person/garment detection | YOLO + CV fallback |
| 14 | `pipeline_next/parsing/segformer_parser.py` | SegFormer parsing | Best clothing label model |
| 15 | `sandbox_vestir_new_pipeline 2/frontend/src/App.tsx` | React UI | Entire frontend in one file |
