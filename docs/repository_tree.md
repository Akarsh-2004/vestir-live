# Vestir — Repository Tree

## Root Structure

```
vestir_final/
├── pipeline_next/              ← PRIMARY BACKEND (FastAPI, Python, pipeline_next.* namespace)
├── sandbox_vestir_new_pipeline 2/  ← SANDBOX + FRONTEND (pipeline.* namespace + React UI)
├── vestir/                     ← LEGACY PROTOTYPES (vestir-prototype, fitted-wardrobe, YOLOv3 experiment)
├── chrome-extension/           ← BROWSER EXTENSION (Manifest v3, sidepanel, try-on, wardrobe browse)
├── data/                       ← SHARED RUNTIME DATA (models, storage, vectors)
├── docs/                       ← THIS DOCUMENTATION FOLDER
├── AGENTS.md                   ← AI agent instructions
├── ARCHITECTURE.md             ← System architecture overview
├── CONTEXT.md                  ← Project context & terminology
├── CONVENTIONS.md              ← Code style conventions
├── DECISIONS.md                ← Architectural decision log
├── DOMAIN_KNOWLEDGE.md         ← Fashion domain knowledge reference
├── PROJECT_STRUCTURE.md        ← High-level structure overview
├── README_AI.md                ← AI agent quickstart
├── ROADMAP.md                  ← Feature roadmap
├── TASKS.md                    ← Known technical debt & priorities
├── wardrobe.db                 ← SQLite database (runtime)
├── yolo11s-seg.pt              ← YOLO11-seg model weights (runtime)
├── start.ps1 / start.sh / start.bat  ← Unified launcher scripts
├── extract.py                  ← Standalone garment extraction utility
├── seed.py                     ← Standalone wardrobe seeder
└── .gitignore
```

---

## pipeline_next/ — Primary Backend

```
pipeline_next/
├── config.py           ← All settings with defaults; reads .env file
├── main.py             ← FastAPI app entry point, CORS, static files, startup hook
├── router.py           ← Aggregates all sub-routers into api_router
│
├── api/                ← HTTP endpoints (thin layer, delegates to scenarios/services)
│   ├── upload.py       ← POST /api/upload, /upload/bulk, /upload/gemini, /upload/gemini-stage
│   ├── processing.py   ← GET /api/job/{id}, POST /confirm-items, GET /jobs
│   ├── selection.py    ← POST /select-person, /select-person/gemini, /select-person/segformer
│   ├── wardrobe.py     ← GET/DELETE /api/wardrobe, harmony, similar, auto-style
│   ├── composer.py     ← GET/POST /api/composer/*, seed, wipe, generate-style
│   ├── matching.py     ← POST /api/matching/search/text, /similar; GET /finish-fit, /complements
│   ├── tryon.py        ← POST /api/tryon/avatar, /ecommerce, /composite
│   ├── finish_fit.py   ← GET/POST /api/finish-fit/*
│   └── seed.py         ← POST /api/seed (standalone seed trigger)
│
├── analysis/           ← ML analysis modules
│   ├── gemini_client.py    ← Gemini 1.5 Flash REST calls + offline rule engine fallback
│   ├── oklch_scorer.py     ← K-Means OKLCH color extraction + harmony scoring
│   ├── siglip_tagger.py    ← Heuristic 256-d embedding + visual tag extraction (no neural net)
│   └── hero_ranker.py      ← Salience-based hero image selection for S2 multi flat lay
│
├── composer/           ← Outfit composition and canvas alignment
│   ├── alignment.py    ← 1024×1024 canvas alignment per category (hat/top/bottom/shoes)
│   ├── gemini_image.py ← Gemini image generation, cutout extraction, try-on compositing
│   ├── seed.py         ← Gemini-curated starter closet seed + wipe operations
│   └── __init__.py
│
├── database/           ← SQLite persistence
│   ├── models.py       ← CREATE TABLE SQL, MIGRATION_COLUMNS schema
│   ├── storage.py      ← All CRUD operations (jobs, wardrobe_items)
│   └── migrate_wardrobe_schema.py  ← One-off migration runner
│
├── detectors/          ← Computer vision detection modules
│   ├── yolo_detector.py    ← YOLO11-seg person + flat lay garment detection
│   ├── scene_classifier.py ← S1-S4 routing logic (counts people/garments)
│   ├── schp_parser.py      ← SCHP CE2P human body parsing wrapper
│   ├── sam2_segmenter.py   ← GrabCut boundary refinement (named SAM2Segmenter but is GrabCut)
│   ├── face_blur.py        ← Haar cascade face detection + Gaussian blur
│   └── duplicate_filter.py ← IoU-based duplicate suppression
│
├── extraction/         ← Fine-grained garment extraction helpers
│   ├── canonicalize.py     ← Canonical garment normalization utilities
│   ├── cleanup.py          ← Mask cleanup helpers
│   ├── fine_parser/
│   │   └── fine_parser.py  ← Fine-grained parsing (alternate implementation)
│   └── segformer/
│       └── segformer_parser.py ← SegFormer-B2 garment parser (alternate implementation)
│
├── parsing/            ← Semantic parsing pipeline
│   ├── schp/
│   │   ├── inference.py    ← CE2P ResNet-101 inference runner
│   │   ├── labels.py       ← LIP 20-class label definitions
│   │   ├── model_loader.py ← SCHP checkpoint loader
│   │   ├── preprocess.py   ← Image normalization for SCHP
│   │   └── postprocess.py  ← Logit-to-mask post-processing
│   ├── semantic_mapper.py  ← LIP → Vestir category mapping
│   ├── garment_mask_builder.py ← Builds binary garment masks per category
│   ├── garment_refiner.py  ← GrabCut boundary refinement
│   ├── mask_cleanup.py     ← Morphological mask cleanup
│   ├── occlusion_repair.py ← Inpaints occluded garment regions
│   ├── fine_parser.py      ← 8-stage granular human parsing (used by S4)
│   ├── segformer_parser.py ← SegFormer-B2 clothing label parser (used by S4)
│   ├── cutout_extractor.py ← Person RGBA cutout from polygon
│   ├── grabcut_cutout.py   ← GrabCut fallback for cutout extraction
│   └── segformer_cutout.py ← SegFormer-based cutout extraction
│
├── scenarios/          ← Per-scenario ingestion flows (business logic)
│   ├── single_flat.py  ← S1: Single flat lay garment ingestion
│   ├── multi_flat.py   ← S2: Multiple flat lay detection + user confirmation
│   ├── single_worn.py  ← S3: Single worn outfit → multi-garment ingestion
│   └── group_photo.py  ← S4: Group photo → person selection → clothing ingestion
│
├── services/           ← Infrastructure services
│   ├── storage_service.py      ← File I/O, image loading (AVIF fallback), path management
│   ├── model_registry.py       ← Lazy-load singleton for SegFormer-B2 + accessories model
│   ├── cache.py                ← In-memory TTL cache (S2/S4 staged jobs)
│   ├── vector_store.py         ← JSON-backed cosine similarity vector index
│   ├── matching.py             ← Text search, similarity search, finish-fit, style-outfit
│   ├── seed_data.py            ← Static seed data definitions
│   └── placeholder_generator.py ← Placeholder image generation for missing crops
│
└── vision/
    └── face_blur.py    ← Standalone face blur (duplicate of detectors/face_blur.py)
```

---

## sandbox_vestir_new_pipeline 2/ — Sandbox + Frontend

```
sandbox_vestir_new_pipeline 2/
├── backend/
│   ├── app.py          ← Entry point: imports pipeline.main:app, runs uvicorn on port 8011
│   └── requirements.txt ← Python dependencies list
│
├── pipeline/           ← MIRROR of pipeline_next/ with pipeline.* namespace
│   ├── (identical structure to pipeline_next/ — see above)
│   └── (all imports use `pipeline.*` instead of `pipeline_next.*`)
│
├── frontend/           ← React 19 + Vite 8 + Tailwind 4 UI
│   ├── package.json
│   ├── index.html
│   ├── src/
│   │   ├── main.tsx            ← React app entry point
│   │   ├── App.tsx             ← Monolithic main component (Ingest/Wardrobe/Studio views)
│   │   ├── MannequinStudio.tsx ← Outfit Studio (layered PNG composer)
│   │   ├── components/
│   │   │   ├── ErrorBoundary.tsx ← React error boundary wrapper
│   │   │   └── SafeImage.tsx     ← Image component with error handling
│   │   └── pages/
│   │       └── Extensions.tsx  ← Chrome extension info page
│   ├── public/
│   │   ├── favicon.svg
│   │   └── icons.svg
│   └── dist/               ← Built frontend assets
│
└── data/               ← Sandbox-local data mirror (models, storage, vectors)
    ├── models/
    ├── storage/
    └── vector/
```

---

## vestir/ — Legacy Prototypes

```
vestir/
├── vestir-prototype/           ← Early Node.js + Express 5 prototype
│   ├── server/                 ← Express backend (routes, uploads, DB)
│   ├── src/                    ← React frontend (Zustand state, Zod validation)
│   ├── embedding-sidecar/      ← Python embedding microservice
│   ├── tryon-sidecar/          ← Python virtual try-on microservice (stub)
│   └── vision-sidecar/         ← Python vision processing microservice
│
├── fitted-wardrobe/            ← 3D wardrobe viewer (Three.js / React Three Fiber)
│   ├── src/                    ← 3D scene components
│   ├── head/                   ← 3D hat models (.zip + extracted)
│   ├── jnco-twin-cannon-baggy-jeans/  ← 3D jeans model assets
│   ├── oversized-t-shirt/      ← 3D t-shirt model assets
│   └── shoes/                  ← 3D shoe model assets
│
├── Clothing-detection-and-attribute-identification-using-YoloV3-and-DeepFashion/
│   ← Research/experiment: YOLOv3 + DeepFashion dataset clothing detection
│   ├── detect.py / train.py / test.py
│   ├── models.py
│   ├── config/                 ← YOLO config files
│   └── utils/                  ← Dataset, augmentation, parsing utilities
│
├── fashion-object-detection-yolov8.ipynb  ← Jupyter notebook: YOLOv8 experiment
└── docs/
    └── EXTENDED_FEATURES_ASSESSMENT.txt
```

---

## chrome-extension/ — Browser Extension

```
chrome-extension/
├── manifest.json       ← Manifest v3, permissions: storage/activeTab/sidePanel/scripting
├── background/
│   └── background.js   ← Service worker: context menus, side panel open
├── content/
│   ├── content.js      ← DOM injection for product image detection on e-commerce sites
│   └── content.css     ← Content script styles
├── popup/
│   ├── popup.html      ← Extension popup UI
│   └── popup.js        ← Popup controller
├── sidepanel/
│   ├── sidepanel.html  ← Full sidepanel UI (tabs: Try-On, Wardrobe, Finish My Fit)
│   ├── sidepanel.js    ← Sidepanel controller (connects to backend at 127.0.0.1:8011)
│   └── sidepanel.css
└── icons/
    ├── icon16.png
    ├── icon48.png
    └── icon128.png
```

---

## data/ — Shared Runtime Data

```
data/
├── models/
│   └── segformer/      ← HuggingFace SegFormer-B2 cache (mattmdjaga/segformer_b2_clothes)
├── storage/
│   ├── uploads/        ← Original uploaded images
│   ├── crops/          ← Transparent RGBA garment cutouts (.png)
│   ├── aligned/        ← 1024×1024 composer-aligned PNGs per item
│   ├── cutouts/        ← Temporary S4 person RGBA cutouts
│   ├── avatars/        ← User avatar photos for try-on
│   ├── tryon/          ← Try-on composite result images
│   ├── checkpoints/    ← SCHP CE2P model weights
│   ├── cascades/       ← Haar cascade XML files
│   ├── gemini_cache/   ← Cached Gemini API responses
│   └── debug/          ← Debug visualization exports
└── vector/
    └── embeddings.json ← Vector similarity index (item_id → 256-d float list)
```

---

## Key Root Files

| File | Purpose |
|------|---------|
| `wardrobe.db` | SQLite database with `wardrobe_items` and `jobs` tables |
| `yolo11s-seg.pt` | YOLO11-seg model weights (auto-downloaded if missing) |
| `start.ps1` | Windows PowerShell launcher: starts uvicorn + npm dev |
| `start.sh` | Unix launcher equivalent |
| `start.bat` | Windows batch file launcher |
| `extract.py` | Standalone Gemini-based garment extraction script |
| `seed.py` | Standalone wardrobe seed script |
| `context.md` | Detailed project context (superseded by newer docs) |
| `ARCHITECTURE.md` | System architecture with Mermaid diagrams |
| `DECISIONS.md` | Architectural decision log |
| `TASKS.md` | Technical debt and priorities |
| `CONVENTIONS.md` | Code conventions |
| `DOMAIN_KNOWLEDGE.md` | Fashion terminology and knowledge |
| `ROADMAP.md` | Feature roadmap |
