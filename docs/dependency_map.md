# Vestir — Dependency Map

## Backend Module Dependencies

### `pipeline_next/main.py`
- **Used By:** uvicorn launcher, `sandbox_vestir_new_pipeline 2/backend/app.py`
- **Depends On:** `config.settings`, `database/storage.init_db()`, `router.api_router`
- **Purpose:** FastAPI app factory, CORS setup, static file mount, startup hook

---

### `pipeline_next/router.py`
- **Used By:** `main.py`
- **Depends On:** All 9 API sub-routers
- **Purpose:** Aggregates upload, processing, selection, wardrobe, composer, matching, tryon, finish_fit, seed routers

---

### `pipeline_next/config.py` (settings)
- **Used By:** Every module in the system
- **Depends On:** `.env` file (optional), `os.environ`
- **Purpose:** Single source of truth for all paths, thresholds, API keys

---

## API Layer Dependencies

### `api/upload.py`
- **Depends On:**
  - `detectors/scene_classifier.SceneClassifier`
  - `detectors/yolo_detector.YoloDetector`
  - `scenarios/single_flat.process_single_flat_lay`
  - `scenarios/multi_flat.detect_multi_flat_lay`
  - `scenarios/single_worn.process_single_worn_outfit`
  - `scenarios/group_photo.detect_group_photo`
  - `composer/gemini_image.extract_cutout_rgba`
  - `analysis/gemini_client.gemini_client`
  - `analysis/oklch_scorer.extract_dominant_colors`
  - `composer/alignment.resolve_composer_category`
  - `services/storage_service.storage_service`
  - `database/storage.create_job, update_job, insert_wardrobe_item`
  - `vision/face_blur.blur_faces`

### `api/processing.py`
- **Depends On:**
  - `database/storage.get_job, update_job`
  - `scenarios/multi_flat.ingest_confirmed_multi_items`

### `api/selection.py`
- **Depends On:**
  - `scenarios/group_photo.find_clicked_person, ingest_selected_group_person, ingest_selected_group_person_gemini, ingest_selected_group_person_segformer`
  - `database/storage.get_job, update_job`

### `api/wardrobe.py`
- **Depends On:**
  - `database/storage.get_all_wardrobe_items, get_wardrobe_item, delete_wardrobe_item`
  - `analysis/oklch_scorer.score_color_harmony`
  - `services/vector_store.vector_store`
  - `composer/alignment.resolve_composer_category`

### `api/composer.py`
- **Depends On:**
  - `composer/alignment.aligned_path_for, aligned_relative_path, align_item, realign_all, resolve_composer_category`
  - `composer/seed.seed_closet, wipe_closet`
  - `database/storage.get_all_wardrobe_items, get_wardrobe_item, update_wardrobe_item_alignment`
  - `analysis/gemini_client.gemini_client`

### `api/matching.py`
- **Depends On:**
  - `services/matching.search_by_text, search_by_similarity, finish_fit, style_outfit`
  - `database/storage.get_all_wardrobe_items, get_wardrobe_item`

### `api/tryon.py`
- **Depends On:**
  - `composer/gemini_image.composite_tryon, _composite_offline, extract_cutout_rgba`
  - `composer/alignment.aligned_path_for, CATEGORY_LAYOUT`
  - `database/storage.get_wardrobe_item`
  - `services/storage_service.storage_service`

### `api/finish_fit.py`
- **Depends On:**
  - `services/matching.finish_fit`
  - `composer/alignment.aligned_path_for, aligned_relative_path, resolve_composer_category, align_item`
  - `database/storage.get_wardrobe_item, update_wardrobe_item_alignment`

---

## Scenario Dependencies

### `scenarios/single_flat.py`
- **Depends On:**
  - `detectors/yolo_detector`
  - `detectors/sam2_segmenter` (GrabCut)
  - `analysis/siglip_tagger`
  - `analysis/gemini_client`
  - `analysis/oklch_scorer`
  - `services/storage_service`
  - `services/vector_store`
  - `database/storage.insert_wardrobe_item`

### `scenarios/single_worn.py`
- **Depends On:**
  - `detectors/yolo_detector`
  - `detectors/face_blur`
  - `detectors/schp_parser` (wraps parsing/ SCHP modules)
  - `detectors/sam2_segmenter`
  - `analysis/siglip_tagger`
  - `analysis/gemini_client`
  - `analysis/oklch_scorer`
  - `services/storage_service`
  - `services/vector_store`
  - `database/storage.insert_wardrobe_item`

### `scenarios/multi_flat.py`
- **Depends On:**
  - `detectors/yolo_detector`
  - `services/cache` (in-memory job cache)
  - `analysis/hero_ranker`
  - `detectors/sam2_segmenter`
  - `analysis/siglip_tagger`
  - `analysis/gemini_client`
  - `analysis/oklch_scorer`
  - `services/storage_service`
  - `services/vector_store`
  - `database/storage`

### `scenarios/group_photo.py`
- **Depends On:**
  - `detectors/yolo_detector`
  - `detectors/face_blur`
  - `detectors/schp_parser`
  - `detectors/sam2_segmenter`
  - `analysis/siglip_tagger`
  - `analysis/gemini_client`
  - `analysis/oklch_scorer`
  - `services/storage_service`
  - `services/cache`
  - `services/vector_store`
  - `services/model_registry`
  - `database/storage`
  - `parsing/cutout_extractor`
  - `parsing/fine_parser`
  - `parsing/segformer_parser`
  - `parsing/occlusion_repair`
  - `composer/gemini_image`

---

## Detector Dependencies

### `detectors/yolo_detector.py`
- **Depends On:** `ultralytics.YOLO`, `config.settings`, `detectors/duplicate_filter`
- **Used By:** `scene_classifier`, `scenarios/*`

### `detectors/scene_classifier.py`
- **Depends On:** `detectors/face_blur`, `detectors/yolo_detector`
- **Used By:** `api/upload.py`

### `detectors/schp_parser.py`
- **Depends On:** `parsing/schp/*`, `parsing/semantic_mapper`, `parsing/garment_mask_builder`, `parsing/mask_cleanup`, `parsing/garment_refiner`
- **Used By:** `scenarios/single_worn`, `scenarios/group_photo`

### `detectors/sam2_segmenter.py`
- **Depends On:** `cv2` (GrabCut), `config.settings`
- **Used By:** `scenarios/single_flat`, `scenarios/single_worn`
- **Note:** Named "SAM2SegmenterFallback" but implements GrabCut, not SAM2

### `detectors/face_blur.py`
- **Depends On:** `cv2` (Haar cascade)
- **Used By:** `scenarios/single_worn`, `scenarios/group_photo`, `api/upload`, `detectors/scene_classifier`

### `detectors/duplicate_filter.py`
- **Depends On:** `numpy`
- **Used By:** `detectors/yolo_detector`

---

## Parsing Dependencies

### `parsing/schp/inference.py`
- **Depends On:** `torch`, `PIL`, `parsing/schp/model_loader`, `parsing/schp/preprocess`, `parsing/schp/postprocess`
- **Used By:** `detectors/schp_parser`

### `parsing/schp/model_loader.py`
- **Depends On:** `torch`, SCHP CE2P model weights in `data/storage/checkpoints/`
- **Used By:** `parsing/schp/inference`

### `parsing/semantic_mapper.py`
- **Depends On:** LIP label constants from `parsing/schp/labels`
- **Used By:** `detectors/schp_parser`, `parsing/fine_parser`

### `parsing/fine_parser.py`
- **Depends On:** `parsing/schp/inference`, `parsing/semantic_mapper`, `parsing/cutout_extractor`
- **Used By:** `scenarios/group_photo.ingest_selected_group_person`

### `parsing/segformer_parser.py`
- **Depends On:** `services/model_registry` (SegFormer-B2 from HuggingFace), `parsing/cutout_extractor`
- **Used By:** `scenarios/group_photo.ingest_selected_group_person_segformer`

### `parsing/cutout_extractor.py`
- **Depends On:** `detectors/sam2_segmenter` (GrabCut), `services/storage_service`
- **Used By:** `scenarios/group_photo`

---

## Analysis Dependencies

### `analysis/gemini_client.py`
- **Depends On:** `urllib.request` (Gemini REST API), `config.settings`
- **Used By:** `scenarios/*`, `api/upload`, `api/wardrobe`, `api/composer`, `services/matching`
- **Note:** Has complete offline fallback — no hard dependency on Gemini

### `analysis/oklch_scorer.py`
- **Depends On:** `cv2` (K-Means), `numpy`, `math`
- **Used By:** `scenarios/*`, `api/wardrobe`, `services/matching`

### `analysis/siglip_tagger.py`
- **Depends On:** `cv2`, `numpy`, `analysis/oklch_scorer`
- **Used By:** `scenarios/*`
- **Note:** Despite the name, this is purely heuristic — no SigLIP neural network

### `analysis/hero_ranker.py`
- **Depends On:** `cv2`, `numpy`
- **Used By:** `scenarios/multi_flat`

---

## Composer Dependencies

### `composer/alignment.py`
- **Depends On:** `PIL.Image`, `cv2`, `numpy`, `config.settings`
- **Used By:** `api/composer`, `database/storage.insert_wardrobe_item` (inline call), `api/finish_fit`

### `composer/gemini_image.py`
- **Depends On:** `urllib.request` (Gemini REST API), `config.settings`
- **Used By:** `api/upload`, `api/tryon`, `scenarios/group_photo`, `composer/seed`

### `composer/seed.py`
- **Depends On:** `composer/gemini_image`, `api/upload._ingest_gemini_bytes`, `database/storage`
- **Used By:** `api/composer`

---

## Service Dependencies

### `services/storage_service.py`
- **Depends On:** `cv2`, `PIL` (AVIF fallback), `config.settings`
- **Used By:** Nearly all modules for file I/O

### `services/model_registry.py`
- **Depends On:** `transformers` (HuggingFace, lazy import), `config.settings`
- **Used By:** `scenarios/group_photo`, `parsing/segformer_parser`

### `services/vector_store.py`
- **Depends On:** `numpy`, `json`, `config.settings`
- **Used By:** `scenarios/*`, `api/wardrobe`, `services/matching`

### `services/cache.py`
- **Depends On:** `time` (TTL logic)
- **Used By:** `scenarios/group_photo`, `scenarios/multi_flat`

### `services/matching.py`
- **Depends On:** `analysis/oklch_scorer`, `services/vector_store`, `database/storage`, `config.settings`
- **Used By:** `api/matching`, `api/finish_fit`

---

## Database Dependencies

### `database/storage.py`
- **Depends On:** `sqlite3`, `database/models`, `config.settings`
- **Used By:** All API route handlers, all scenario modules, `composer/alignment`, `services/matching`

---

## Frontend → Backend API Call Map

```
App.tsx
  ├── GET  /api/wardrobe          ← loadWardrobe()
  ├── GET  /api/composer/all      ← loadComposer()
  ├── POST /api/upload/gemini-stage  ← handleUpload()
  ├── GET  /api/job/{id}          ← polling interval (1400ms)
  ├── POST /api/select-person/segformer  ← parsePersonAtClick()
  └── DELETE /api/wardrobe/{id}   ← deleteItem()

Chrome Extension (sidepanel.js)
  ├── GET  /health
  ├── GET  /api/wardrobe
  ├── POST /api/matching/search/text
  ├── POST /api/tryon/composite
  └── GET  /api/matching/finish-fit/{id}
```

---

## Component Hierarchy Diagram

```mermaid
graph TD
    subgraph "HTTP Layer"
        UP[api/upload.py]
        PR[api/processing.py]
        SE[api/selection.py]
        WR[api/wardrobe.py]
        CO[api/composer.py]
        MA[api/matching.py]
        TR[api/tryon.py]
        FF[api/finish_fit.py]
    end

    subgraph "Scenarios"
        S1[single_flat.py]
        S2[multi_flat.py]
        S3[single_worn.py]
        S4[group_photo.py]
    end

    subgraph "Detectors"
        YD[yolo_detector]
        SC[scene_classifier]
        SP[schp_parser]
        SAM[sam2_segmenter]
        FB[face_blur]
    end

    subgraph "Parsing"
        FP[fine_parser]
        SF[segformer_parser]
        CE[cutout_extractor]
        SM[semantic_mapper]
    end

    subgraph "Analysis"
        GC[gemini_client]
        OK[oklch_scorer]
        ST[siglip_tagger]
        HR[hero_ranker]
    end

    subgraph "Composer"
        AL[alignment]
        GI[gemini_image]
        SE2[seed]
    end

    subgraph "Services"
        SS[storage_service]
        MR[model_registry]
        VS[vector_store]
        CA[cache]
        MT[matching]
    end

    subgraph "Database"
        DB[(wardrobe.db)]
        VD[(embeddings.json)]
    end

    UP --> SC
    UP --> S1
    UP --> S2
    UP --> S3
    UP --> S4
    UP --> GI

    PR --> S2
    SE --> S4

    S1 --> YD
    S1 --> SAM
    S1 --> OK
    S1 --> ST
    S1 --> GC

    S2 --> YD
    S2 --> HR
    S2 --> CA

    S3 --> YD
    S3 --> FB
    S3 --> SP
    S3 --> SAM

    S4 --> YD
    S4 --> FB
    S4 --> SP
    S4 --> FP
    S4 --> SF
    S4 --> CE
    S4 --> GI
    S4 --> CA
    S4 --> MR

    SP --> SM

    SF --> MR

    S1 --> DB
    S2 --> DB
    S3 --> DB
    S4 --> DB

    S1 --> VD
    S2 --> VD
    S3 --> VD
    S4 --> VD

    CO --> AL
    TR --> GI
    MA --> MT
    WR --> OK
    WR --> VS

    AL --> DB
    MT --> VS
    MT --> OK
    MT --> DB
```
