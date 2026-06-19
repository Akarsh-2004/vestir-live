# Sandbox Pipeline Flow

## System Context

```mermaid
graph TB
    USER[👤 User Browser<br/>http://127.0.0.1:5188]
    EXT[🔌 Chrome Extension<br/>sidepanel.js]
    BACK[🖥️ FastAPI Backend<br/>http://127.0.0.1:8011]
    DB[(🗄️ wardrobe.db)]
    VDB[(📊 embeddings.json)]
    FS[(📁 data/storage/)]
    GEMINI[☁️ Google Gemini API]
    HF[☁️ HuggingFace Hub]

    USER -->|REST API calls| BACK
    EXT -->|REST API calls| BACK
    BACK --> DB
    BACK --> VDB
    BACK --> FS
    BACK -->|optional| GEMINI
    BACK -->|model download| HF
```

---

## Upload & Scene Classification Flow

```mermaid
sequenceDiagram
    participant FE as Frontend (App.tsx)
    participant API as FastAPI /api/upload/gemini-stage
    participant YOLO as YoloDetector
    participant BLUR as FaceBlur
    participant FS as FileSystem
    participant DB as SQLite
    participant CACHE as UploadCache

    FE->>API: POST /api/upload/gemini-stage {file}
    API->>FS: save_upload(bytes) → uploads/uuid.png
    API->>FS: load_image() → BGR numpy
    API->>YOLO: detect_people(img)
    YOLO-->>API: [{box, polygon, confidence}]

    alt People detected (group photo)
        API->>DB: create_job(status=queued, scene_type=group_photo)
        API->>BLUR: blur_faces(img)
        BLUR-->>API: blurred_img
        API->>FS: save blurred display image
        API->>YOLO: detect_people(original_img)
        YOLO-->>API: persons list
        API->>CACHE: set(group_job_{id}, {img_path, people})
        API->>DB: update_job(requires_selection, detected_items=people)
        API-->>FE: {mode:select_person, job_id, detected_items, image_url}
    else No people (flat lay / direct)
        API->>GEMINI: extract_cutout_rgba(file_bytes)
        GEMINI-->>API: rgba_bytes, {source_model, cached}
        API->>FS: save crop PNG
        API->>GEMINI: analyze_garment(tags, colors, image_bytes)
        GEMINI-->>API: {garment_type, fit, material, ...}
        API->>DB: insert_wardrobe_item()
        API-->>FE: {mode:direct, id, item, crop_url}
    end
```

---

## S4 Group Photo Complete Flow

```mermaid
sequenceDiagram
    participant FE as Frontend
    participant SEL as /api/select-person/segformer
    participant GRP as group_photo.py
    participant MR as ModelRegistry
    participant SF as SegFormerParser
    participant GEM as GeminiClient
    participant VS as VectorStore
    participant DB as SQLite

    FE->>SEL: POST {job_id, x, y}
    SEL->>GRP: find_clicked_person(job_id, x, y)
    GRP->>GRP: cv2.pointPolygonTest() for each cached person
    GRP-->>SEL: person_index

    SEL-->>FE: {matched:true, person_index, status:processing}

    Note over SEL,GRP: Background Task Starts

    SEL->>GRP: ingest_selected_group_person_segformer(job_id, idx)
    GRP->>MR: get_segformer()
    
    alt SegFormer loaded
        MR-->>GRP: (processor, model)
        GRP->>SF: parse_clothing_layers(blurred_img, person_mask, box)
        SF->>SF: occlusion_repair.build_blocked_mask()
        SF->>SF: Run SegFormer inference
        SF->>SF: Upsample logits → label map
        SF->>SF: Extract per-label masks
        SF-->>GRP: {parts:[{label, rgba_crop_path, confidence}]}
    else SegFormer not loaded
        MR-->>GRP: None
        GRP->>GRP: fallback to ingest_selected_group_person()
    end

    loop For each ingestible garment part
        GRP->>GRP: load RGBA crop
        GRP->>GRP: extract_dominant_colors() → OKLCH
        GRP->>GRP: siglip_tagger.extract_visual_features() → tags + embedding
        GRP->>GEM: analyze_garment(tags, colors, aspect_ratio, image_bytes)
        GEM-->>GRP: {garment_type, fit, material, brand, style, ...}
        GRP->>VS: add_item(item_id, embedding)
        GRP->>DB: insert_wardrobe_item(item_id, data)
        GRP->>GRP: align_item() → 1024×1024 PNG
        GRP->>DB: update_wardrobe_item_alignment()
    end

    GRP->>DB: update_job(completed, result=[{cutout, parsed_parts, ingested_ids}])

    FE->>FE: polling GET /api/job/{id} every 1400ms
    FE->>FE: on "completed" → refreshAll()
    FE->>FE: GET /api/wardrobe → update wardrobe grid
    FE->>FE: GET /api/composer/all → update studio layers
```

---

## Garment Ingestion Detail (Common to S1/S3/S4)

```mermaid
graph TD
    RGBA[RGBA Garment Crop<br/>transparent PNG] --> OKL

    subgraph "Color Analysis"
        OKL[oklch_scorer.extract_dominant_colors<br/>K-Means → 3 clusters] --> COLORS[colors: rgb, weight, oklch]
    end

    subgraph "Visual Tagging"
        SIG[siglip_tagger.extract_visual_features]
        SIG --> T1[Color name<br/>nearest in 13-color map]
        SIG --> T2[Shape tags<br/>slim-fit / relaxed-fit / regular-fit]
        SIG --> T3[Texture tags<br/>solid / patterned]
        SIG --> T4[Style tags<br/>classic / bold]
        SIG --> EMB[256-d embedding<br/>12×12 thumb + color features]
    end

    subgraph "Metadata Analysis"
        GEM[gemini_client.analyze_garment]
        GEM --> GAPI[Gemini 1.5 Flash<br/>multimodal REST call]
        GAPI --> |fail| OFFLINE[Offline Rule Engine<br/>aspect_ratio + layer_hint rules]
        GEM --> META[garment_type, fit, material,<br/>construction, pattern, subtype,<br/>brand, style, occasion, season,<br/>archetype, layering_role,<br/>pairing_suggestions]
    end

    subgraph "Storage"
        VS[vector_store.add_item<br/>embeddings.json]
        DB[insert_wardrobe_item<br/>wardrobe.db]
        ALIGN[align_item<br/>1024×1024 canvas]
        ADIR[data/storage/aligned/]
    end

    RGBA --> SIG
    COLORS --> GEM
    EMB --> VS
    META --> DB
    COLORS --> DB
    T1 --> DB
    DB --> ALIGN
    ALIGN --> ADIR
    ALIGN --> DB
```

---

## Outfit Composer Flow

```mermaid
graph LR
    subgraph "Item Alignment (Backend)"
        SRC[RGBA crop PNG] --> TRIM[_trim_alpha_components<br/>remove stray islands]
        TRIM --> BBOX[_alpha_bbox<br/>tight visible bounds]
        BBOX --> SCALE[_solve_scale<br/>fit to category slot]
        SCALE --> CANVAS[Paste on 1024×1024<br/>transparent canvas]
        CANVAS --> SAVE[data/storage/aligned/item.png]
    end

    subgraph "Category Slots (Y offsets)"
        HAT["hat: y=45, h=145px"]
        TOP["top: y=185, h=315px"]
        BOT["bottom: y=430, h=390px"]
        SHO["shoes: y=805, h=145px"]
    end

    subgraph "Frontend Studio"
        STACK[CSS position:absolute<br/>4 stacked img tags<br/>z-index: 1/2/3/4]
        PICKER[Layer picker rows<br/>click thumbnail → activeLayers]
    end

    SAVE --> STACK
    STACK --> HAT & TOP & BOT & SHO
    PICKER --> STACK
```

---

## Color Harmony Scoring

```mermaid
graph TD
    I1[Item 1 colors] --> OKLCH1[Primary OKLCH L,C,H]
    I2[Item 2 colors] --> OKLCH2[Primary OKLCH L,C,H]

    OKLCH1 --> CHECK{Either is neutral?<br/>C < 0.04 or L extreme}
    OKLCH2 --> CHECK

    CHECK -->|Yes| N95[Score: 0.95<br/>Neutrals match everything]

    CHECK -->|No| HUE[hue_diff = |H1 - H2|<br/>shortest arc on 360°]

    HUE --> M0["Monochromatic target: 0°, score: 0.95"]
    HUE --> M30["Analogous target: 30°, score: 0.90"]
    HUE --> M120["Triadic target: 120°, score: 0.85"]
    HUE --> M180["Complementary target: 180°, score: 0.95"]

    M0 & M30 & M120 & M180 --> GAUSS["Gaussian decay: score × exp(-(dist/15)²)"]
    GAUSS --> BEST["best_score = max of 4 targets"]
    BEST --> FINAL["Final: max(0.4, best_score)"]
```

---

## Startup Sequence

```mermaid
sequenceDiagram
    participant PS as start.ps1
    participant UV as uvicorn
    participant FA as FastAPI App
    participant NP as npm dev

    PS->>UV: uvicorn pipeline_next.main:app --port 8011
    UV->>FA: import pipeline_next.main
    FA->>FA: settings = Settings()
    FA->>FA: storage_dir.mkdir(parents=True)
    FA->>FA: app.mount("/data/storage", StaticFiles)
    FA->>FA: app.include_router(api_router)
    FA->>FA: on_startup: init_db()
    FA->>FA: CREATE TABLE IF NOT EXISTS wardrobe_items
    FA->>FA: CREATE TABLE IF NOT EXISTS jobs
    FA->>FA: ALTER TABLE (migrations)
    UV-->>PS: Server running on 127.0.0.1:8011

    PS->>NP: npm run dev (frontend/)
    NP-->>PS: Vite server on 127.0.0.1:5188

    Note over FA: Models are NOT loaded at startup.
    Note over FA: YOLO: lazy init on first detect call
    Note over FA: SegFormer: lazy via model_registry.get_segformer()
    Note over FA: SCHP: lazy via parsing/schp/model_loader
```

---

## S1 Flat Single Lay — Complete Flow

```mermaid
graph TD
    IMG[Uploaded image] --> SAVE[save_upload → uploads/]
    SAVE --> LOAD[load_image → BGR array]
    LOAD --> BLUR[blur_faces]
    BLUR --> SCENE[classify_scene → flat_single]
    SCENE --> JOB[create_job queued]
    JOB --> BG["[BACKGROUND TASK]"]
    BG --> DETECT[yolo_detector.detect_flat_lay_garments]
    DETECT --> |YOLO found garments| SELECT["max by area → garment"]
    DETECT --> |YOLO empty| FALLBACK["whole image - 2% margin"]
    SELECT --> GRAB[sam2_segmenter.refine_mask_from_polygon<br/>GrabCut]
    FALLBACK --> GRAB
    GRAB --> CROP[extract_transparent_crop → RGBA array]
    CROP --> SAVE2[save_crop_rgba → crops/item_.png]
    SAVE2 --> COLORS[extract_dominant_colors → K-Means 3 clusters]
    COLORS --> TAGS[siglip_tagger → tags + embedding]
    TAGS --> ANALYSIS[gemini_client.analyze_garment<br/>multimodal image analysis]
    ANALYSIS --> DB[insert_wardrobe_item → wardrobe.db]
    DB --> ALIGN[align_item → aligned/item_.png]
    ALIGN --> VS[vector_store.add_item → embeddings.json]
    VS --> UPDATE[update_job completed]
```

---

## Data Flow Summary

```
File Upload
→ save to disk (uploads/)
→ YOLO detection
→ scene classification (S1/S2/S3/S4)
→ [S1/S3: background task immediately]
→ [S2/S4: stage 1 sync returns to UI, user interacts]
→ garment segmentation (YOLO bbox + GrabCut refinement)
→ semantic parsing (SCHP/SegFormer for worn outfits)
→ RGBA transparent crop saved (crops/)
→ color analysis (K-Means OKLCH)
→ visual tagging + 256-d embedding (heuristic)
→ Gemini fashion analysis (or offline rule engine)
→ SQLite insert
→ Canvas alignment to 1024×1024 (aligned/)
→ Vector index update (embeddings.json)
→ Job marked completed
→ Frontend polls → refreshes wardrobe + composer
→ User sees garments in wardrobe grid + studio layers
```
