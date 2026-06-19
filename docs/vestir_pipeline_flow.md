# Vestir Pipeline Flow

## Full System Architecture

```mermaid
graph TB
    subgraph "Clients"
        FE["⚛️ React Frontend<br/>:5188"]
        EXT["🔌 Chrome Extension"]
    end

    subgraph "FastAPI Backend :8011"
        subgraph "API Routes"
            UP["/api/upload*"]
            PR["/api/job/*<br/>/api/confirm-items"]
            SE["/api/select-person*"]
            WR["/api/wardrobe*"]
            CO["/api/composer*"]
            MA["/api/matching*"]
            TR["/api/tryon*"]
            FF["/api/finish-fit*"]
        end

        subgraph "Scene Router"
            SC["SceneClassifier<br/>S1/S2/S3/S4"]
        end

        subgraph "Ingestion Scenarios"
            S1["S1: Single Flat Lay"]
            S2["S2: Multi Flat Lay"]
            S3["S3: Single Worn"]
            S4["S4: Group Photo"]
        end

        subgraph "Computer Vision"
            YOLO["YOLO11-seg<br/>(person + garment)"]
            GRAB["GrabCut<br/>(boundary refine)"]
            FACE["Haar Cascade<br/>(face blur)"]
            SCHP["SCHP CE2P<br/>(body parsing)"]
            SEGF["SegFormer-B2<br/>(clothing labels)"]
        end

        subgraph "Analysis"
            GEM["Gemini 1.5 Flash<br/>(fashion metadata)"]
            RULE["Offline Rule Engine<br/>(fallback)"]
            OKLCH["OKLCH K-Means<br/>(colors)"]
            HEUR["Heuristic Tagger<br/>(tags + 256-d embedding)"]
        end

        subgraph "Composition"
            ALIGN["Canvas Alignment<br/>1024×1024"]
            SEED["Seed / Gemini Image Gen"]
            TRYON["Try-On Compositor"]
        end

        subgraph "Persistence"
            DB[("SQLite<br/>wardrobe.db")]
            VS[("Vector Store<br/>embeddings.json")]
            FS[("File System<br/>storage/")]
            MEM[("In-Memory Cache<br/>TTL 30min")]
        end
    end

    subgraph "External"
        GAPI["Google Gemini API<br/>(optional)"]
        HF["HuggingFace Hub<br/>(SegFormer download)"]
    end

    FE --> UP & PR & SE & WR & CO & MA & TR & FF
    EXT --> WR & MA & TR & FF
    UP --> SC
    SC --> S1 & S2 & S3 & S4
    S1 & S2 & S3 & S4 --> YOLO
    S3 & S4 --> FACE & SCHP
    S4 --> SEGF
    S1 & S2 & S3 & S4 --> GRAB
    S1 & S2 & S3 & S4 --> OKLCH & HEUR & GEM
    GEM -->|fallback| RULE
    GEM --> GAPI
    SEGF --> HF
    S1 & S2 & S3 & S4 --> DB & VS & FS
    S2 & S4 --> MEM
    CO --> ALIGN
    ALIGN --> FS & DB
    SEED --> GAPI
    TRYON --> GAPI
```

---

## Complete Ingestion Pipeline (S3 Worn Outfit)

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant A as API /upload
    participant SC as SceneClassifier
    participant SW as single_worn.py
    participant FB as FaceBlur
    participant YD as YoloDetector
    participant HP as HumanClothingParser
    participant SCHP as SCHP CE2P
    participant SAM as SAM2(GrabCut)
    participant SS as StorageService
    participant OK as OKLCHScorer
    participant ST as SigLIPTagger
    participant GC as GeminiClient
    participant VS as VectorStore
    participant DB as SQLite

    U->>F: Upload photo of person
    F->>A: POST /api/upload/gemini-stage
    A->>SS: save_upload(bytes)
    A->>YD: detect_people(img)
    YD-->>A: [{box, polygon}] (1 person)
    A->>DB: create_job(queued, single_person)
    A-->>F: {mode:select_person, job_id}

    Note over F: Frontend triggers stage 2 immediately
    F->>A: POST /api/select-person/segformer {job_id, x, y}
    A->>A: find_clicked_person()
    A-->>F: {matched:true, processing}

    Note over A,DB: BACKGROUND TASK
    A->>SW: process_single_worn_outfit(img_path)
    SW->>SS: load_image()
    SW->>FB: blur_faces(img)
    FB-->>SW: blurred_img (faces blurred with Gaussian)
    SW->>YD: detect_people(img)
    YD-->>SW: largest person {box, polygon}
    SW->>SW: cv2.fillPoly(person_mask, polygon)
    SW->>HP: parse_clothing_layers(blurred_img, mask, box)

    HP->>SCHP: inference(img_crop, 512×512)
    SCHP-->>HP: label_map [0-19 per pixel]
    HP->>HP: semantic_mapper: LIP → {upper, lower, shoes}
    HP->>HP: garment_mask_builder: binary masks
    HP->>HP: mask_cleanup: morphological ops
    HP->>HP: garment_refiner: GrabCut per mask
    HP-->>SW: [{layer_type, box, polygon}]

    loop For each layer (upper / lower / shoes)
        SW->>SAM: refine_mask_from_polygon(blurred_img, poly)
        SAM-->>SW: refined binary mask
        SW->>SAM: extract_transparent_crop(blurred, mask, box)
        SAM-->>SW: RGBA numpy [H×W×4]
        SW->>SS: save_crop_rgba(rgba, item_id)
        SS-->>SW: crops/item_abc.png
        SW->>OK: extract_dominant_colors(rgba, 3)
        OK-->>SW: [{rgb, weight, oklch}]
        SW->>ST: extract_visual_features(rgba)
        ST-->>SW: tags, embedding[256]
        SW->>GC: analyze_garment(tags, colors, aspect, layer_hint, image_bytes)
        GC-->>SW: {garment_type, fit, material, brand, ...}
        SW->>VS: add_item(item_id, embedding)
        SW->>DB: insert_wardrobe_item(item_id, data)
        DB->>DB: align_item() → 1024×1024 PNG
    end

    SW->>DB: update_job(completed, result=[items])
    F->>A: GET /api/job/{job_id} [polling]
    A-->>F: {status:completed, result:[...]}
    F->>F: refreshAll() → update UI
```

---

## S2 Multi Flat Lay — Two-Stage Flow

```mermaid
graph TD
    IMG[Multi-garment flat lay photo] --> UPLOAD[POST /api/upload]
    UPLOAD --> YOLO[yolo_detector.detect_flat_lay_garments]
    YOLO --> HERO[hero_ranker: sort by salience/area]
    HERO --> PREVIEW["Generate preview crops for each detection"]
    PREVIEW --> CACHE[upload_cache.set job_id → detections]
    CACHE --> JOB["update_job: requires_confirmation<br/>detected_items=[{box, polygon, crop_url}]"]
    JOB --> UI[Frontend: Show confirmation UI<br/>checkboxes or confirm buttons]
    UI --> CONFIRM[POST /api/confirm-items<br/>{job_id, confirmed_indices: [0, 2]}]
    CONFIRM --> BG["[BACKGROUND] ingest_confirmed_multi_items()"]
    BG --> LOOP["For each confirmed index:"]
    LOOP --> GRABCUT[sam2_segmenter.refine_mask]
    GRABCUT --> CROP[extract_transparent_crop → RGBA]
    CROP --> COLORS[extract_dominant_colors]
    COLORS --> TAGS[siglip_tagger]
    TAGS --> GEMINI[gemini_client.analyze_garment]
    GEMINI --> SAVE[insert_wardrobe_item + align_item]
    SAVE --> DONE[update_job completed]
```

---

## Gemini Direct Upload Flow (Fast Path)

```mermaid
graph LR
    FILE[Image file + optional category_hint] --> STAGE[POST /api/upload/gemini-stage]

    STAGE --> CHECK{People in image?}

    CHECK -->|Yes| S4[detect_group_photo Stage 1<br/>→ requires_selection]
    CHECK -->|No| DIRECT[_ingest_gemini_bytes]

    DIRECT --> CUT[extract_cutout_rgba<br/>Gemini 2.5 Flash → PNG]
    CUT --> |fail| CUT2[Gemini 3.1 Preview fallback]
    CUT2 --> |fail| CUT3[Gemini 3.0 Pro fallback]
    CUT3 --> |fail| CUT4[Imagen 4.0 fallback]

    CUT --> SAVE[save_crop_rgba → crops/gem_id.png]
    SAVE --> COLORS[extract_dominant_colors]
    COLORS --> ROUGH[rough_tags = brightness]
    ROUGH --> META[gemini_client.analyze_garment]
    META --> |fail| OFFLINE[offline rule engine]
    META --> OVERRIDE{category_hint provided?}
    OVERRIDE -->|Yes| FORCE[force garment_type to match hint]
    OVERRIDE -->|No| INSERT
    FORCE --> INSERT[insert_wardrobe_item]
    INSERT --> ALIGN[align_item → aligned/gem_id.png]
    ALIGN --> RETURN[Return {id, item, crop_url, composer_category}]
```

---

## Outfit Composer Alignment

```mermaid
graph TD
    SRC[RGBA crop PNG<br/>arbitrary size] --> OPEN[PIL Image.open → RGBA]
    OPEN --> TRIM["_trim_alpha_components(rgba, category)<br/>connected components, keep largest 1-2"]
    TRIM --> BBOX["_alpha_bbox(arr)<br/>tight visible pixel bounds"]
    BBOX --> CROP["PIL.crop(left, top, right, bottom)"]
    CROP --> SCALE["_solve_scale(src_w, src_h, anchor, size, cap)"]

    subgraph "Category Slot Parameters"
        HAT_P["hat: y=45, anchor=height, size=145, cap=280"]
        TOP_P["top: y=185, anchor=height, size=315, cap=420"]
        BOT_P["bottom: y=430, anchor=height, size=390, cap=360, min_width=300"]
        SHO_P["shoes: y=805, anchor=height, size=145, cap=340"]
    end

    SCALE --> RESIZE["PIL.resize(new_w, new_h, LANCZOS)"]
    RESIZE --> CANVAS["new 1024×1024 RGBA canvas (transparent)"]
    CANVAS --> PASTE["alpha_composite(resized, (center_x, slot_y))"]
    PASTE --> SAVE["save aligned/{item_id}.png"]
    SAVE --> DB["update_wardrobe_item_alignment()"]
```

---

## Matching & Recommendation Flow

```mermaid
graph TD
    QUERY[Text Query or Item ID] --> ROUTE{Which endpoint?}

    ROUTE --> TXT[POST /api/matching/search/text]
    ROUTE --> SIM[POST /api/matching/search/similar]
    ROUTE --> FIT[GET /api/matching/finish-fit/id]
    ROUTE --> STY[POST /api/matching/style-outfit]

    TXT --> TEXTMATCH["keyword matching:<br/>subtype/brand/style/material/tags<br/>+ optional Gemini text embedding"]
    SIM --> HYBRID["hybrid scoring:<br/>vector cosine×0.35 + category compat×0.25<br/>+ OKLCH harmony×0.25 + base×0.15"]
    FIT --> FITLOGIC["per complement category:<br/>color harmony×0.40 + vector×0.30<br/>+ style match×0.20 + base×0.10"]
    STY --> STYLELOGIC["text search match score<br/>→ best per category (top/bottom/shoes)"]

    TEXTMATCH --> RESULTS[Ranked list of items]
    HYBRID --> RESULTS
    FITLOGIC --> SUGGESTIONS["Categorized suggestions<br/>+ optional Gemini style name"]
    STYLELOGIC --> OUTFIT["{style_name, explanation, outfit}"]
```

---

## Try-On Compositing Flow

```mermaid
graph TD
    USER[User photo] --> TRYON[POST /api/tryon/composite]
    GARMENT[Wardrobe garment ID] --> TRYON

    TRYON --> ALIGNED[aligned_path_for garment_id<br/>1024×1024 transparent PNG]
    ALIGNED --> COMPOSE[composite_tryon user_bytes garment_bytes category]

    COMPOSE --> GAPI[Gemini 2.5 Flash:<br/>"composite garment onto person photo"]
    GAPI --> |fail| GAPI2[Gemini 3.1 Preview fallback]
    GAPI2 --> |fail| GAPI3[Gemini 3.0 Pro fallback]
    GAPI3 --> |fail| OFFLINE["_composite_offline:<br/>scale garment 60% user height<br/>center, alpha blend"]

    COMPOSE --> RESULT_PNG[result PNG bytes]
    RESULT_PNG --> SAVE[save to tryon/{id}.png]
    SAVE --> RETURN["{id, image_url, offline}"]
```

---

## Fallback Chain (All Levels)

```mermaid
graph LR
    subgraph "Garment Detection"
        Y11[YOLO11-seg] -->|no results| OTSU[Otsu + Contour CV]
        OTSU -->|fail| FULLIMG[Full image - 2% margin]
    end

    subgraph "Boundary Refinement"
        GC[GrabCut] -->|fail| BOXMASK[Box/Polygon mask only]
    end

    subgraph "Semantic Parsing S3/S4"
        SF[SegFormer-B2] -->|not loaded| SCHP2[SCHP CE2P]
        SCHP2 -->|fail| GEO[Geometric splits]
    end

    subgraph "Fashion Metadata"
        GFLASH[Gemini 1.5 Flash] -->|no API key / fail| OFFLINE2[Offline Rule Engine]
    end

    subgraph "Cutout Extraction"
        G25[Gemini 2.5 Flash] -->|fail| G31[Gemini 3.1 Preview]
        G31 -->|fail| G30[Gemini 3.0 Pro]
        G30 -->|fail| IMG4[Imagen 4.0]
        IMG4 -->|fail| CLASSIC[Classic pipeline fallback]
    end

    subgraph "Color Extraction"
        KMEANS[K-Means OKLCH] -->|fail| AVGCOL[Average pixel color]
    end

    subgraph "Model Loading"
        HF[HuggingFace download] -->|network fail| CACHED[Local cache]
        CACHED -->|missing| SKIP[Skip model, use GrabCut]
    end
```
