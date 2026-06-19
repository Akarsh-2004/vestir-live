# Vestir — System Architecture

> For full pipeline flows with Mermaid diagrams, see `docs/vestir_pipeline_flow.md` and `docs/sandbox_pipeline_flow.md`.

## High-Level Architecture

```mermaid
graph TB
    subgraph Clients
        FE["⚛️ React Frontend\n:5188"]
        EXT["🔌 Chrome Extension"]
    end

    subgraph "FastAPI Backend (port 8011)"
        API["API Layer\nupload/job/selection/wardrobe/composer/matching/tryon/finish-fit"]
        SC["Scene Classifier\nS1-S4 Router"]

        subgraph "Detectors"
            YOLO["YOLO11-seg\nPerson + Garment"]
            SAM2["GrabCut\n(SAM2 Fallback)"]
            SCHP["SCHP CE2P\nBody Parsing"]
            FACE["Haar Cascade\nFace Blur"]
            DUP["Duplicate Filter\nIoU-based"]
        end

        subgraph "Parsing Pipeline"
            SF_PARSE["SegFormer-B2\n18-class clothing"]
            FINE_P["Fine Parser\n8-stage SCHP"]
            SEM_MAP["Semantic Mapper\nLIP → Vestir"]
            MASK_CLN["Mask Cleanup\nMorphological"]
            GARM_REF["Garment Refiner\nGrabCut per layer"]
            CUTOUT["Cutout Extractor\nPerson RGBA PNG"]
        end

        subgraph "Analysis"
            GEMINI["Gemini 1.5 Flash\nFashion Metadata"]
            RULE["Offline Rule Engine\nFallback"]
            OKLCH["OKLCH K-Means\nColor Extraction"]
            HEUR["Heuristic Tagger\n256-d Embedding"]
            HERO["Hero Ranker\nS2 Salience"]
        end

        subgraph "Composer"
            ALIGN["Alignment\n1024×1024 Canvas"]
            GEM_IMG["Gemini Image\nGen + Try-On"]
            SEED["Seed + Wipe"]
        end

        subgraph "Scenarios"
            S1["S1: Single Flat Lay\nsingle_flat.py"]
            S2["S2: Multi Flat Lay\nmulti_flat.py"]
            S3["S3: Single Worn\nsingle_worn.py"]
            S4["S4: Group Photo\ngroup_photo.py"]
        end

        subgraph "Services"
            SS["StorageService\nFile I/O"]
            MR["ModelRegistry\nSegFormer Lifecycle"]
            CACHE["UploadCache\nIn-Memory TTL"]
            VS["VectorStore\nCosine Search"]
            MT["Matching\nSearch + Recommend"]
        end

        subgraph "Persistence"
            DB[("SQLite\nwardrobe.db")]
            VDB[("Vector Store\nembeddings.json")]
            FS[("File System\nstorage/")]
        end
    end

    subgraph "External APIs (optional)"
        GAPI["Google Gemini API\n1.5 Flash / 2.5 Flash"]
        IMGN["Imagen 4.0"]
        HF["HuggingFace Hub\nSegFormer download"]
    end

    FE -->|fetch /api| API
    EXT -->|fetch :8011| API
    API --> SC
    SC --> S1 & S2 & S3 & S4

    S1 & S2 --> YOLO
    S3 & S4 --> YOLO & FACE & SCHP
    S4 --> SF_PARSE & FINE_P & CUTOUT
    S1 & S2 & S3 --> SAM2

    SF_PARSE --> MR
    MR -->|download| HF

    SCHP --> SEM_MAP --> MASK_CLN --> GARM_REF

    S1 & S2 & S3 & S4 --> OKLCH & HEUR & GEMINI
    GEMINI -->|fallback| RULE
    GEMINI -->|REST| GAPI
    GEM_IMG -->|REST| GAPI
    SEED -->|REST| GAPI & IMGN

    S1 & S2 & S3 & S4 --> DB & VDB & FS
    S2 & S4 --> CACHE

    ALIGN --> FS & DB
    DB --> ALIGN
```

---

## Service Relationships & Data Flow

### Upload Flow
```mermaid
sequenceDiagram
    participant UI as Frontend
    participant API as FastAPI
    participant SC as Scene Classifier
    participant DET as Detectors
    participant PIPE as Pipeline
    participant DB as SQLite
    participant FS as File System

    UI->>API: POST /api/upload/gemini-stage (file)
    API->>FS: save_upload()
    API->>DET: detect_people()
    DET-->>API: people list

    alt People detected (S4)
        API->>DB: create_job(queued, group_photo)
        API->>DET: detect_group_photo() [stage 1 sync]
        DET-->>API: person polygons
        API-->>UI: {mode:select_person, detected_items}
        UI->>API: POST /select-person/segformer {job_id, x, y}
        API->>PIPE: [BACKGROUND] ingest_selected_group_person_segformer()
    else No people (S1 direct)
        API->>PIPE: [SYNC] Gemini cutout → metadata → DB
        API-->>UI: {mode:direct, id, item}
    end

    UI->>API: GET /api/job/{id} [poll every 1400ms]
    API-->>UI: {status, result}
    Note over UI: on "completed" → refreshAll()
```

### Fallback Chain
```mermaid
graph LR
    subgraph "Metadata Analysis"
        GEM["Gemini 1.5 Flash"] -->|fail| OFF["Offline Rule Engine"]
    end

    subgraph "Semantic Parsing (S3/S4)"
        SEGF["SegFormer-B2"] -->|not loaded| SCHP["SCHP CE2P"] -->|fail| GEO["Geometric Splits"]
    end

    subgraph "Cutout Extraction (Gemini path)"
        G25["Gemini 2.5 Flash"] -->|fail| G31["Gemini 3.1 Preview"] -->|fail| G30["Gemini 3.0 Pro"] -->|fail| IMG["Imagen 4.0"]
    end

    subgraph "Boundary Refinement"
        GC["GrabCut"] -->|fail| BOX["Box/Polygon Mask"]
    end

    subgraph "Color Extraction"
        KM["K-Means OKLCH"] -->|fail| AVG["Average Color"]
    end

    subgraph "Garment Detection"
        Y11["YOLO11-seg"] -->|no results| OTSU["Otsu+Contour CV"] -->|fail| FULL["Full image bounds"]
    end
```

---

## Module Dependency Graph

```mermaid
graph TD
    API[API Layer] --> SCEN[Scenarios]
    SCEN --> DET[Detectors]
    SCEN --> ANL[Analysis]
    SCEN --> DB[(Database)]
    SCEN --> VS[(Vector Store)]
    SCEN --> FS[(File System)]
    SCEN --> CACHE[Memory Cache]

    SCEN --> PARS[Parsing]
    PARS --> SCHP_M[SCHP Module]
    PARS --> SEM[Semantic Mapper]
    PARS --> CLN[Mask Cleanup]
    PARS --> REF[Garment Refiner]
    PARS --> OCC[Occlusion Repair]
    PARS --> SF_P[SegFormer Parser]

    DET --> YOLO[YOLO Detector]
    DET --> SAM[GrabCut Segmenter]
    DET --> FACE[Face Blur]
    DET --> DUP[Duplicate Filter]

    ANL --> GEM[Gemini Client]
    ANL --> OKL[OKLCH Scorer]
    ANL --> SIG[Heuristic Tagger]
    ANL --> HERO[Hero Ranker]

    COMP[Composer] --> ALN[Alignment]
    COMP --> GEMI[Gemini Image]
    COMP --> SEED_M[Seed Module]
    COMP --> DB

    SRV[Services] --> STO[Storage Service]
    SRV --> REG[Model Registry]
    SRV --> CACHE_S[Cache]
    SRV --> VS_S[Vector Store]
    SRV --> MT[Matching]

    SF_P --> REG
```

---

## Persistence Layer

```mermaid
erDiagram
    WARDROBE_ITEMS {
        text id PK
        text garment_type
        text fit
        text material
        text construction
        text pattern
        text subtype
        text brand
        text style
        text occasion
        text season
        text archetype
        text layering_role
        text pairing_suggestions
        text colors
        text tags
        text image_path
        text aligned_image_path
        text composer_category
        text scene_type
        timestamp created_at
    }

    JOBS {
        text job_id PK
        text status
        text scene_type
        text original_image_path
        text detected_items
        text result
        text error
        timestamp created_at
    }
```

### Directory Structure
```
data/
└── storage/
    ├── uploads/          # Original uploaded images
    ├── crops/            # Transparent RGBA garment crops
    ├── aligned/          # 1024×1024 composer-aligned PNGs
    ├── cutouts/          # S4 person cutouts
    ├── avatars/          # User avatar photos
    ├── tryon/            # Try-on composite results
    ├── checkpoints/      # SCHP model weights
    ├── gemini_cache/     # Gemini API cache
    └── debug/            # Debug visualization exports
data/vector/
    └── embeddings.json   # Vector similarity index {item_id: [256 floats]}
wardrobe.db               # SQLite database
```

---

## Composer Canvas Layout

```
1024×1024 transparent canvas
┌─────────────────────────────┐
│   HAT (y=45, h=145px)       │ ← cap/beanie/bucket hat
│                             │
│   TOP (y=185, h=315px)      │ ← shirt/hoodie/jacket/outerwear
│                             │
│                             │
│   BOTTOM (y=430, h=390px)   │ ← pants/jeans/shorts/skirt
│                             │  (min_width=300px for narrow pants)
│                             │
│                             │
│   SHOES (y=805, h=145px)    │ ← sneakers/boots/loafers
│                             │
└─────────────────────────────┘
```

---

## External Integrations

| Integration | Type | Purpose | Auth | Fallback |
|-------------|------|---------|------|----------|
| Google Gemini 1.5 Flash | REST API | Garment metadata analysis | `GEMINI_API_KEY` in .env | Offline rule engine |
| Google Gemini 2.5/3.x Flash | REST API | Image cutout extraction + try-on | `GEMINI_API_KEY` in .env | Cascade → Imagen → offline |
| Imagen 4.0 | REST API | Text-to-image generation for seed | `GEMINI_API_KEY` in .env | None (skip seed) |
| HuggingFace Hub | HTTP download | SegFormer-B2 model weights | None (public) | Skip (use SCHP) |
| SCHP checkpoint | Manual download | CE2P ResNet-101 weights | None | Geometric fallback |
| Ultralytics YOLO | Auto-download | YOLO11-seg model weights | None (public) | Otsu CV fallback |
