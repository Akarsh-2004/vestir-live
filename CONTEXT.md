# Vestir — Project Context

## Project Purpose
Vestir is an AI-powered wardrobe ingestion and styling pipeline. It takes clothing images, classifies the scene (flat lay, worn outfit, group photo), extracts transparent garment crops with semantic parsing, enriches them with fashion metadata (via Gemini AI or offline rule engine), stores everything in SQLite + vector storage, and exposes wardrobe/composer APIs for a React frontend.

## Core Features
- **Scene Classification**: Routes images into four scenarios — single flat lay (S1), multi flat lay (S2), single worn outfit (S3), group photo (S4)
- **Garment Detection & Segmentation**: YOLO11-seg person/garment detection, SCHP CE2P semantic human parsing, GrabCut boundary refinement
- **Transparent Crop Extraction**: RGBA garment crops with alpha matting via guided filtering
- **Fashion Metadata Enrichment**: Gemini 1.5 Flash analysis with offline rule engine fallback (garment type, fit, material, pattern, style, brand, season, etc.)
- **Color Analysis**: OKLCH color space clustering with harmony scoring
- **Visual Embeddings**: 256-dimensional heuristic embeddings for similarity search (heuristic only — no neural net)
- **SQLite + Vector Store**: Structured metadata in SQLite, cosine similarity search in JSON-based vector index
- **Composer Alignment**: Normalizes garment crops to 1024×1024 canvas with per-category Y-anchors (hat/top/bottom/shoes)
- **Gemini Image Generation**: Starter closet seeding via Imagen, image-to-image cutout extraction
- **Try-On**: Gemini-based compositing of garment onto user photo (+ offline alpha-blend fallback)
- **Matching**: Text search, hybrid vector+color similarity, "Finish My Fit" suggestions

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend framework | FastAPI (Python) |
| ASGI server | Uvicorn |
| Computer vision | OpenCV 4.x, NumPy |
| Deep learning | PyTorch 2.2+, Ultralytics YOLO11-seg |
| Semantic parsing | SCHP CE2P (ResNet-101), SegFormer-B2 (mattmdjaga/segformer_b2_clothes via HuggingFace) |
| AI metadata | Google Gemini 1.5 Flash REST API |
| Image generation | Google Gemini 2.5/3.0, Imagen 4.0 |
| Database | SQLite (via sqlite3 module) |
| Vector index | JSON file with cosine similarity (pure NumPy) |
| Frontend | React 19, TypeScript, Vite 8, Tailwind CSS 4 |
| Frontend UI library | Lucide React icons |
| Chrome Extension | Manifest v3, sidepanel API |
| Legacy prototype | Express 5, Zustand, Zod (archived) |

## Business Goals
- Enable users to photograph clothing and automatically build a digital wardrobe
- Provide outfit composition (layering hat/top/bottom/shoes on aligned canvas)
- Offer color harmony analysis and visual similarity search
- Generate AI-powered styling suggestions and complete outfit coordination
- Operate with zero API dependencies when Gemini key is absent (graceful fallback everywhere)
- Support e-commerce try-on via Chrome extension

## Target Users
- Fashion enthusiasts wanting to digitize their physical wardrobe
- Users interested in AI-powered outfit planning
- Developers building fashion-tech applications

## Non-Goals
- Not a production SaaS platform (no user auth, no multi-tenant, no cloud deployment)
- Not a real-time system (processing takes seconds to minutes per image)
- Not a mobile app (responsive web UI only)
- Not an e-commerce platform
- No 3D garment reconstruction from single images
- No real SAM2 virtual try-on (GrabCut is used, named SAM2 for upgrade intent)

## Important Terminology

| Term | Definition |
|------|-----------|
| S1-S4 | Four ingestion scenarios: Single Flat Lay, Multi Flat Lay, Single Worn, Group Photo |
| SCHP | Self-Correction Human Parsing — CE2P ResNet-101 model for semantic body part segmentation |
| LIP | Look Into Person — 20-class semantic human parsing dataset used by SCHP |
| SegFormer-B2 | Transformer-based semantic segmentation model (mattmdjaga/segformer_b2_clothes) for 18-class clothing labels |
| GrabCut | OpenCV interactive foreground extraction used as SAM2 fallback (SAM2 is NOT implemented) |
| OKLCH | Perceptually uniform color space used for dominant color extraction and harmony scoring |
| Composer | Module that aligns garment crops to a normalized 1024×1024 canvas for frontend stacking |
| Gemini | Google's multimodal AI model used for fashion metadata and image generation |
| Ingestion | End-to-end process from upload to stored wardrobe item |
| Transparent Crop | RGBA PNG with garment isolated on transparent background |
| Vector Embedding | 256-dimensional HEURISTIC feature vector (not SigLIP neural net) for cosine similarity search |
| Aligned Image | Garment normalized to 1024×1024 canvas with category-specific positioning |
| pipeline_next | Primary backend codebase; namespace `pipeline_next.*` |
| pipeline (sandbox) | Mirror backend inside sandbox; namespace `pipeline.*` |
| upload_cache | In-memory TTL dict for S2/S4 staged job state (lost on restart) |

## Pipeline Flow Summary

```
Upload
  ↓ SceneClassifier
  ├── S1 (flat_single)  → YOLO → GrabCut → RGBA → Colors+Tags+Gemini → SQLite+Vector
  ├── S2 (flat_multi)   → YOLO → User confirms → per-item S1-style ingestion
  ├── S3 (single_person)→ YOLO → FaceBlur → SCHP → GrabCut per layer → Colors+Tags+Gemini → SQLite+Vector
  └── S4 (group_photo)  → YOLO → FaceBlur → User clicks person
                         → Stage2: SegFormer OR SCHP/FineParser OR Gemini → SQLite+Vector

All paths:
  → align_item() auto-run on insert → 1024×1024 aligned PNG saved
  → Frontend polls job status
  → Wardrobe + Composer refreshed
```

## API Ports
- Backend: `http://127.0.0.1:8011`
- Frontend (Vite dev): `http://127.0.0.1:5188`

## Key Constraints
1. Dual tree: `pipeline_next/` uses `pipeline_next.*` imports; sandbox uses `pipeline.*` — edit BOTH
2. No real SAM2: "SAM2SegmenterFallback" is GrabCut — do not document as actual SAM2
3. Gemini is optional: All Gemini paths fall back to offline rule engine when `GEMINI_API_KEY` is unset/fails
4. In-memory cache only: S2/S4 staged jobs lost on server restart
5. SCHP seated-person blind spot: Models don't detect pants/shoes for seated persons
6. AVIF on Windows: OpenCV can't read .avif — PIL fallback in `storage_service.load_image()`
7. Frontend is minimal: Single `App.tsx` component, no router, no state library, no tests
8. Heuristic embeddings: "SigLIP" tagger is pure heuristic — no neural network, despite the name
9. SegFormer model: Only loads if `data/models/segformer/` cache exists (no auto-download by default)
10. SCHP checkpoint: Must be downloaded manually to `data/storage/checkpoints/`
