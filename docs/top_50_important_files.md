# Top 50 Most Important Files

Ranked by architectural importance, business impact, and frequency of modification.

---

| Rank | File | Purpose | Why Important | Key Dependencies |
|------|------|---------|---------------|-----------------|
| **1** | `pipeline_next/config.py` | All settings + .env loading | Every module imports `settings`; change any path/threshold here | `os`, `.env` |
| **2** | `pipeline_next/main.py` | FastAPI application factory | App bootstrap, CORS, static mount, DB init on startup | `router.py`, `config`, `database/storage` |
| **3** | `pipeline_next/router.py` | Route aggregator | Single file to see ALL API surface | All 9 api/ modules |
| **4** | `pipeline_next/database/storage.py` | ALL SQLite CRUD operations | Every data read/write flows through here | `sqlite3`, `database/models`, `config` |
| **5** | `pipeline_next/database/models.py` | Schema definitions | Source of truth for all table structures and migrations | None |
| **6** | `pipeline_next/scenarios/group_photo.py` | S4 pipeline (most complex) | 3 ingestion paths (SCHP/SegFormer/Gemini), stage 1+2 | 15+ modules |
| **7** | `pipeline_next/scenarios/single_flat.py` | S1 pipeline (core pattern) | Simplest, most-used ingestion; reference implementation | YOLO, GrabCut, Gemini, storage |
| **8** | `pipeline_next/scenarios/single_worn.py` | S3 pipeline | Multi-layer worn outfit; SCHP + GrabCut | YOLO, SCHP, GrabCut, Gemini |
| **9** | `pipeline_next/scenarios/multi_flat.py` | S2 pipeline | Two-stage user confirmation flow | YOLO, cache, hero_ranker |
| **10** | `pipeline_next/api/upload.py` | Upload & scene routing | First point of contact for every image | scene_classifier, all scenarios, gemini_image |
| **11** | `pipeline_next/detectors/scene_classifier.py` | S1-S4 routing logic | All uploads start here; wrong classification = wrong pipeline | yolo_detector, face_blur |
| **12** | `pipeline_next/analysis/gemini_client.py` | Fashion AI + offline fallback | Rich fashion metadata for every garment; complete offline rule engine | `urllib.request`, `config` |
| **13** | `pipeline_next/composer/alignment.py` | 1024×1024 canvas layout | Enables the entire Outfit Composer feature | `PIL`, `cv2`, `numpy`, `config` |
| **14** | `pipeline_next/services/storage_service.py` | File I/O abstraction | All file reads/writes go through here; AVIF fallback | `cv2`, `PIL`, `config` |
| **15** | `pipeline_next/services/model_registry.py` | Model lifecycle management | SegFormer lazy loading, Windows OneDrive HF cache repair | `transformers`, `config` |
| **16** | `pipeline_next/detectors/yolo_detector.py` | Person + garment detection | Detection quality determines everything downstream | `ultralytics.YOLO`, `duplicate_filter` |
| **17** | `pipeline_next/parsing/segformer_parser.py` | SegFormer-B2 clothing labels | Best semantic segmentation model; S4 SegFormer path | `model_registry`, `cutout_extractor` |
| **18** | `pipeline_next/parsing/fine_parser.py` | 8-stage granular body parsing | S4 SCHP path; detailed garment layer extraction | `parsing/schp/*`, `semantic_mapper` |
| **19** | `pipeline_next/parsing/schp/inference.py` | CE2P ResNet-101 inference | Core SCHP forward pass | `torch`, `model_loader`, `preprocess`, `postprocess` |
| **20** | `pipeline_next/parsing/schp/model_loader.py` | SCHP checkpoint loading | Model must be on disk; download management | `torch`, checkpoint files |
| **21** | `pipeline_next/detectors/schp_parser.py` | SCHP pipeline orchestrator | Wraps all parsing sub-modules for S3/S4 | `parsing/schp/*`, `semantic_mapper`, `garment_mask_builder` |
| **22** | `pipeline_next/detectors/sam2_segmenter.py` | GrabCut boundary refinement | Improves garment edge quality on every crop | `cv2`, `numpy` |
| **23** | `pipeline_next/analysis/oklch_scorer.py` | OKLCH color clustering | Color analysis for every garment; harmony scoring | `cv2`, `numpy`, `math` |
| **24** | `pipeline_next/analysis/siglip_tagger.py` | Heuristic visual embedding | Tags + 256-d vector for every garment | `cv2`, `oklch_scorer` |
| **25** | `pipeline_next/composer/gemini_image.py` | Gemini image operations | Cutout extraction, image generation, try-on compositing | Gemini REST API |
| **26** | `pipeline_next/api/composer.py` | Composer API endpoints | Drives the entire outfit studio UX | `composer/alignment`, `composer/seed`, `database/storage` |
| **27** | `pipeline_next/api/selection.py` | S4 person click handler | Person selection → 3 background ingestion paths | `scenarios/group_photo` |
| **28** | `pipeline_next/api/wardrobe.py` | Wardrobe CRUD + harmony/similar | Core wardrobe management APIs | `database/storage`, `oklch_scorer`, `vector_store` |
| **29** | `pipeline_next/api/matching.py` | Search + recommendations | All discovery features | `services/matching` |
| **30** | `pipeline_next/api/tryon.py` | Try-on compositing | E-commerce try-on + wardrobe composite + avatar | `composer/gemini_image`, `composer/alignment` |
| **31** | `pipeline_next/api/processing.py` | Job polling + S2 confirm | Job status polling used by frontend | `database/storage`, `scenarios/multi_flat` |
| **32** | `pipeline_next/services/matching.py` | Search + hybrid scoring | Text search, similarity (35% vector + 25% category + 25% color), finish-fit | `vector_store`, `oklch_scorer`, `database/storage` |
| **33** | `pipeline_next/services/vector_store.py` | Cosine similarity index | 256-d embedding search across all wardrobe items | `numpy`, `json` |
| **34** | `pipeline_next/services/cache.py` | In-memory TTL cache | S2/S4 staged jobs; state lost on restart | `time` |
| **35** | `pipeline_next/detectors/face_blur.py` | Privacy face detection | Applied to all person images before display | `cv2` (Haar cascade) |
| **36** | `pipeline_next/parsing/semantic_mapper.py` | LIP → Vestir category map | Translates 20 LIP classes to Vestir schema | LIP label constants |
| **37** | `pipeline_next/parsing/cutout_extractor.py` | Person RGBA cutout | Extracts S4 person as transparent PNG | `sam2_segmenter`, `storage_service` |
| **38** | `pipeline_next/parsing/garment_mask_builder.py` | Per-category binary masks | Builds masks for upper/lower/shoes/hat | `numpy`, `cv2` |
| **39** | `pipeline_next/parsing/occlusion_repair.py` | Occlusion mask building | Suppresses other persons in S4 SegFormer parsing | `cv2`, `numpy` |
| **40** | `pipeline_next/composer/seed.py` | Starter closet seed/wipe | Gemini-curated starter items + database wipe | `gemini_image`, `database/storage` |
| **41** | `pipeline_next/api/finish_fit.py` | Finish My Fit API | Compose outfit from locked item + suggestions | `services/matching`, `composer/alignment` |
| **42** | `pipeline_next/detectors/duplicate_filter.py` | IoU-based deduplication | Prevents double-detection of same garment | `numpy` |
| **43** | `pipeline_next/analysis/hero_ranker.py` | S2 salience ranking | Picks best garment from multi-flat detection | `cv2`, `numpy` |
| **44** | `pipeline_next/parsing/schp/labels.py` | LIP 20-class label set | Data reference; determines all semantic parsing categories | None |
| **45** | `pipeline_next/parsing/schp/preprocess.py` | SCHP input normalization | Correct preprocessing = correct SCHP output | `PIL`, `numpy` |
| **46** | `pipeline_next/parsing/schp/postprocess.py` | SCHP logit → mask | Argmax, upscale, threshold | `numpy`, `torch` |
| **47** | `sandbox_vestir_new_pipeline 2/frontend/src/App.tsx` | Entire React frontend | 3-view SPA; all user-facing functionality | React, Lucide |
| **48** | `sandbox_vestir_new_pipeline 2/backend/app.py` | Sandbox entry point | Imports `pipeline.main:app`, port 8011 | `pipeline.main` |
| **49** | `chrome-extension/sidepanel/sidepanel.js` | Extension controller | Try-on, wardrobe browse, finish-fit from browser | Backend at 8011 |
| **50** | `pipeline_next/vision/face_blur.py` | Standalone face blur | Duplicate of detectors/face_blur for upload handler | `cv2` |

---

## Top 10 Files a New Engineer Should Read FIRST

1. `README_AI.md` — Quickstart; tells you what the project does and how to run it
2. `CONTEXT.md` — Terminology, business goals, key constraints
3. `pipeline_next/config.py` — All tuneable parameters in one place
4. `pipeline_next/router.py` — API inventory; every endpoint at a glance
5. `pipeline_next/database/models.py` — Data model; the schema everything is built around
6. `docs/pipeline_inventory.md` — How each scenario pipeline works end-to-end
7. `pipeline_next/scenarios/single_flat.py` — Simplest ingestion; the canonical pattern
8. `pipeline_next/scenarios/group_photo.py` — Most complex flow; reveals all dependencies
9. `pipeline_next/analysis/gemini_client.py` — AI layer with full offline fallback
10. `sandbox_vestir_new_pipeline 2/frontend/src/App.tsx` — What the UI actually does
