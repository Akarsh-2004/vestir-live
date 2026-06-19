# Vestir — Tasks & Technical Debt

## Immediate Priorities

| Priority | Task | Area | Effort |
|----------|------|------|--------|
| P0 | **Live scan maturity** — product-led plan in `docs/live_scan_maturity_plan.md` (Phases 1–6: perception → capture → UX → flat photo → AI → intelligence) | Live scan | Large |
| P0 | Fix vector embedding insertion for Gemini direct upload path (`api/upload.py:_ingest_gemini_bytes`) | Backend | Small |
| P0 | Add persistent storage for S2/S4 staged job data (replace in-memory cache) | Backend | Medium |
| P1 | Remove duplicate `vision/face_blur.py` and consolidate to single implementation | Backend | Small |
| P1 | Fix S4 `ingest_selected_group_person` import of `blur_faces` | Backend | Small |
| P1 | Add retry/backoff logic for Gemini API calls | Backend | Small |
| P2 | Disable `debug_exports_enabled` by default | Backend | Small |
| P2 | Add upload file type validation | Backend | Small |

## Technical Debt

### Backend Architecture
- [ ] **Duplicate code**: `pipeline_next/` and `sandbox_vestir_new_pipeline 2/pipeline/` are ~95% identical with different import namespaces. Any change must be applied twice.
- [ ] **Broad exception handling**: Most try/except blocks catch `Exception` broadly — masks real errors
- [ ] **No dependency injection**: Modules import singletons directly (`from pipeline.config import settings`) — hard to test/mock
- [ ] **Mixed responsibilities**: `api/upload.py` contains both route definitions and business logic
- [ ] **Magic numbers**: Thresholds like confidence=0.45, area=100, width=5 appear inline without named constants
- [ ] **No request validation**: Pydantic models not used for request bodies in most endpoints
- [ ] **Stringly-typed statuses**: Job status strings repeated across files with no enum

### Code Quality
- [ ] **File sizes**: `fine_parser.py` (688 lines), `gemini_client.py` (494 lines), `group_photo.py` (455 lines) exceed recommended max
- [ ] **Dead code**: `MannequinStudio.tsx` (316 lines) is never imported
- [ ] **Unused CSS**: `App.css` contains boilerplate that isn't used
- [ ] **No type safety in vector store**: Embeddings stored as lists, no dimension validation
- [ ] **JSON-as-string antipattern**: `colors`, `tags`, `pairing_suggestions`, `detected_items`, `result` all stored as JSON strings in SQLite

### Performance
- [ ] **Model loading on first request**: SegFormer, YOLO accessories loaded lazily — first request pays cold-start penalty
- [ ] **No model unloading**: Once loaded, models stay in memory forever
- [ ] **Synchronous background tasks**: FastAPI BackgroundTasks run in same process — blocks other requests
- [ ] **No caching for Gemini analysis**: Same garment analyzed fresh on each ingestion

### Security
- [ ] **No authentication**: Any client with network access to :8011 can call all APIs
- [ ] **No input validation**: `job_id`, `item_id` passed directly into SQL queries (but SQLite is local)
- [ ] **API key in .env**: Gemini key in plaintext in sandbox `.env` file (not gitignored? — need to check)
- [ ] **No rate limiting**: API can be hammered without restriction

## Missing Tests

### Unit Tests
- [ ] No tests for `semantic_mapper.py` (category mapping, dress rule, plausibility gates)
- [ ] No tests for `oklch_scorer.py` (color extraction, harmony scoring)
- [ ] No tests for `siglip_tagger.py` (tagging logic, embedding structure)
- [ ] No tests for `alignment.py` (canvas positioning, category resolution)
- [ ] No tests for `fine_parser.py` (centroid check, topology rules, confidence fusion)
- [ ] No tests for `mask_cleanup.py` (morphological operations)
- [ ] No tests for `garment_refiner.py` (GrabCut refinement)
- [ ] No tests for `occlusion_repair.py` (repair logic, amodal completion)
- [ ] No tests for `vector_store.py` (CRUD, cosine similarity)
- [ ] No tests for `cache.py` (TTL, thread safety)

### Integration Tests
- [ ] No tests for complete S1-S4 ingestion flows
- [ ] No tests for API endpoint integration (upload → poll → result)
- [ ] No tests for Gemini API → offline rule engine fallback
- [ ] No tests for SCHP → geometric parser fallback
- [ ] No tests for SegFormer → GrabCut fallback

### Frontend Tests
- [ ] No frontend testing library installed
- [ ] No component tests for any UI component
- [ ] No E2E tests for upload → selection → wardrobe flow

### Existing Verification Scripts (sandbox)
Four scripts exist but are not integrated with any test runner:
- `verify_pipeline.py` — basic pipeline component tests
- `verify_extensions.py` — integration tests
- `verify_semantic_parsing.py` — SCHP-specific tests
- `verify_occlusion_repair.py` — occlusion tests

## Missing Documentation

- [ ] No API reference (beyond auto-generated OpenAPI)
- [ ] No setup guide for Windows (start.ps1 exists but no README for it)
- [ ] No model weight download instructions
- [ ] No troubleshooting guide for common failures
- [ ] No explanation of fallback chain behavior
- [ ] No developer onboarding guide

## Refactoring Opportunities

1. **Merge pipeline_next and sandbox**: Use a single source tree with conditional imports or a symlink strategy
2. **Extract business logic from routes**: Move logic from `api/` files into scenario/services layer
3. **Replace JSON string columns**: Use SQLite JSON extensions or normalize into related tables
4. **Create enums for statuses/categories**: Replace stringly-typed job statuses, garment types, scene types
5. **Add Pydantic models**: Request/response validation for all endpoints
6. **Configurable log rotation**: Add Python logging configuration with rotation
7. **Model lifecycle management**: Async preloading, health checks, memory-bounded caching
8. **Separate ML inference to worker process**: Prevent model OOM from crashing the API server
9. **Standardize coordinate conventions**: Some code uses (x1,y1,x2,y2), some uses (x,y,w,h)
10. **Consolidate duplicate face blur**: Two implementations exist in `detectors/` and `vision/`
