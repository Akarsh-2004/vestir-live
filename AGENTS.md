# Vestir — AI Agent Instructions

## Before You Start

1. **Read `README_AI.md` first** — concise project overview with critical constraints
2. **Read `CONTEXT.md`** — detailed pipeline flow, API surface, scenario descriptions, gotchas
3. **Check `ARCHITECTURE.md`** — diagrams and module relationships
4. **Check `DECISIONS.md`** — understand architectural tradeoffs before making changes
5. **Check `TASKS.md`** — known technical debt and priorities
6. **Check `docs/`** — comprehensive documentation covering all pipelines, APIs, and architecture

## Navigating the Codebase

### Where Business Logic Lives

| Concern | Location |
|---------|---------|
| Scene routing (S1/S2/S3/S4) | `pipeline_next/detectors/scene_classifier.py` |
| Ingestion flow per scenario | `pipeline_next/scenarios/{single_flat,multi_flat,single_worn,group_photo}.py` |
| Garment detection | `pipeline_next/detectors/yolo_detector.py` |
| Human body parsing (SCHP) | `pipeline_next/detectors/schp_parser.py` + `pipeline_next/parsing/schp/` |
| Clothing label parsing (SegFormer) | `pipeline_next/parsing/segformer_parser.py` |
| Boundary refinement | `pipeline_next/detectors/sam2_segmenter.py` (GrabCut) |
| Fashion metadata AI | `pipeline_next/analysis/gemini_client.py` |
| Color analysis | `pipeline_next/analysis/oklch_scorer.py` |
| Visual tagging + embedding | `pipeline_next/analysis/siglip_tagger.py` |
| Composer layout | `pipeline_next/composer/alignment.py` |
| Image generation + try-on | `pipeline_next/composer/gemini_image.py` |
| All DB operations | `pipeline_next/database/storage.py` |
| File I/O | `pipeline_next/services/storage_service.py` |
| Similarity + matching | `pipeline_next/services/matching.py` |
| Model loading | `pipeline_next/services/model_registry.py` |

### Where UI Logic Lives

| Concern | Location |
|---------|---------|
| Entire React UI | `sandbox_vestir_new_pipeline 2/frontend/src/App.tsx` |
| Upload + person selection | `App.tsx: handleUpload(), parsePersonAtClick()` |
| Job polling | `App.tsx: useEffect on jobData.job_id` |
| Wardrobe grid | `App.tsx: view === 'wardrobe'` section |
| Studio (composer) | `App.tsx: view === 'studio'` section |
| Chrome extension | `chrome-extension/sidepanel/sidepanel.js` |

### Where ML Logic Lives

| Model | Location |
|-------|---------|
| YOLO11-seg | `detectors/yolo_detector.py` → `ultralytics.YOLO` |
| GrabCut (SAM2 named) | `detectors/sam2_segmenter.py` → `cv2.grabCut` |
| SCHP CE2P | `parsing/schp/inference.py` → PyTorch |
| SegFormer-B2 | `parsing/segformer_parser.py` via `services/model_registry.py` |
| Haar Cascade (face) | `detectors/face_blur.py` → `cv2.CascadeClassifier` |
| K-Means colors | `analysis/oklch_scorer.py` → `cv2.kmeans` |
| Heuristic embedding | `analysis/siglip_tagger.py` → pure NumPy/CV |
| Gemini REST | `analysis/gemini_client.py` → `urllib.request` |

## General Guidelines

### Reuse Before Create
- Before creating a new file or function, search the codebase for existing implementations
- Use `grep`/`glob` to find similar patterns — this project has many parallel implementations
- If you find a near-match, extend it rather than duplicating

### Avoid Duplicate Implementations
- **Critical**: `pipeline_next/` and `sandbox_vestir_new_pipeline 2/pipeline/` are ~95% identical. Changes to business logic must be applied to BOTH trees with equivalent namespace edits (`pipeline_next.*` ↔ `pipeline.*`)
- Two face blur implementations exist (`detectors/face_blur.py`, `vision/face_blur.py`) — prefer `detectors/face_blur.py` for new code
- If you find a bug in one implementation, check all related implementations

### Follow Established Patterns

**Fallback pattern (most important)**:
```python
try:
    result = primary_method()  # Best quality, highest dependency
except Exception:
    try:
        result = fallback_1()  # Acceptable quality, fewer dependencies
    except Exception:
        result = fallback_2()  # Basic heuristic, zero dependencies
```

**Module structure**: Classes with `logger = logging.getLogger("VestirAI.ModuleName")`, lazy initialization, config from `settings`.

**API routes**: Define sub-routers in `api/` files, include in `router.py`. No business logic in route handlers — delegate to scenarios/services.

**Error handling**: Broad `except Exception` is conventional here. Graceful degradation preferred over hard failures. Log fallback activations.

### Preserve Architecture Consistency

- **Layer isolation**: Routes → Scenarios → Detectors/Parsing/Analysis → Services/Persistence
- **Model access**: Always through `services/model_registry.py` — never instantiate HuggingFace models directly
- **Database access**: Through `database/storage.py` helpers — no raw SQL outside this file
- **Configuration**: From `config.py:settings` — no hardcoded paths
- **File I/O**: Through `services/storage_service.py` — no direct `cv2.imwrite` to storage directories outside this service

### Keep Files Small and Modular

- Files should generally be under 500 lines (many existing files exceed this — aim to refactor rather than exacerbate)
- One class per file for major modules
- Keep `api/` route files thin (delegate to scenarios)
- Avoid monolithic functions — break into helper methods

### Testing

- Existing verification scripts are in `sandbox_vestir_new_pipeline 2/verify_*.py`
- When modifying business logic, add tests following the verification script pattern
- Run existing verification scripts to check for regressions:
  ```
  python "sandbox_vestir_new_pipeline 2/verify_pipeline.py"
  python "sandbox_vestir_new_pipeline 2/verify_semantic_parsing.py"
  ```
- No frontend tests exist yet — if modifying frontend, prefer manual testing

### Security Requirements

- Never expose/commit API keys. Check existing `.env` files are in `.gitignore`
- File paths: use relative paths from `base_dir` only — never construct paths from user input
- No authentication exists — don't add auth-like logic without explicit request
- Face blur is mandatory for person images before display

## Change Management

### When Making Changes

1. **Identify all affected files** — search for related function names, import patterns
2. **Check both pipeline trees** — does the sandbox need the same fix?
3. **Apply namespace-correct edits** — `pipeline_next.*` in upgraded, `pipeline.*` in sandbox
4. **Test** — run the relevant verify_*.py scripts or API test calls
5. **Explain** — in your output, state the file(s) changed and the rationale

### Quick Namespace Reference

When editing code that must exist in both trees:
```
pipeline_next/config.py                → sandbox_vestir_new_pipeline 2/pipeline/config.py
pipeline_next/scenarios/group_photo.py → sandbox_vestir_new_pipeline 2/pipeline/scenarios/group_photo.py
from pipeline_next.X import Y          → from pipeline.X import Y
```

### Documentation Updates

- If you discover undocumented behavior, constraints, or patterns, update the relevant `.md` file
- If you create a new module, add it to `PROJECT_STRUCTURE.md` and `docs/repository_tree.md`
- If you change a decision rationale, add to `DECISIONS.md`
- If you introduce new technical debt, add to `TASKS.md`

### Communication Style

- Be concise and direct
- State the file(s) changed and why
- If a change affects both pipeline trees, explicitly note that
- If you're making a tradeoff (e.g., simpler code vs. better quality), explain the tradeoff
- Flag any assumptions you're making explicitly

## Common Gotchas to Avoid

1. **Don't rename `SAM2SegmenterFallback`** — the name is intentional (documents upgrade intent)
2. **Don't add real SAM2** without understanding the memory/GPU constraints
3. **Don't replace the heuristic embedding system** without understanding the effort/benefit
4. **Don't add authentication** without explicit request
5. **Don't assume Gemini API is available** — always test/fall back
6. **Don't assume models are downloaded** — check for checkpoint existence before inference
7. **Don't use absolute paths** — always go through `storage_service` or `settings.base_dir`
8. **Don't edit `start.sh`** unless explicitly asked — it's user-owned
9. **Don't call SegFormer directly** — use `model_registry.get_segformer()`
10. **Don't write raw SQL** outside `database/storage.py`
11. **Don't forget the dual tree** — every logic change = 2 files
12. **Don't assume AVIF works on Windows** — use `storage_service.load_image()` which has PIL fallback

## Key Entry Points

| Purpose | Command |
|---------|---------|
| Start backend | `uvicorn pipeline_next.main:app --host 127.0.0.1 --port 8011` |
| Start frontend | `npm run dev` (in `sandbox_vestir_new_pipeline 2/frontend/`) |
| Start everything (Windows) | `.\start.ps1` |
| Health check | `curl http://127.0.0.1:8011/health` |
| API docs | `http://127.0.0.1:8011/docs` |

## Files NOT to Modify

- `start.sh` — user-owned launcher
- `wardrobe.db` — runtime database
- `yolo11s-seg.pt` — model weights
- `data/models/segformer/` — model cache
- `data/storage/` — runtime files
- `data/vector/embeddings.json` — runtime vector index

## Files Safe to Modify (with dual-tree awareness)

- `pipeline_next/**/*.py` — always mirror changes to `sandbox_vestir_new_pipeline 2/pipeline/`
- `sandbox_vestir_new_pipeline 2/frontend/src/**` — frontend-only changes
- `chrome-extension/**` — extension-only changes
- `*.md` documentation files — always welcome to improve
- `.env` — local configuration (never commit)
