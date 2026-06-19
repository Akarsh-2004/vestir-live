# Vestir — Architecture Decision Record

## ADR-1: FastAPI as Backend Framework

**Status**: Accepted
**Context**: Need a Python async web framework for an ML-heavy application with file uploads, background tasks, and REST API.
**Decision**: FastAPI with Uvicorn.
**Rationale**: Native async support, automatic OpenAPI docs, Pydantic integration, BackgroundTasks for non-blocking ingestion, excellent performance for ML workloads.
**Tradeoffs**: Fewer built-in features than Django (no admin, ORM, auth). No async SQLite driver used (synchronous sqlite3) which blocks the event loop during DB writes — acceptable for single-user.

## ADR-2: SQLite + JSON Vector Store (No Database Vector Extension)

**Status**: Accepted
**Context**: Need to store structured garment metadata and 256-dimensional vector embeddings for similarity search.
**Decision**: SQLite for structured data, custom JSON file for vector index with in-memory cosine similarity.
**Rationale**: Zero infrastructure dependencies, simple deployment, sufficient for single-user use case. SQLite is embedded — no separate DB server needed. Custom vector store avoids FAISS/Pinecone complexity.
**Tradeoffs**: No ACID transactions across DB and vector store. Embeddings reloaded from JSON on each startup. Search is O(n) linear scan. Not suitable for >10K items. SQLite JSON columns require manual serialization/deserialization.

## ADR-3: SCHP CE2P (ResNet-101) for Semantic Human Parsing

**Status**: Accepted
**Context**: Need to segment person images into semantic garment regions for extraction.
**Decision**: SCHP CE2P model with MockInPlaceABN to avoid C++ compilation.
**Rationale**: State-of-the-art human parsing without external API dependencies. CE2P provides both semantic segmentation and edge detection. MockInPlaceABN eliminates the need to compile InPlaceABN CUDA kernels — pure PyTorch CPU/GPU.
**Tradeoffs**: 267MB checkpoint file. ResNet-101 is heavy for CPU inference. Poor performance on seated/posed persons (training data bias). SegFormer-B2 was later added as a lighter alternative but requires HuggingFace transformers.

## ADR-4: Multi-Level Fallback Chain Architecture

**Status**: Accepted
**Context**: ML models may fail, API keys may be missing, and the system must remain functional.
**Decision**: Every ML-dependent operation has 2-3 fallback layers degrading gracefully from AI → heuristic → hardcoded.
**Rationale**: Research exploration codebase where reliability matters more than peak accuracy. Allows development and testing without API keys or GPU. Graceful degradation is better than hard failure.
**Tradeoffs**: Code complexity increases significantly. Broad exception catching can mask real bugs. Different fallback paths produce different quality outputs, causing inconsistent user experience.

## ADR-5: Google Gemini Flash for Fashion Metadata (No Specialized Model)

**Status**: Accepted
**Context**: Need to extract structured fashion attributes (garment type, fit, material, pattern, etc.) from garment images.
**Decision**: Use Gemini 1.5 Flash REST API with comprehensive offline rule engine fallback.
**Rationale**: Flash is fast and cheap. Zero training data needed. REST API (no SDK) minimizes dependencies. Offline rule engine covers ~80% of common cases without any API key.
**Tradeoffs**: API latency (~2-8s per image). API cost at scale. Offline fallback produces generic/guesswork metadata (always "cotton", "Uniqlo", "regular"). Offline parsing relies on aspect ratio heuristics — fails for unusual garment shapes.

## ADR-6: GrabCut as SAM2 Fallback

**Status**: Accepted
**Context**: Need boundary refinement for garment masks. SAM2 would be ideal but adds complexity.
**Decision**: Use OpenCV GrabCut instead of actual SAM2 model. Name the class "SAM2SegmenterFallback" for conceptual clarity.
**Rationale**: Zero additional dependencies (OpenCV already required). GrabCut is well-understood and stable. SAM2 would require additional PyTorch model download and GPU memory. Class name documents the intent to upgrade.
**Tradeoffs**: GrabCut quality is significantly lower than SAM2. Requires manual iteration tuning. Fails on low-contrast boundaries. Naming is misleading (suggests SAM2 capability that doesn't exist).

## ADR-7: Heuristic Embeddings Instead of Neural Embeddings

**Status**: Accepted
**Context**: Need visual similarity search with minimal dependencies.
**Decision**: 256-dimensional heuristic embeddings from downscaled grayscale + color features + metadata.
**Rationale**: Zero model dependencies. Always succeeds (no model to fail). Fast to compute. Adequate for small wardrobes (<1000 items).
**Tradeoffs**: No semantic understanding — similar colors ≠ similar garments. 12×12 grayscale downsample loses all structural information. Color-only similarity is fragile. Cannot generalize to unseen garment styles.

## ADR-8: In-Memory Cache for Staged Jobs (Volatile)

**Status**: Accepted (known limitation)
**Context**: S2 (multi flat-lay) and S4 (group photo) require staged workflows — detect, show preview to user, wait for confirmation, then ingest.
**Decision**: Store staged detection data in an in-memory dictionary with 30-minute TTL.
**Rationale**: Simplest implementation. No database schema changes needed. 30-minute TTL is sufficient for interactive use. Data is easily serializable.
**Tradeoffs**: Server restart loses all pending jobs. Cannot scale to multiple server instances. Memory usage grows with concurrent staged jobs. TTL expiry during user interaction causes confusing errors.

## ADR-9: Two Parallel Pipeline Trees (pipeline_next + sandbox)

**Status**: Accepted (temporary)
**Context**: Upgrading the pipeline architecture while maintaining backward compatibility.
**Decision**: Maintain two parallel directory trees with different import namespaces.
**Rationale**: Allows incremental migration. Sandbox serves as reference implementation. Frontend can be tested against either.
**Tradeoffs**: Double maintenance. Changes must be applied to both trees. Import namespace differences cause import errors if mixed. Confusing for new developers.

## ADR-10: React SPA with Local State Only

**Status**: Accepted
**Context**: Frontend needs to display upload progress, wardrobe items, and composer layers.
**Decision**: Single-page React app with local `useState` hooks, no state management library, no router.
**Rationale**: Sufficient for current complexity (~600 lines in App.tsx). Fewer dependencies. Simpler build. Three views (ingest/wardrobe/studio) fit in one component without routing libraries.
**Tradeoffs**: State resets on component remount. No URL-based navigation. Single component will become unwieldy as features grow. No separation of concerns (API calls, state, UI all in one file).

## ADR-11: Gemini Multi-Model Cascade for Image Generation

**Status**: Accepted
**Context**: Need image-to-image extraction and text-to-image generation for garment cutouts and closet seeding.
**Decision**: Try models in order: Gemini 2.5 Flash → 3.1 Preview → 3.0 Pro → Imagen 4.0 (text only).
**Rationale**: Different models are available at different times/regions. Cascade maximizes chance of success. Disk caching avoids repeated generation.
**Tradeoffs**: Multiple API calls per generation (latency + cost). Model availability varies by region. Imagen fallback is text-only — can't do image extraction without a vision model.
