# Live Scan — Product & Implementation Plan

> **Philosophy:** Vestir should not feel like an AI scanner. It should feel like
> casually filming a closet while the app quietly builds a wardrobe.
>
> **Interaction model:**
> ```
> Observe continuously → Decide automatically → Process in background → Surface naturally
> ```
>
> Not: Detect → Tap → Wait → Save.

**Scope:** `pipeline_next/live_scan/`, `vestir_addon/`, `api/vestir_addon.py`,
frontend `LiveScanStage.tsx` + filmstrip. **Dual-tree:** mirror all backend edits
to `sandbox_vestir_new_pipeline 2/pipeline/` (`pipeline.*` imports).

---

## Product principles

| Principle | Implementation |
|-----------|----------------|
| **Effortless** | Camera never blocks; no “Identifying…” freeze |
| **Invisible AI** | No polygons to tap; minimal or no overlay |
| **Progressive refinement** | Filmstrip updates in stages (label → thumb → cutout → metadata → ✓) |
| **Trust through stability** | Don't show detections until 3+ consecutive frames |
| **Document-scanner capture** | Capture only when camera velocity ≈ 0 for ~1s |
| **Learn over time** | Log rejects → training data → better detector |

**Overlay policy (no user-facing modes):**
- **Default:** subtle rounded rect *or* no overlay — only text chips (“Shirt detected”, “Ready”)
- **Debug:** `DEBUG=1` or `LIVE_SCAN_DEV_OVERLAY=1` — polygons, scores, track IDs, masks

---

## Target architecture

### Two lanes (never block the camera)

```
┌─ LIVE LANE (sync, <50ms target) ─────────────────────────────┐
│  Frame → Detect → Track → Temporal smooth → Stability gate   │
│  → Show only STABLE tracks → Motion gate → Enqueue capture   │
└────────────────────────────┬──────────────────────────────────┘
                             │
┌─ PROCESSING LANE (async, unlimited time) ────────────────────┐
│  Progressive pipeline per garment (see below)                │
│  → Filmstrip SSE/poll updates → Auto-save or silent reject   │
└──────────────────────────────────────────────────────────────┘
```

### Garment lifecycle

```
DETECTED → TRACKING → STABLE → CAPTURED → PROCESSING → READY → SAVED
                                                      ↘ REJECTED (silent)
```

### Progressive processing (filmstrip updates incrementally)

Each captured garment refines through stages; UI updates at each step:

```
Camera frame
     │
     ▼
Detector (~30–50ms)     →  chip: "Shirt detected"
     │
     ▼
Segmentation (~80–120ms) →  thumbnail improves (mask preview)
     │
     ▼
Matting (~100–200ms)    →  clean RGBA cutout in filmstrip
     │
     ▼
Gemini (~0.5–1.5s)      →  color, material, brand guess
     │
     ▼
Embeddings (background) →  dedup, search, recommendations
```

User sees immediate feedback; heavy work never blocks the live view.

---

## Codebase starting point

| Capability | Status | Location |
|------------|--------|----------|
| Fashion YOLO (88 classes) | Training in progress | `fashion_yolo.py`, `scripts/train_garment_yolo.py` |
| ByteTrack-style tracker | Exists (lightweight) | `bytetrack.py` |
| FastSAM segmentation | Exists | `segmentation.py` |
| GrabCut / rembg matting | Exists | `matting.py`, `sam2_segmenter.py` |
| CLIP validate + classify | Exists | `clip_engine.py`, `garment_validator.py` |
| Confidence fusion | Partial | `confidence_cascade.py` (no tracking stability yet) |
| Frame buffer (top-N) | Exists (30 frames) | `frame_buffer.py` → expand to top-20 scoring |
| Quality gate | Exists | `quality_gate.py` |
| Session dedup (CLIP) | Exists, no fallback | `dedup.py` |
| Tap-to-save UX | Current default | `LiveScanStage.tsx`, `live_scan_service.py` |
| Real SigLIP / DINOv2 | **Not yet** — wardrobe uses heuristic 256-d | `siglip_tagger.py` (batch path) |
| BiRefNet matting | **Not yet** | Plan as matting backend option |
| Analytics / adaptive thresholds | **Not yet** | Phase 6 |

---

## Phase 1 — Perception quality (highest priority)

**Goal:** Make the camera lane feel smart and stable before changing UX.

### 1.1 Fashion-specific detector

| | |
|---|---|
| **What** | Activate fine-tuned `garment-classifier` YOLO as primary detector |
| **Targets** | Hanging, folded, dresses, jackets, sweaters, shoes, bags (88 Roboflow classes) |
| **Files** | `fashion_detector.py`, `fashion_yolo.py`, `fashion_taxonomy.py`, `config.py` |
| **After `best.pt`** | Lower `LIVE_SCAN_MIN_GARMENT_CONFIDENCE`; verify `detection_mode=fashion-yolo-finetuned` |
| **Acceptance** | Rack test video: ≥2× detections vs COCO fallback; correct class labels on shirts/pants |

### 1.2 Segmentation stack (no rough polygons in live view)

| | |
|---|---|
| **What** | YOLO bbox → FastSAM mask → optional mask refine (morphology + guided filter) |
| **Live loop** | Do **not** draw YOLO polygons; masks for internal quality only until STABLE |
| **Tap/capture time** | Full seg pipeline (already in `process_select` → `segmentation.py`) |
| **Files** | `segmentation.py`, `temporal_mask.py`, `session.py` |
| **Future** | SAM2 when GPU/memory allows (`DECISIONS.md` — currently GrabCut named SAM2) |
| **Acceptance** | No rectangular “fake polygons” in default UI; mask IoU improves crop quality |

### 1.3 Better tracking (ByteTrack hardening)

| | |
|---|---|
| **What** | Harden existing `ByteTrackTracker`: expose `frames_seen`, `velocity`, stable ID |
| **Fix** | Wire dead `_fallback` IoUTracker or remove; predict on non-detect frames |
| **Files** | `bytetrack.py`, `tracker.py`, `session.py` |
| **Acceptance** | Same garment keeps ID for 5+ seconds pan; fewer duplicate track IDs |

### 1.4 Temporal smoothing

| | |
|---|---|
| **What** | Exponential moving average on bbox corners per `track_id` before display |
| **Formula** | `box_t = α * box_raw + (1-α) * box_{t-1}` (α≈0.4) |
| **Files** | New `temporal_smooth.py`; `session.py` |
| **Acceptance** | Boxes stop “dancing”; visible in side-by-side video test |

### 1.5 Stable detection before showing

| | |
|---|---|
| **What** | Require N consecutive detect frames (default **3**) before surfacing to UI |
| **State** | `DETECTED` (internal) → `TRACKING` (seen but hidden) → `STABLE` (shown) |
| **Files** | New `track_state.py`; `session.py`; `types.py` (`min_track_frames` — already defined, unused) |
| **Acceptance** | Flash detections never appear; user only sees stable chips |

### 1.6 Scene + held-garment coverage

| | |
|---|---|
| **What** | CV fallback for flat lay / rack without person; scene-aware quality thresholds |
| **Files** | `held_garment.py`, `scene_filter.py`, `quality_gate.py`, `scene_modes.py` |
| **Acceptance** | Plain shirt on table detected without person in frame |

### Phase 1 exit criteria

- Fine-tuned YOLO loaded
- Only STABLE tracks visible in API response
- Smoothed boxes; no polygon overlay in production
- `verify_live_scan.py` extended for stability + smoothing

---

## Phase 2 — Intelligent capture

**Goal:** Auto-decide what to capture; never freeze the camera.

### 2.1 Full garment lifecycle state machine

| | |
|---|---|
| **States** | `DETECTED → TRACKING → STABLE → CAPTURED → PROCESSING → READY → SAVED \| REJECTED` |
| **Files** | `track_state.py`, `session.py`, `schemas.py` (`track_status` on detections) |
| **Config** | `LIVE_SCAN_CAPTURE_MODE=auto` (retire tap-first; keep `hybrid` during migration) |

### 2.2 Best-frame buffer (top 20)

| | |
|---|---|
| **What** | Per track, keep top 20 frames scored by: blur, exposure, visibility, mask quality |
| **Files** | Extend `frame_buffer.py` → `RankedFrameBuffer` with `get_best()` weighted picker |
| **Don't** | Capture on first STABLE frame — wait for motion stop + pick best from buffer |
| **Acceptance** | Captured crop sharper than live frame average |

### 2.3 Motion-aware capture (document-scanner logic)

| | |
|---|---|
| **What** | Estimate camera velocity from global optical flow or median box shift |
| **Trigger** | velocity ≈ 0 for **0.8–1.0s** AND track STABLE AND quality ready |
| **Files** | New `motion_estimator.py`; `session.py` |
| **Config** | `LIVE_SCAN_MOTION_STOP_MS=900` |
| **Acceptance** | Fast pan = no capture; pause on item = capture |

### 2.4 Duplicate suppression (session-level)

| | |
|---|---|
| **What** | Embedding per saved/queued garment; suppress re-capture of same shirt 4× |
| **Stack** | CLIP primary → histogram fallback → future DINOv2 |
| **Files** | `dedup.py`, `capture_queue.py` |
| **Acceptance** | Panning back over saved shirt does not create new tray item |

### 2.5 Background capture queue

| | |
|---|---|
| **What** | `POST /frame` only enqueues; daemon worker runs full pipeline |
| **Files** | New `capture_queue.py`, `live_scan_service.py`, `api/vestir_addon.py` |
| **Lock** | Reuse `_ML_PIPELINE_LOCK` or dedicated semaphore — 1 heavy job at a time |
| **Acceptance** | Frame API p95 < 100ms while Gemini runs in background |

### 2.6 Offline / pending metadata queue

| | |
|---|---|
| **What** | If Gemini slow/fails: save crop + `metadata_status=pending`; retry async |
| **Files** | `live_scan_service.py`, `database/storage.py` (optional pending column) |
| **UX** | Filmstrip shows cutout immediately; metadata fills in later |
| **Acceptance** | User never waits on Gemini; wardrobe item exists with placeholder meta |

### Phase 2 exit criteria

- Zero blocking on camera
- Auto-capture on motion stop
- Duplicates suppressed
- Pending metadata retries work

---

## Phase 3 — Premium UX

**Goal:** Feel like Instagram / Apple Photos — minimal, alive, trustworthy.

### 3.1 Remove polygon interaction entirely

| | |
|---|---|
| **Remove** | Tap-to-capture on bbox; yellow/green polygons |
| **Default UI** | No overlay OR subtle rounded rect (single style, not configurable) |
| **Optional chip** | “Shirt · Ready” floating near center when one stable garment dominates |
| **Files** | `LiveScanStage.tsx` — delete polygon draw + tap hit-test for capture |
| **Debug only** | `LIVE_SCAN_DEV_OVERLAY=1` |

### 3.2 Filmstrip (Instagram Stories behavior)

| | |
|---|---|
| **Stages** | `scanning` → `processing` (spinner) → `thumbnail` → `metadata` → `✓ saved` |
| **Files** | New `LiveScanFilmstrip.tsx`; `GET /live-scan/{id}/tray` |
| **Poll** | ~800ms or SSE; progressive fields per `processing_stage` |
| **Interaction** | Tap thumbnail only to edit/remove — not to initiate capture |

### 3.3 Copy + guidance (human, not technical)

| | |
|---|---|
| **Hints** | “Slowly pan your closet”, “Hold still for a moment”, “Shirt added” |
| **Never** | “YOLO confidence low”, “Segmentation failed” |
| **Files** | `guidance.py`, `LiveScanHintBar.tsx` |

### 3.4 Session lifecycle

| | |
|---|---|
| **What** | `POST /live-scan/{id}/close` on exit; no memory leak |
| **Files** | `api/vestir_addon.py`, `useVestirAddon.ts`, `VestirAddonFlow.tsx` |

### 3.5 Config from server (single source of truth)

| | |
|---|---|
| **Start response** | `capture_mode`, `stable_frames_required`, `motion_stop_ms`, `ready_score` |
| **Files** | `schemas.py`, `LiveScanStartResponse`, frontend types |

### Phase 3 exit criteria

- Demo feels like “filming closet”, not “using scanner”
- Filmstrip animates through processing stages
- No user-facing overlay settings

---

## Phase 4 — Flat photo quality (expanded)

**Goal:** Wardrobe crops look studio-shot, not video grabs.

### 4.1 Automatic perspective correction

| | |
|---|---|
| **What** | Detect garment principal axis; rotate ±15° to upright |
| **Files** | New `perspective.py` or extend `composer/alignment.py` |
| **Acceptance** | Tilted hanging shirt appears straight in wardrobe grid |

### 4.2 Exposure normalization

| | |
|---|---|
| **What** | Auto brightness/contrast/white balance before Gemini + save |
| **Files** | New `exposure_normalize.py`; call before `enrich_capture_with_gemini` |
| **Acceptance** | Dark closet photos usable; consistent thumb brightness |

### 4.3 AI matting upgrade path

| | |
|---|---|
| **Stack** | FastSAM mask → **rembg u2net** (exists) → **BiRefNet** (add via `model_registry`) → alpha refine |
| **Files** | `matting.py`, `services/model_registry.py` |
| **Note** | BiRefNet is new dependency — lazy load, CPU/GPU aware |
| **Acceptance** | Clean hairline edges vs GrabCut; white shirt on white wall workable |

### 4.4 Shadow removal

| | |
|---|---|
| **What** | Illumination normalization on crop (especially white shirts) |
| **Files** | `garment_cleanup.py` or new `shadow_reduce.py` |
| **Acceptance** | Reduced gray shadow under collars/hem |

### 4.5 Edge refinement

| | |
|---|---|
| **What** | 1–2px feather + guided filter on alpha (partially in `matting._refine_alpha`) |
| **Files** | `matting.py`, `parsing/garment_cleanup.py` |
| **Acceptance** | No jagged cutout halo in filmstrip |

### 4.6 Composer alignment

| | |
|---|---|
| **What** | Run `align_item()` 1024×1024 before ingest (same as S1) |
| **Files** | `live_scan_service.py`, `composer/alignment.py` |

### Phase 4 exit criteria

- Live-scan items visually match batch-upload quality in wardrobe grid

---

## Phase 5 — AI stack maturity

**Goal:** Gemini for narrative metadata only; vision stack owns structure.

### 5.1 Independent garment classifier

| | |
|---|---|
| **What** | CLIP / fine-tuned head assigns category — **not Gemini** |
| **Exists** | `garment_classifier.py` + `fashion_taxonomy.py` |
| **Improve** | Prefer detector class when fashion YOLO loaded; CLIP as verifier |
| **Rule** | Gemini → color, material, brand, style — not “is this a shirt?” |

### 5.2 CLIP verification gate (save Gemini tokens)

| | |
|---|---|
| **What** | `Is this clothing?` before Gemini — reject backgrounds, hands, walls |
| **Files** | `garment_validator.py` — run early in processing lane |
| **Acceptance** | Gemini call rate drops; fewer junk items in wardrobe |

### 5.3 Real embeddings (replace heuristic SigLIP)

| | |
|---|---|
| **What** | Generate CLIP / DINOv2 / SigLIP vectors at save time |
| **Files** | New `live_scan/embedding.py`; wire to `vector_store.py` |
| **Use** | Dedup, search, recommendations, outfit generation |
| **Note** | Batch pipeline `siglip_tagger.py` is heuristic — live scan can lead real embeddings |

### 5.4 Confidence fusion v2

| | |
|---|---|
| **What** | Combine: detector + classifier + CLIP + seg quality + **tracking stability** |
| **Files** | `confidence_cascade.py` — add `track_stability` input |
| **Auto-save threshold** | Use fused score, not raw YOLO conf |
| **Acceptance** | Fewer false auto-saves; higher precision on auto-save path |

### Phase 5 exit criteria

- Category always from vision stack
- Gemini only enriches metadata
- Embeddings stored for every saved live-scan item

---

## Phase 6 — Production intelligence

**Goal:** System learns where users struggle; thresholds adapt.

### 6.1 Analytics events

| | |
|---|---|
| **Track** | False positives, rejected captures, avg confidence, processing ms, Gemini failures, retries |
| **Files** | New `live_scan/analytics.py`; log + optional SQLite `live_scan_events` |
| **Dashboard** | Dev-only endpoint `GET /live-scan/{id}/stats` |

### 6.2 Adaptive thresholds

| | |
|---|---|
| **What** | Scene/context buckets adjust auto-save threshold |
| **Example** | closet 0.68, store 0.82, bedroom 0.76 |
| **Files** | `scene_modes.py`, `config.py`, `capture_queue.py` |
| **v1** | Manual scene override; v2 = learned from analytics |

### 6.3 Continuous learning loop

| | |
|---|---|
| **What** | User-rejected / low-confidence crops → `data/datasets/live-scan-rejects/` |
| **Format** | YOLO labels from bbox + user correction |
| **Future** | Periodic retrain script `scripts/train_garment_yolo.py --resume` |

### 6.4 Persistent session + offline queue

| | |
|---|---|
| **What** | Tray + pending metadata survive backend restart |
| **Files** | `database/storage.py`, job cache extension |

### Phase 6 exit criteria

- Weekly report: capture rate, reject reasons, top failure modes
- Reject dataset growing for next YOLO fine-tune

---

## Implementation order (agent checklist)

Execute top-to-bottom. Each row ≈ one implementation session.

| # | Phase | Task | Key files |
|---|-------|------|-----------|
| 1 | 1.1 | Activate fashion YOLO when `best.pt` exists | `fashion_detector.py` |
| 2 | 1.5 | Stable-before-show (3 frames) | `track_state.py`, `session.py` |
| 3 | 1.4 | Temporal bbox smoothing | `temporal_smooth.py` |
| 4 | 1.3 | ByteTrack predict + metadata | `bytetrack.py` |
| 5 | 1.2 | Seg for quality only; hide polygons | `session.py`, `LiveScanStage.tsx` |
| 6 | 1.6 | Held-garment + scene quality | `held_garment.py`, `quality_gate.py` |
| 7 | 2.1 | Full lifecycle state machine | `track_state.py` |
| 8 | 2.2 | Top-20 ranked frame buffer | `frame_buffer.py` |
| 9 | 2.3 | Motion-stop capture trigger | `motion_estimator.py` |
| 10 | 2.4 | Dedup embeddings + histogram fallback | `dedup.py` |
| 11 | 2.5 | Background capture queue | `capture_queue.py`, `live_scan_service.py` |
| 12 | 2.6 | Pending metadata queue | `live_scan_service.py` |
| 13 | 3.2 | Filmstrip progressive stages API | `schemas.py`, `api/vestir_addon.py` |
| 14 | 3.1 | Remove tap-capture; minimal UI | `LiveScanStage.tsx` |
| 15 | 3.3–3.5 | Hints, close session, config sync | frontend + `schemas.py` |
| 16 | 4.2 | Exposure normalize | `exposure_normalize.py` |
| 17 | 4.3–4.5 | Matting + shadow + edge | `matting.py` |
| 18 | 4.1 + 4.6 | Perspective + alignment | `alignment.py` |
| 19 | 5.1–5.4 | Classifier, CLIP gate, embeddings, fusion v2 | AI modules |
| 20 | 6.1–6.4 | Analytics, adaptive thresholds, learning loop | `analytics.py` |

**While YOLO trains:** tasks **2–6** (perception stability without new model).  
**When `best.pt` lands:** task **1**, then **7–15** (intelligent capture + UX).  
**Polish:** **16–20**.

---

## Progressive tray API shape

```json
{
  "items": [{
    "capture_id": "cap_12",
    "track_id": 3,
    "stage": "matting",
    "label": "Shirt",
    "thumbnail_b64": "...",
    "metadata": null,
    "status": "processing",
    "garment_id": null
  }]
}
```

Stages: `detected` → `segmenting` → `matting` → `metadata` → `saved` | `rejected`

Frontend morphs chip through each stage without full re-render.

---

## What we are NOT building (v1)

- User-selectable overlay modes
- Tap-on-polygon capture (removed, not optional)
- Gemini for category classification
- Real SAM2 in live loop (memory) — FastSAM + good matting first
- Blocking UI for any model

---

## Success metrics (consumer product bar)

| Metric | Target |
|--------|--------|
| Camera freeze events per session | **0** |
| User actions per garment | **0** (fully auto) |
| Time to first filmstrip feedback | **< 500ms** (“Shirt detected”) |
| Time to wardrobe save (p50) | **< 4s** (user doesn't wait) |
| Auto-save precision (clean closet session) | **≥ 70%** without review |
| Duplicate tray entries per garment | **≤ 1** |
| “Feels like a scanner” (qualitative) | **No** |

---

## Relation to previous plan

The earlier engineering-first roadmap (overlay modes, hybrid tap) is **superseded** by this document.
Core technical work (queue, track state, filmstrip) remains; **product philosophy and phase order** change.

*Updated: June 2026 — product-led revision.*
