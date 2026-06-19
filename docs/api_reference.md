# Vestir — API Reference

**Base URL:** `http://127.0.0.1:8011`

All routes are prefixed with `/api` unless noted. Backend: FastAPI with automatic OpenAPI docs at `/docs`.

---

## Upload Endpoints

### `POST /api/upload`
Upload an image and auto-route to the appropriate pipeline.

**Request:** `multipart/form-data`
- `file`: image file (required)
- `parser_mode`: `"auto"` (optional, default: `"auto"`)

**Response:**
```json
{
  "job_id": "job_abc123",
  "scene_type": "flat_single | flat_multi | single_person | group_photo",
  "original_image_url": "data/storage/uploads/...",
  "dimensions": {"width": 1080, "height": 1350},
  "counts": {"faces": 0, "people": 0, "garments": 1}
}
```

**Dependencies:** `SceneClassifier`, `YoloDetector`, `FaceBlur`, `StorageService`, `create_job()`
**Side effects:** Creates job in DB; S1/S3 start background tasks; S2/S4 run synchronous stage 1

---

### `POST /api/upload/bulk`
Upload multiple images concurrently.

**Request:** `multipart/form-data`
- `files[]`: list of image files

**Response:** Array of upload responses (same schema as `/upload`)

---

### `POST /api/upload/gemini`
Direct Gemini cutout pipeline — no background job, synchronous.

**Request:** `multipart/form-data`
- `file`: image file
- `category_hint`: `"hat" | "top" | "bottom" | "shoes"` (optional)

**Response:**
```json
{
  "id": "gem_abc12345",
  "item": { ... wardrobe item ... },
  "composer_category": "top",
  "original_image_url": "data/storage/uploads/...",
  "crop_url": "data/storage/crops/...",
  "gemini": {
    "source_model": "gemini-2.5-flash",
    "cached": false,
    "cutout_area_ratio": 0.4231
  }
}
```

**Dependencies:** `GeminiImage.extract_cutout_rgba()`, `GeminiClient.analyze_garment()`, `insert_wardrobe_item()`

---

### `POST /api/upload/gemini-stage`
Hybrid upload: if people detected → stage-1 group flow; else → direct Gemini cutout.

**Request:** Same as `/upload/gemini`

**Response (people detected):**
```json
{
  "mode": "select_person",
  "job_id": "job_abc123",
  "scene_type": "group_photo",
  "detected_items": [{"id": 0, "polygon": [[...]], "box": [...]}],
  "message": "People detected. Select a person..."
}
```

**Response (no people):**
```json
{
  "mode": "direct",
  "id": "gem_abc12345",
  ...
}
```

---

## Job / Processing Endpoints

### `GET /api/job/{job_id}`
Poll job status.

**Response:**
```json
{
  "job_id": "job_abc123",
  "status": "queued | processing | requires_confirmation | requires_selection | completed | failed",
  "scene_type": "flat_single",
  "original_image_url": "data/storage/uploads/...",
  "detected_items": null,
  "result": [...wardrobe items...],
  "error": null,
  "created_at": "2024-01-01T00:00:00"
}
```

---

### `GET /api/jobs`
Get all jobs (most recent 50).

**Response:** Array of job objects

---

### `POST /api/confirm-items`
Confirm which S2 (multi flat lay) garments to ingest.

**Request:**
```json
{
  "job_id": "job_abc123",
  "confirmed_indices": [0, 2, 3]
}
```

**Response:** `{"status": "processing", "message": "Batch garment ingestion started."}`

**Precondition:** Job must have status `"requires_confirmation"`

---

## Selection Endpoints (Group Photo S4)

### `POST /api/select-person`
Select person by clicking — SCHP fine parser.

**Request:**
```json
{"job_id": "job_abc123", "x": 342.5, "y": 712.0}
```

**Response:**
```json
{"matched": true, "person_index": 0, "status": "processing", "message": "..."}
```

**Precondition:** Job must have status `"requires_selection"`

---

### `POST /api/select-person/gemini`
Select person → Gemini extracts outfit layers.

**Request/Response:** Same as `/select-person`

---

### `POST /api/select-person/segformer`
Select person → SegFormer-B2 parses clothing labels. (**Preferred endpoint used by frontend**)

**Request/Response:** Same as `/select-person`
**Fallback:** If SegFormer model not loaded → falls back to SCHP fine parser automatically

---

## Wardrobe Endpoints

### `GET /api/wardrobe`
Browse all wardrobe items with optional filtering.

**Query params:**
- `category`: `"all" | "top" | "bottom" | "shoes" | "accessory" | "outerwear" | "hat"` (optional)
- `search`: text search across tags/brand/subtype/style (optional)

**Response:**
```json
{
  "items": [{
    "id": "item_abc12345",
    "garment_type": "top",
    "fit": "regular",
    "material": "cotton",
    "construction": "jersey",
    "pattern": "solid",
    "subtype": "t-shirt",
    "brand": "Uniqlo",
    "style": "minimalist",
    "occasion": "daily",
    "season": "summer",
    "archetype": "minimalist",
    "layering_role": "base",
    "pairing_suggestions": ["...", "...", "..."],
    "colors": [{"rgb": [41, 37, 36], "weight": 0.72, "oklch": [0.18, 0.02, 24.3]}],
    "tags": ["black", "solid", "minimalist"],
    "image_path": "data/storage/crops/item_abc12345.png",
    "aligned_image_path": "data/storage/aligned/item_abc12345.png",
    "composer_category": "top",
    "scene_type": "flat_single"
  }]
}
```

---

### `DELETE /api/wardrobe/{item_id}`
Delete wardrobe item (DB + vector store + crop file).

**Response:** `{"success": true, "message": "Item successfully deleted."}`

---

### `GET /api/wardrobe/{item_id}/harmony`
OKLCH color harmony comparison against all other items.

**Response:**
```json
{
  "target_item": {...},
  "matches": [{
    "item": {...},
    "harmony_score": 0.95,
    "match_status": "highly_harmonious | compatible | contrasting"
  }]
}
```

---

### `GET /api/wardrobe/{item_id}/similar`
Vector similarity search for visually similar items.

**Query:** `limit=6`

**Response:**
```json
{
  "target_item": {...},
  "matches": [{"item": {...}, "similarity_score": 0.823}]
}
```

---

### `POST /api/wardrobe/auto-style`
Gemini coordinates a perfect outfit from all wardrobe items.

**Response:**
```json
{
  "style_name": "Tokyo Workwear Utility",
  "explanation": "...",
  "active_items": {"top": "item_abc", "bottom": "item_def", "shoes": "item_ghi"},
  "fitting": {"item_abc": {"scale": 100, "x": 0, "y": 0}}
}
```

---

## Composer Endpoints

### `GET /api/composer/category/{category}`
List items for a composer slot. `category`: `hats | tops | bottoms | shoes`

**Response:**
```json
{
  "category": "top",
  "count": 3,
  "items": [{
    "id": "item_abc",
    "category": "top",
    "aligned_url": "data/storage/aligned/item_abc.png",
    "image_url": "data/storage/crops/item_abc.png",
    "name": "Uniqlo t-shirt",
    "brand": "Uniqlo",
    "colors": [...]
  }]
}
```

---

### `GET /api/composer/all`
All four categories in one call.

**Response:**
```json
{
  "hats": [...],
  "tops": [...],
  "bottoms": [...],
  "shoes": [...]
}
```

---

### `POST /api/composer/realign-all`
Regenerate aligned PNGs for all composable items.

---

### `POST /api/composer/realign/{item_id}`
Force-realign a single item.

---

### `POST /api/composer/seed`
Wipe (optional) + generate Gemini starter closet.

**Request:**
```json
{"per_category": 3, "wipe": true, "remove_uploads": false}
```

---

### `POST /api/composer/wipe`
Delete all wardrobe items and their files.

**Request:** `{"remove_uploads": false}`

---

### `POST /api/composer/generate-style`
AI-coordinated outfit from wardrobe + optional style prompt.

**Request:** `{"prompt": "cyberpunk streetwear"}`

**Response:**
```json
{
  "style_name": "Cyberpunk Streetwear Capsule",
  "explanation": "...",
  "prompt": "cyberpunk streetwear",
  "layers": {
    "hat": {...aligned composer item...},
    "top": {...},
    "bottom": {...},
    "shoes": {...}
  },
  "raw": {...full Gemini response...}
}
```

---

### `POST /api/composer/add`
Add garment to in-memory composer canvas state.

**Request:** `{"garment_id": "item_abc", "layer_category": "top"}`

---

### `GET /api/composer/state`
Get current composer canvas state (hydrated layers).

---

### `PATCH /api/composer/layer/{item_id}`
Update z-index of a layer. **Request:** `{"z_index": 2}`

---

## Matching Endpoints

### `POST /api/matching/search/text`
Full-text keyword search across wardrobe metadata.

**Request:** `{"query": "black hoodie", "top_k": 8}`

**Response:**
```json
{
  "query": "black hoodie",
  "count": 3,
  "results": [{"item": {...}, "score": 0.7, "match_type": "text"}]
}
```

---

### `POST /api/matching/search/similar`
Hybrid similarity search (vector + color + category).

**Request:** `{"item_id": "item_abc", "top_k": 8}`

---

### `GET /api/matching/finish-fit/{item_id}`
Suggests complementary garments per category.

**Response:**
```json
{
  "locked_item": {...},
  "style_name": "Minimalist Studio",
  "explanation": "...",
  "suggestions": {
    "bottom": [{"item": {...}, "score": 0.82, "color_harmony": 0.95}],
    "shoes": [...],
    "hat": [...]
  }
}
```

---

### `POST /api/matching/style-outfit`
Select outfit items matching a style prompt.

**Request:** `{"prompt": "gorpcore", "top_k": 3}`

---

### `GET /api/matching/complements/{category}`
Get all items in categories that complement the given category.

---

## Finish-Fit Endpoints

### `GET /api/finish-fit/{locked_item_id}`
Alias for matching finish-fit (legacy route).

### `POST /api/finish-fit/lock-and-suggest`
Request: `{"lock_item_id": "item_abc"}`

### `POST /api/finish-fit/compose`
Compose aligned layers from locked item + selected suggestions.

Request: `{"lock_item_id": "item_abc", "selected_ids": ["item_def", "item_ghi"]}`

---

## Try-On Endpoints

### `POST /api/tryon/avatar`
Generate canonical user avatar from identity photos.

**Request:** `multipart/form-data`
- `photos[]`: front/side/back photos

**Response:**
```json
{"id": "avatar_abc", "image_url": "avatars/avatar_abc.png", "width": 512, "height": 768}
```

---

### `POST /api/tryon/ecommerce`
One-shot e-commerce try-on with identity preservation.

**Request:** `multipart/form-data`
- `product_image`: product photo (URL scraped by extension)
- `user_photo`: user avatar (optional)
- `user_photos[]`: multi-angle photos (optional)
- `measurements`: JSON string of body measurements (optional)

**Response:**
```json
{
  "id": "tryon_ecom_abc",
  "image_url": "tryon/tryon_ecom_abc.png",
  "source_model": "gemini-2.5-flash",
  "offline": false,
  "identity_preserved": true,
  "garment_extraction": {"source_model": "gemini-2.5-flash", "cached": false}
}
```

---

### `POST /api/tryon/composite`
Composite a wardrobe garment onto user photo.

**Request:** `multipart/form-data`
- `user_photo`: user image
- `garment_id`: wardrobe item ID

**Response:**
```json
{
  "id": "tryon_abc",
  "image_url": "tryon/tryon_abc.png",
  "garment_id": "item_abc",
  "offline": false
}
```

---

## Seed Endpoints

### `POST /api/seed`
Seed the wardrobe with Gemini-generated items (legacy endpoint, duplicated from `/api/composer/seed`).

---

## System Endpoints

### `GET /health`
Health check.

**Response:**
```json
{
  "status": "healthy",
  "service": "Vestir AI Upgraded Pipeline",
  "yolo_path": "yolo11s-seg.pt",
  "sqlite_path": "/path/to/wardrobe.db",
  "models": {"segformer": "warm | cold", "accessories": "warm | cold"}
}
```

---

## Static Files

### `GET /data/storage/{path}`
Serves files from `data/storage/` directory directly (crops, aligned, uploads, avatars, tryon).

Example: `GET /data/storage/crops/item_abc12345.png`

---

## Error Responses

All errors follow FastAPI's standard format:
```json
{"detail": "Error message here"}
```

Common HTTP status codes:
- `400` — Bad request (invalid input, wrong job status)
- `404` — Not found (item/job doesn't exist)
- `500` — Server error (pipeline failure, model error)
