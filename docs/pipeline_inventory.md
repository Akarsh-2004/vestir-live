# Vestir — Pipeline Inventory

## Overview

The Vestir system contains **four ingestion scenario pipelines** (S1–S4), **one composition pipeline**, **one try-on pipeline**, and **one matching/recommendation pipeline**. Each is documented below with full data flow.

---

## Pipeline 1 — S1: Single Flat Lay Ingestion

**Trigger:** `scene_type == "flat_single"` — no people detected, ≤1 garment visible flat on surface.

**Entry:** `POST /api/upload` → Background task → `process_single_flat_lay()`

```
Input: Image file (any format, AVIF via PIL fallback)
  ↓
storage_service.save_upload()       → data/storage/uploads/{uuid}.png
  ↓
storage_service.load_image()        → BGR numpy array
  ↓
face_blur.blur_faces()              → (no-op for flat lays, applied anyway)
  ↓
scene_classifier.classify_scene()   → "flat_single" (0 persons, ≤1 garment)
  ↓
create_job(status="queued")         → wardrobe.db jobs table
  ↓
[BACKGROUND TASK]
  ↓
yolo_detector.detect_flat_lay_garments()
  ├── YOLO11-seg (primary, class-agnostic, skip class 0 person)
  └── Otsu threshold + contour CV (fallback if YOLO finds nothing)
  ↓
sam2_segmenter.refine_mask_from_polygon()   → GrabCut boundary refinement
  ↓
sam2_segmenter.extract_transparent_crop()  → RGBA numpy array
  ↓
storage_service.save_crop_rgba()    → data/storage/crops/{item_id}.png
  ↓
extract_dominant_colors(rgba)       → K-Means in OKLCH, 3 colors with weights
  ↓
siglip_tagger.extract_visual_features()
  ├── Color name tagging (13-color map)
  ├── Aspect ratio shape tagging (tall/wide/square)
  ├── Laplacian texture frequency (solid/patterned)
  └── 256-d heuristic embedding (12×12 thumbnail + color features)
  ↓
gemini_client.analyze_garment(tags, colors, aspect_ratio, image_bytes)
  ├── Gemini 1.5 Flash multimodal API (image → structured JSON)
  └── Offline rule engine fallback (aspect ratio + layer_hint rules)
  ↓
Output fields: {garment_type, fit, material, construction, pattern, subtype,
               brand, style, occasion, season, archetype, layering_role,
               pairing_suggestions}
  ↓
vector_store.add_item(item_id, embedding)  → data/vector/embeddings.json
  ↓
insert_wardrobe_item(item_id, item_data)   → wardrobe.db wardrobe_items table
  ↓
align_item() [best-effort, inside insert_wardrobe_item]
  └── alignment.align_to_canvas()  → data/storage/aligned/{item_id}.png
  ↓
update_job(status="completed", result=[item_data])

Output: {id, garment_type, colors, tags, image_path, aligned_image_path, ...}
Storage: uploads/, crops/, aligned/, wardrobe.db, embeddings.json
Frontend: polls GET /api/job/{id}, then loads wardrobe
```

---

## Pipeline 2 — S2: Multi Flat Lay Ingestion

**Trigger:** `scene_type == "flat_multi"` — no people detected, multiple garments visible.

**Entry:** `POST /api/upload` → Sync detection → `POST /confirm-items` → Background ingestion

```
Input: Image file
  ↓
scene_classifier → "flat_multi" (0 persons, >1 garments)
  ↓
create_job(status="queued")
  ↓
[SYNC] detect_multi_flat_lay(img_path, job_id)
  ↓
yolo_detector.detect_flat_lay_garments()   → list of garment detections
  ↓
hero_ranker (S2 only): ranks garments by salience/area
  ↓
Generate bounding box preview crops for each detection
  ↓
upload_cache.set(job_id, {img_path, detections})   → in-memory TTL cache
  ↓
update_job(status="requires_confirmation", detected_items=[list])
  ↓
[USER CONFIRMS VIA FRONTEND]
  ↓
POST /confirm-items {job_id, confirmed_indices}
  ↓
[BACKGROUND TASK] ingest_confirmed_multi_items(job_id, confirmed_indices)
  ↓
For each confirmed garment index:
  → sam2_segmenter.refine_mask_from_polygon()
  → extract_transparent_crop()
  → save_crop_rgba()
  → extract_dominant_colors()
  → siglip_tagger.extract_visual_features()
  → gemini_client.analyze_garment()
  → vector_store.add_item()
  → insert_wardrobe_item()
  → align_item()
  ↓
update_job(status="completed", result=[items])

Output: Multiple wardrobe items, one per confirmed garment
Storage: uploads/, crops/, aligned/, wardrobe.db, embeddings.json
```

---

## Pipeline 3 — S3: Single Worn Outfit Ingestion

**Trigger:** `scene_type == "single_person"` — exactly 1 person wearing clothes.

**Entry:** `POST /api/upload` → Background task → `process_single_worn_outfit()`

```
Input: Image file with one person
  ↓
scene_classifier → "single_person" (1 person detected)
  ↓
[BACKGROUND TASK] process_single_worn_outfit(img_path)
  ↓
face_blurrer.blur_faces()           → privacy protection
  ↓
yolo_detector.detect_people()       → person bounding box + polygon
  ↓
[Take largest person box]
  ↓
Create person_mask (binary) from YOLO polygon via cv2.fillPoly()
  ↓
human_clothing_parser.parse_clothing_layers(blurred_img, person_mask, box)
  ├── SCHP CE2P semantic parsing (ResNet-101)
  │   ├── schp/preprocess.py     → normalize to 512×512
  │   ├── schp/inference.py      → PyTorch forward pass
  │   ├── schp/postprocess.py    → argmax + resize to original
  │   └── schp/labels.py         → 20 LIP class labels
  ├── semantic_mapper.py         → LIP → {upper, lower, shoes} categories
  ├── garment_mask_builder.py    → binary masks per category
  ├── mask_cleanup.py            → morphological ops, min area filter
  ├── garment_refiner.py         → GrabCut boundary refinement
  └── occlusion_repair.py        → inpaints occluded areas
  ↓
For each garment layer (upper/lower/shoes):
  ├── Skip if too small (<25×25px for shoes)
  ├── sam2_segmenter.refine_mask_from_polygon()
  ├── extract_transparent_crop()
  ├── save_crop_rgba()
  ├── extract_dominant_colors()
  ├── siglip_tagger.extract_visual_features()
  ├── gemini_client.analyze_garment(layer_hint=layer_type)
  ├── Force garment_type to match layer_type
  ├── vector_store.add_item()
  ├── insert_wardrobe_item()
  └── align_item()
  ↓
update_job(status="completed", result=[items])

Output: 2–4 wardrobe items (upper, lower, optional shoes)
Storage: uploads/, crops/, aligned/, wardrobe.db, embeddings.json
```

---

## Pipeline 4 — S4: Group Photo Ingestion

**Trigger:** `scene_type == "group_photo"` — 2+ people detected.

**Entry:** `POST /api/upload` → Stage 1 (sync person detection) → `POST /select-person` → Stage 2

### Stage 1: Person Detection

```
Input: Group photo
  ↓
scene_classifier → "group_photo" (>1 person)
  ↓
[SYNC] detect_group_photo(img_path, job_id)
  ↓
face_blurrer.blur_faces()
  ↓
Save blurred image as display_{job_id}.jpg
  ↓
yolo_detector.detect_people()      → list of person {box, polygon, confidence}
  ↓
upload_cache.set("group_job_{job_id}", {img_path, cached_people})
  ↓
update_job(status="requires_selection", detected_items=[ui_people])
  ↓
Return: {image_url, width, height, people: [{id, box, polygon}]}

Frontend: renders SVG polygon overlay on blurred image,
         user hovers to highlight, clicks to select a person
```

### Stage 2a: SCHP Fine Parser (default)

```
POST /select-person → find_clicked_person() → person_idx
  ↓
[BACKGROUND TASK] ingest_selected_group_person(job_id, person_idx)
  ↓
Load original image + blur faces
  ↓
Recreate person mask from cached polygon
  ↓
cutout_extractor.extract_person_cutout()
  └── GrabCut or SegFormer-based RGBA person PNG
  ↓
fine_parser.parse_granular_clothing_layers()
  ├── 8-stage granular body parsing
  ├── SCHP CE2P inference on person crop
  ├── semantic_mapper for detailed labels
  ├── {top_garment, bottom_garment, left_shoe, right_shoe, hat, bag, accessory, ...}
  └── Saves RGBA crops per part
  ↓
For each ingestible part (ingest=True):
  ├── Load RGBA crop from fine parser output
  ├── save_crop_rgba() → permanent storage
  ├── extract_dominant_colors()
  ├── siglip_tagger.extract_visual_features()
  ├── gemini_client.analyze_garment(layer_hint=label_type)
  ├── Force garment_type to match label_type
  ├── vector_store.add_item()
  └── insert_wardrobe_item()
  ↓
update_job(status="completed", result=[{cutout, parsed_parts, ingested_items}])
upload_cache.delete()
```

### Stage 2b: SegFormer Parser (preferred)

```
POST /select-person/segformer → same as above BUT:
  ↓
Check model_registry.get_status()["segformer"] == "warm"
  ├── If warm: segformer_parser.parse_clothing_layers()
  │   ├── SegFormer-B2 (mattmdjaga/segformer_b2_clothes)
  │   ├── Classes: background, hat, hair, sunglasses, upper-clothes, skirt,
  │   │          pants, dress, belt, left/right shoe, face, left/right leg,
  │   │          left/right arm, bag, scarf
  │   └── build_blocked_mask() suppresses other persons
  └── If cold: falls back to SCHP fine parser
  ↓
(Same ingestion loop as Stage 2a)
```

### Stage 2c: Gemini Parser (direct cutout)

```
POST /select-person/gemini
  ↓
Crops person region from original image
  ↓
For each category (top, bottom, shoes):
  └── extract_cutout_rgba(person_crop, category_hint=hint)
       ├── Gemini 2.5 Flash / 3.1 Preview / 3.0 Pro (cascade)
       └── Returns RGBA PNG bytes with garment isolated
  ↓
(Same metadata + storage loop)
```

---

## Pipeline 5 — Gemini Direct Upload (Fast Path)

**Trigger:** `POST /api/upload/gemini` or `/upload/gemini-stage`

```
Input: Garment image + optional category_hint (hat/top/bottom/shoes)
  ↓
If people detected → route to S4 group photo (gemini-stage)
  ↓
extract_cutout_rgba(file_bytes, category_hint=hint_text)
  ├── Gemini 2.5 Flash primary: "isolate the [category] as transparent PNG"
  ├── Gemini 3.1 Preview fallback
  ├── Gemini 3.0 Pro fallback
  └── Imagen 4.0 fallback
  ↓
Returns: rgba_bytes (PNG), gemini_meta {source_model, cached}
  ↓
save RGBA crop → data/storage/crops/gem_{id}.png
  ↓
extract_dominant_colors()
  ↓
rough_tags from color brightness (dark/light/midtone)
  ↓
gemini_client.analyze_garment(rough_tags, colors, aspect_ratio, image_bytes)
  ↓
Override garment_type with category_hint if provided
  ↓
insert_wardrobe_item()
  ↓
resolve_composer_category() + align_item()
  ↓
Return: {id, item, crop_url, composer_category, gemini: {source_model, cached, cutout_area_ratio}}
```

---

## Pipeline 6 — Outfit Composer

**Purpose:** Normalizes garment crops to 1024×1024 canvas for stacking without a mannequin.

```
Input: wardrobe_item with image_path + garment_type/subtype
  ↓
resolve_composer_category(garment_type, subtype)
  → "hat" | "top" | "bottom" | "shoes" | None
  ↓
align_to_canvas(rgba_source, category, item_id)
  ↓
_trim_alpha_components()      ← remove stray alpha islands
  ↓
_alpha_bbox()                 ← tight crop to visible pixels
  ↓
_solve_scale()                ← fit to slot dimensions
  │
  ├── hat:    y=45,  size=145px height, cap=280px width
  ├── top:    y=185, size=315px height, cap=420px width
  ├── bottom: y=430, size=390px height, cap=360px width, min_width=300px
  └── shoes:  y=805, size=145px height, cap=340px width
  ↓
canvas.alpha_composite(resized, (centered_x, slot_y))
  ↓
Save to data/storage/aligned/{item_id}.png

Frontend: stacks 4 PNG layers (hat/top/bottom/shoes) by z-index
```

---

## Pipeline 7 — Try-On Compositing

**Trigger:** `POST /api/tryon/composite` (wardrobe garment) or `/api/tryon/ecommerce` (product URL)

```
Input: user_photo + garment_id (or product_image)
  ↓
Get aligned PNG for garment (1024×1024)
  ↓
composite_tryon(user_bytes, garment_rgba_bytes, category_hint)
  ├── Gemini 2.5 Flash: "composite this garment onto this person photo"
  ├── Gemini 3.1 / 3.0 fallback
  └── _composite_offline(): scale garment, overlay with alpha blending
  ↓
Identity preservation (ecommerce mode):
  └── _extract_face_region() + _blend_face_onto_composite()
  ↓
Save to data/storage/tryon/{id}.png
  ↓
Return: {id, image_url, offline, identity_preserved}
```

---

## Pipeline 8 — Matching & Recommendations

**Trigger:** Various `POST /api/matching/*` endpoints + `GET /api/wardrobe/{id}/similar`

```
Text Search:
  query → haystack match (subtype/brand/style/material/tags)
       + optional Gemini text embedding (text-embedding-004)
  → ranked list

Similarity Search (hybrid):
  item_id → vector cosine (35%) + category complement (25%) + OKLCH harmony (25%) + base (15%)
  → ranked list

Finish My Fit:
  locked_item_id → per complement category pool
  → color harmony (40%) + vector cosine (30%) + style match (20%) + base (10%)
  → categorized suggestions + optional Gemini style name

Style Outfit:
  text prompt → text search + category scoring
  → one item per target category (top/bottom/shoes)

Color Harmony (API):
  item_id → score_color_harmony() for all other items
  → OKLCH hue-angle analysis (monochromatic/analogous/triadic/complementary)
```

---

## Pipeline 9 — Seed & Wipe

**Trigger:** `POST /api/composer/seed` or `POST /api/seed`

```
seed_closet(per_category=3, wipe=True)
  ↓
Optional: wipe_closet() → delete all DB rows + crop/aligned files
  ↓
For each category (hat, top, bottom, shoes), per_category times:
  └── gemini_image.generate_garment_image(category)
       ├── Gemini 2.5 Flash: "generate a photorealistic {category} product image"
       ├── Fallback: Gemini 3.1 / 3.0
       └── Fallback: Imagen 4.0
  ↓
extract_cutout_rgba() on generated image
  ↓
Standard Gemini cutout ingestion flow (_ingest_gemini_bytes)
  ↓
insert_wardrobe_item() + align_item()
  ↓
Return: {seeded_count, errors, categories}
```

---

## Pipeline Summary Table

| Pipeline | Scene Type | Input | Models | Background? | Output |
|----------|-----------|-------|--------|-------------|--------|
| S1 Flat Single | flat_single | 1 garment image | YOLO11, GrabCut, Gemini | Yes | 1 wardrobe item |
| S2 Multi Flat | flat_multi | multi-garment image | YOLO11, GrabCut, Gemini | Yes (after confirm) | N wardrobe items |
| S3 Single Worn | single_person | 1 person wearing clothes | YOLO11, SCHP, GrabCut, Gemini | Yes | 2-4 wardrobe items |
| S4 Group Photo | group_photo | 2+ people in photo | YOLO11, SCHP/SegFormer/Gemini | Yes (stage 2) | N items from selected person |
| Gemini Direct | any | product image | Gemini multimodal | No | 1 wardrobe item |
| Composer | — | wardrobe items | Pillow/OpenCV (no ML) | No | 4×1024×1024 PNGs |
| Try-On | — | user photo + garment | Gemini image gen | No | composite PNG |
| Matching | — | query/item | Vector cosine, OKLCH | No | ranked list |
| Seed | — | none (generative) | Gemini image gen | No | N starter items |
