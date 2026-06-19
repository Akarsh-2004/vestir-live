import uuid
from pathlib import Path
from typing import List, Dict, Any
from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.detectors.duplicate_filter import suppress_duplicates
from pipeline_next.analysis.hero_ranker import rank_items_by_salience
from pipeline_next.detectors.sam2_segmenter import sam2_segmenter
from pipeline_next.analysis.gemini_analyzer import gemini_analyzer
from pipeline_next.parsing.garment_cleanup import cleanup_rgba_crop
from pipeline_next.services.storage_service import storage_service
from pipeline_next.services.cache import upload_cache
from pipeline_next.services.vector_store import vector_store
from pipeline_next.database.storage import update_job, insert_wardrobe_item

def detect_multi_flat_lay(img_path: Path, job_id: str) -> List[Dict[str, Any]]:
    """
    S2 Stage 1: Detects, suppresses duplicates, ranks garments, and generates transparent previews.
    """
    img = storage_service.load_image(img_path)

    garments = yolo_detector.detect_flat_lay_garments(img)
    filtered_garments = suppress_duplicates(garments, iou_threshold=0.4)
    ranked_garments = rank_items_by_salience(filtered_garments, img.shape)

    detected_items = []
    cached_data = []

    for i, garment in enumerate(ranked_garments):
        box = garment["box"]
        polygon = garment["polygon"]

        mask = sam2_segmenter.refine_mask_from_polygon(img, polygon)
        cropped_rgba = sam2_segmenter.extract_transparent_crop(img, mask, box)
        cleaned_rgba = cleanup_rgba_crop(cropped_rgba, label="top_garment")

        preview_id = f"preview_{job_id}_{i}"
        preview_path = storage_service.save_crop_rgba(cleaned_rgba, preview_id)

        item_preview = {
            "index": i,
            "preview_id": preview_id,
            "confidence": garment["confidence"],
            "box": box,
            "image_url": storage_service.get_relative_path(preview_path),
            "salience_score": garment.get("salience_score", 0.5)
        }
        detected_items.append(item_preview)

        cached_data.append({
            "box": box,
            "polygon": polygon,
            "mask": mask.tolist(),
            "preview_path": preview_path,
        })

    upload_cache.set(f"job_data_{job_id}", {
        "img_path": img_path,
        "cached_items": cached_data
    })

    update_job(
        job_id=job_id,
        status="requires_confirmation",
        scene_type="flat_multi",
        detected_items=detected_items
    )

    return detected_items

def ingest_confirmed_multi_items(job_id: str, confirmed_indices: List[int]) -> List[Dict[str, Any]]:
    """
    S2 Stage 2: Ingests only the items confirmed by the user.
    """
    job_cache = upload_cache.get(f"job_data_{job_id}")
    if not job_cache:
        raise ValueError(f"Cache expired or not found for job: {job_id}")

    img_path = job_cache["img_path"]
    cached_items = job_cache["cached_items"]
    img = storage_service.load_image(img_path)

    ingested_items = []

    for idx in confirmed_indices:
        if idx >= len(cached_items):
            continue

        cached_item = cached_items[idx]
        box = cached_item["box"]
        polygon = cached_item["polygon"]

        mask = sam2_segmenter.refine_mask_from_polygon(img, polygon)
        cropped_rgba = sam2_segmenter.extract_transparent_crop(img, mask, box)
        cleaned_rgba = cleanup_rgba_crop(cropped_rgba, label="top_garment")

        item_id = f"item_{uuid.uuid4().hex[:8]}"
        crop_path = storage_service.save_crop_rgba(cleaned_rgba, item_id)
        fashion_meta = gemini_analyzer.analyze_garment(cleaned_rgba, layer_hint="upper")

        dominant_colors = fashion_meta.get("colors", [])
        tags = list(fashion_meta.get("tags", []))
        embedding_keywords = list(fashion_meta.get("embedding_keywords", []))

        item_data = {
            "id": item_id,
            "colors": dominant_colors,
            "tags": list(set(tags + [fashion_meta.get("subtype", "garment"), fashion_meta.get("material", "cotton")])),
            "image_path": storage_service.get_relative_path(crop_path),
            "scene_type": "flat_multi",
            **fashion_meta
        }

        vector_store.add_item(item_id, ", ".join(embedding_keywords))
        insert_wardrobe_item(item_id, item_data)
        ingested_items.append(item_data)

        try:
            temp_path = cached_item["preview_path"]
            if temp_path.exists():
                temp_path.unlink()
        except Exception:
            pass

    update_job(
        job_id=job_id,
        status="completed",
        result=ingested_items
    )

    upload_cache.delete(f"job_data_{job_id}")

    return ingested_items
