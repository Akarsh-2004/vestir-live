import uuid
import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.detectors.face_blur import face_blurrer
from pipeline_next.services.storage_service import storage_service
from pipeline_next.services.cache import upload_cache
from pipeline_next.services.vector_store import vector_store
from pipeline_next.database.storage import apply_job_scope, update_job, insert_wardrobe_item

logger = logging.getLogger("VestirAI.GroupPhoto")

def detect_group_photo(img_path: Path, job_id: str) -> Dict[str, Any]:
    """
    S4 Stage 1: Detects all people, generates contour coordinates, and caches.
    Marks job as 'requires_selection'.
    """
    img = storage_service.load_image(img_path)
    h, w = img.shape[:2]
    
    # Run face blur for display safety
    blurred_img, face_count = face_blurrer.blur_faces(img)
    
    # Save blurred version for display on canvas
    display_id = f"display_{job_id}"
    display_path = storage_service.crops_dir / f"{display_id}.jpg"
    cv2.imwrite(str(display_path), blurred_img)
    
    # Detect people using YOLO
    people = yolo_detector.detect_people(img)
    
    # Construct persons list for UI representation
    ui_people = []
    cached_people = []
    
    for i, person in enumerate(people):
        ui_people.append({
            "id": i,
            "confidence": person["confidence"],
            "box": person["box"],
            "polygon": person["polygon"]
        })
        cached_people.append({
            "box": person["box"],
            "polygon": person["polygon"]
        })
        
    # Cache original image and people details
    upload_cache.set(f"group_job_{job_id}", {
        "img_path": img_path,
        "cached_people": cached_people
    })
    
    result_data = {
        "width": w,
        "height": h,
        "image_url": storage_service.get_relative_path(display_path),
        "people": ui_people
    }
    
    update_job(
        job_id=job_id,
        status="requires_selection",
        scene_type="group_photo",
        detected_items=ui_people
    )
    
    return result_data

def find_clicked_person(job_id: str, click_x: float, click_y: float) -> Optional[int]:
    """
    Finds which cached person's polygon contains the clicked coordinate (x, y).
    Uses standard OpenCV pointPolygonTest (Point-in-Polygon).
    """
    job_cache = upload_cache.get(f"group_job_{job_id}")
    if not job_cache:
        return None
        
    cached_people = job_cache["cached_people"]
    
    for idx, person in enumerate(cached_people):
        poly = np.array(person["polygon"], dtype=np.float32)
        if len(poly) < 3:
            continue
            
        # Check if point is inside or on the contour boundary
        dist = cv2.pointPolygonTest(poly, (click_x, click_y), False)
        if dist >= 0:
            return idx
            
    return None

def _ingest_selected_person_worn(
    job_id: str,
    person_idx: int,
    *,
    item_id_prefix: str = "item",
    extra_tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """S4 Stage 2: CutoutExtractor person isolation → FASHN→Gemini (or Gemini segmenter)."""
    from pipeline_next.config import settings
    from pipeline_next.parsing.cutout_extractor import cutout_extractor
    from pipeline_next.parsing.fashn_gemini_parser import parse_worn_person_garments
    from pipeline_next.parsing.gemini_segmenter import process_worn_image
    from pipeline_next.vestir_addon.crop_payload import load_part_crop_rgba

    job_cache = upload_cache.get(f"group_job_{job_id}")
    if not job_cache:
        raise ValueError(f"Cache expired or not found for group job: {job_id}")

    img_path = job_cache["img_path"]
    cached_people = job_cache["cached_people"]

    if person_idx >= len(cached_people):
        raise ValueError(f"Invalid person index: {person_idx}")

    person = cached_people[person_idx]
    box = person["box"]
    polygon = person["polygon"]

    img = storage_service.load_image(img_path)
    blurred_img, _ = face_blurrer.blur_faces(img)

    logger.info("[S4 Stage 2] Extracting person cutout for person %s...", person_idx)
    cutout_result = cutout_extractor.extract_person_cutout(
        blurred_img,
        box,
        polygon,
        job_id,
        person_idx,
    )

    h, w = blurred_img.shape[:2]
    person_mask = np.zeros((h, w), dtype=np.uint8)
    poly_pts = np.array(polygon, dtype=np.int32)
    if len(poly_pts) > 0:
        cv2.fillPoly(person_mask, [poly_pts], 255)

    if settings.fashn_gemini_parse:
        garment_parts = parse_worn_person_garments(
            blurred_img,
            job_id=job_id,
            person_idx=person_idx,
            person_bbox=box,
            person_mask=person_mask,
        )
        parser_used = "fashn_gemini"
    else:
        garment_parts = process_worn_image(
            image_rgb=blurred_img,
            job_id=job_id,
            person_idx=person_idx,
            crops_dir=storage_service.crops_dir,
            person_bbox=box,
        )
        parser_used = "gemini_segmenter"
    if not garment_parts:
        raise ValueError("Could not extract any garments from selected person.")

    ingested_ids: List[str] = []
    for part in garment_parts:
        if not part.get("ingest", True):
            continue
        cleaned_rgba = load_part_crop_rgba(part)
        if cleaned_rgba is None:
            continue

        fashion_meta = dict(part.get("fashion_meta") or {})
        item_id = f"{item_id_prefix}_{uuid.uuid4().hex[:8]}"
        crop_path = storage_service.save_crop_rgba(cleaned_rgba, item_id)
        dominant_colors = fashion_meta.get("colors", [])
        tags = list(fashion_meta.get("tags", [])) + list(extra_tags or [])
        embedding_keywords = list(fashion_meta.get("embedding_keywords", []))

        item_data = {
            "id": item_id,
            "colors": dominant_colors,
            "tags": list(set(tags + [fashion_meta.get("subtype", "garment"), fashion_meta.get("material", "cotton")])),
            "image_path": storage_service.get_relative_path(crop_path),
            "scene_type": "group_photo",
            **fashion_meta,
        }
        apply_job_scope(item_data, job_id)
        vector_store.add_item(item_id, ", ".join(embedding_keywords))
        insert_wardrobe_item(item_id, item_data)
        ingested_ids.append(item_id)

    result_data = {
        "cutout": cutout_result,
        "parsed_parts": garment_parts,
        "ingested_items": ingested_ids,
        "parser_used": parser_used,
    }

    update_job(job_id=job_id, status="completed", result=[result_data])
    upload_cache.delete(f"group_job_{job_id}")
    return result_data


def ingest_selected_group_person(job_id: str, person_idx: int) -> Dict[str, Any]:
    """S4 Stage 2: selected person → Gemini segmenter garment parts."""
    return _ingest_selected_person_worn(
        job_id,
        person_idx,
        item_id_prefix="item",
        extra_tags=["group-photo"],
    )


def ingest_selected_group_person_segformer(job_id: str, person_idx: int) -> Dict[str, Any]:
    """S4 Stage 2 (segformer route): same Gemini segmenter garment flow; person cutout may use SegFormer."""
    logger.info("SELECT_INGEST: job_id=%s, person_idx=%s", job_id, person_idx)
    result = _ingest_selected_person_worn(
        job_id,
        person_idx,
        item_id_prefix="seg",
        extra_tags=["segformer-selected-person"],
    )
    result["segformer_selected_person"] = True
    return result


def ingest_selected_group_person_gemini(job_id: str, person_idx: int) -> Dict[str, Any]:
    """S4 Stage 2 (gemini route): selected person → process_worn_image."""
    result = _ingest_selected_person_worn(
        job_id,
        person_idx,
        item_id_prefix="gem",
        extra_tags=["gemini-selected-person"],
    )
    result["gemini_selected_person"] = True
    return result
