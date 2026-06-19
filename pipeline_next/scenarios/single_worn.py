import logging
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

logger = logging.getLogger("VestirAI.SingleWorn")

from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.detectors.face_blur import face_blurrer
from pipeline_next.parsing.cutout_extractor import cutout_extractor
from pipeline_next.config import settings
from pipeline_next.parsing.fashn_gemini_parser import parse_worn_person_garments
from pipeline_next.parsing.gemini_segmenter import process_worn_image
from pipeline_next.vestir_addon.crop_payload import load_part_crop_rgba
from pipeline_next.services.storage_service import storage_service
from pipeline_next.services.vector_store import vector_store
from pipeline_next.database.storage import insert_wardrobe_item


def _wardrobe_items_from_garment_parts(
    garment_parts: List[Dict[str, Any]],
    *,
    scene_type: str,
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    ingested_items: List[Dict[str, Any]] = []
    for part in garment_parts:
        if not part.get("ingest", True):
            continue
        cleaned_rgba = load_part_crop_rgba(part)
        if cleaned_rgba is None:
            continue

        fashion_meta = dict(part.get("fashion_meta") or {})
        item_id = f"item_{uuid.uuid4().hex[:8]}"
        crop_path = storage_service.save_crop_rgba(cleaned_rgba, item_id)
        dominant_colors = fashion_meta.get("colors", [])
        tags = list(fashion_meta.get("tags", []))
        embedding_keywords = list(fashion_meta.get("embedding_keywords", []))

        item_data = {
            "id": item_id,
            "colors": dominant_colors,
            "tags": list(set(tags + [fashion_meta.get("subtype", "garment"), fashion_meta.get("material", "cotton")])),
            "image_path": storage_service.get_relative_path(crop_path),
            "scene_type": scene_type,
            "user_id": user_id,
            "wardrobe_id": wardrobe_id or "main",
            **fashion_meta,
        }
        vector_store.add_item(item_id, ", ".join(embedding_keywords))
        insert_wardrobe_item(item_id, item_data)
        ingested_items.append(item_data)
    return ingested_items


def process_single_worn_outfit(
    img_path: Path,
    scene_type: str = "single_person",
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    S3 Ingestion Pipeline:
    YOLO person bbox → FASHN parse → Gemini metadata (or Gemini segmenter fallback).
    """
    img = storage_service.load_image(img_path)
    blurred_img, _ = face_blurrer.blur_faces(img)

    people = yolo_detector.detect_people(img, conf_threshold=0.15)
    if not people:
        from pipeline_next.scenarios.single_flat import process_single_flat_lay

        logger.info("S3: no person detected — falling back to flat-lay ingest")
        item = process_single_flat_lay(
            img_path,
            scene_type=scene_type,
            user_id=user_id,
            wardrobe_id=wardrobe_id,
        )
        return [item]

    person = max(people, key=lambda x: (x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]))
    box = person["box"]
    polygon = person["polygon"]
    job_id = f"worn_{uuid.uuid4().hex[:8]}"

    cutout_extractor.extract_person_cutout(
        blurred_img,
        box,
        polygon,
        job_id,
        0,
    )

    if settings.fashn_gemini_parse:
        garment_parts = parse_worn_person_garments(
            blurred_img,
            job_id=job_id,
            person_idx=0,
            person_bbox=box,
        )
    else:
        garment_parts = process_worn_image(
            image_rgb=blurred_img,
            job_id=job_id,
            person_idx=0,
            crops_dir=storage_service.crops_dir,
        )
    if not garment_parts:
        raise ValueError("Gemini could not identify any garments on the worn outfit.")

    return _wardrobe_items_from_garment_parts(
        garment_parts,
        scene_type=scene_type,
        user_id=user_id,
        wardrobe_id=wardrobe_id,
    )
