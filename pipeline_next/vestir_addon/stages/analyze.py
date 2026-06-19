import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from pipeline_next.detectors.duplicate_filter import suppress_duplicates
from pipeline_next.detectors.face_blur import face_blurrer
from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.database.storage import create_job, update_job
from pipeline_next.vestir_addon.staging_store import (
    cache_key,
    get_addon_job_cache,
    touch_addon_job_cache,
)
from pipeline_next.services.storage_service import storage_service
from pipeline_next.vestir_addon.mappers import map_people_for_ui
from pipeline_next.vestir_addon.schemas import AddonJobStatus

logger = logging.getLogger("VestirAI.AddonAnalyze")

def begin_upload(
    img_path: Path,
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
) -> str:
    """Create job + cache entry only — returns immediately for async analyze."""
    job_id = uuid.uuid4().hex[:12]
    create_job(
        job_id,
        status=AddonJobStatus.QUEUED.value,
        scene_type="vestir_addon",
        user_id=user_id,
        wardrobe_id=wardrobe_id or "main",
    )
    touch_addon_job_cache(
        job_id,
        {
            "img_path": img_path,
            "cached_people": [],
            "display_path": None,
            "person_idx": None,
        },
    )
    return job_id


def begin_live_scan(
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
    *,
    vision_only: Optional[bool] = None,
) -> str:
    """Create a live wardrobe rail scan session job (no initial image)."""
    job_id = uuid.uuid4().hex[:12]
    if vision_only is None:
        from pipeline_next.config import settings

        vision_only = settings.live_scan_vision_only
    from pipeline_next.config import settings as cfg
    create_job(
        job_id,
        status=AddonJobStatus.QUEUED.value,
        scene_type="live_scan",
        user_id=user_id,
        wardrobe_id=wardrobe_id or "main",
    )
    touch_addon_job_cache(
        job_id,
        {
            "upload_mode": "live_scan",
            "vision_only": bool(vision_only),
            "sam_crops": cfg.live_scan_sam_crops,
            "gemini_on_capture": cfg.live_scan_gemini_on_capture and not vision_only,
            "tap_selections": {},
            "cached_people": [],
            "display_path": None,
            "person_idx": None,
        },
    )
    return job_id


def run_analyze_for_job(job_id: str) -> Dict[str, Any]:
    """Stage 1: detect people, blur faces, route single vs multi-person (CPU-heavy)."""
    job_cache = get_addon_job_cache(job_id)
    if not job_cache:
        raise ValueError(f"Cache expired or not found for addon job: {job_id}")

    img_path = job_cache.get("img_path")
    if not img_path:
        raise ValueError(f"No image path for addon job: {job_id}")

    img = storage_service.load_image(img_path)
    h, w = img.shape[:2]
    blurred_img, _ = face_blurrer.blur_faces(img)

    display_id = f"addon_display_{job_id}"
    display_path = storage_service.crops_dir / f"{display_id}.jpg"
    cv2.imwrite(str(display_path), blurred_img)

    people = yolo_detector.detect_people(img, conf_threshold=0.15)
    cached_people = [{"box": p["box"], "polygon": p["polygon"]} for p in people]
    ui_people = map_people_for_ui(people)
    logger.info("Addon analyze job %s: detected %d person(s)", job_id, len(people))

    job_cache.update(
        {
            "cached_people": cached_people,
            "display_path": display_path,
            "width": w,
            "height": h,
        }
    )
    touch_addon_job_cache(job_id, job_cache)

    if len(people) == 0:
        garments = suppress_duplicates(
            yolo_detector.detect_flat_lay_garments(img),
            iou_threshold=0.4,
        )
        logger.info("Addon analyze job %s: no person — trying flat-lay (%d garment(s))", job_id, len(garments))
        if not garments:
            error = (
                "No person or clothing item detected. "
                "Upload a worn outfit photo or a flat-lay garment image."
            )
            update_job(
                job_id=job_id,
                status=AddonJobStatus.FAILED.value,
                scene_type="vestir_addon",
                error=error,
            )
            return {
                "job_id": job_id,
                "status": AddonJobStatus.FAILED,
                "people": ui_people,
                "image_url": storage_service.get_relative_path(display_path),
                "width": w,
                "height": h,
                "error": error,
            }

        job_cache["upload_mode"] = "flat_lay"
        job_cache["cached_garments"] = [
            {"box": g["box"], "polygon": g["polygon"]} for g in garments
        ]
        touch_addon_job_cache(job_id, job_cache)
        update_job(job_id=job_id, status=AddonJobStatus.PARSING.value, scene_type="vestir_addon")
        return {
            "job_id": job_id,
            "status": AddonJobStatus.PARSING,
            "people": ui_people,
            "image_url": storage_service.get_relative_path(display_path),
            "width": w,
            "height": h,
            "upload_mode": "flat_lay",
        }

    if len(people) == 1:
        person_idx = 0
        cache = get_addon_job_cache(job_id) or {}
        cache["person_idx"] = person_idx
        touch_addon_job_cache(job_id, cache)
        update_job(job_id=job_id, status=AddonJobStatus.PARSING.value, scene_type="vestir_addon")
        return {
            "job_id": job_id,
            "status": AddonJobStatus.PARSING,
            "people": ui_people,
            "image_url": storage_service.get_relative_path(display_path),
            "width": w,
            "height": h,
            "auto_person_idx": person_idx,
        }

    update_job(
        job_id=job_id,
        status=AddonJobStatus.REQUIRES_SELECTION.value,
        scene_type="vestir_addon",
        detected_items=[p.model_dump() for p in ui_people],
    )
    return {
        "job_id": job_id,
        "status": AddonJobStatus.REQUIRES_SELECTION,
        "people": ui_people,
        "image_url": storage_service.get_relative_path(display_path),
        "width": w,
        "height": h,
    }


def analyze_upload(img_path: Path) -> Dict[str, Any]:
    """Synchronous analyze (tests/legacy). Prefer begin_upload + run_analyze_for_job."""
    job_id = begin_upload(img_path)
    return run_analyze_for_job(job_id)


def find_clicked_person(job_id: str, click_x: float, click_y: float) -> Optional[int]:
    job_cache = get_addon_job_cache(job_id)
    if not job_cache:
        return None
    cached_people = job_cache.get("cached_people", [])
    for idx, person in enumerate(cached_people):
        poly = person.get("polygon", [])
        if len(poly) < 3:
            continue
        import numpy as np

        poly_arr = np.array(poly, dtype=np.float32)
        dist = cv2.pointPolygonTest(poly_arr, (click_x, click_y), False)
        if dist >= 0:
            return idx
    return None


def select_person(
    job_id: str,
    person_idx: Optional[int] = None,
    click_x: Optional[float] = None,
    click_y: Optional[float] = None,
) -> Dict[str, Any]:
    job_cache = get_addon_job_cache(job_id)
    if not job_cache:
        raise ValueError(f"Cache expired or not found for addon job: {job_id}")

    if person_idx is None and click_x is not None and click_y is not None:
        person_idx = find_clicked_person(job_id, click_x, click_y)
    if person_idx is None:
        raise ValueError("Could not resolve person selection")

    cached_people = job_cache.get("cached_people", [])
    if person_idx >= len(cached_people):
        raise ValueError(f"Invalid person index: {person_idx}")

    job_cache["person_idx"] = person_idx
    touch_addon_job_cache(job_id, job_cache)
    update_job(job_id=job_id, status=AddonJobStatus.PARSING.value)
    return {"job_id": job_id, "status": AddonJobStatus.PARSING, "person_idx": person_idx}
