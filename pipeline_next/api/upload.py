import io
import logging
import uuid
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, BackgroundTasks, HTTPException, Request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline_next.config import settings
from pipeline_next.detectors.scene_classifier import scene_classifier
from pipeline_next.scenarios.single_flat import process_single_flat_lay
from pipeline_next.scenarios.multi_flat import detect_multi_flat_lay
from pipeline_next.scenarios.single_worn import process_single_worn_outfit
from pipeline_next.scenarios.group_photo import detect_group_photo
from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.services.storage_service import storage_service
from pipeline_next.api.deps import optional_user_id
from pipeline_next.database.storage import create_job, get_job, update_job, insert_wardrobe_item

# Gemini-only fast path
from pipeline_next.composer.gemini_image import (
    GeminiImageError,
    extract_cutout_rgba,
    cutout_area_ratio,
)
from pipeline_next.analysis.gemini_analyzer import gemini_analyzer
from pipeline_next.parsing.garment_cleanup import cleanup_rgba_crop
from pipeline_next.services.vector_store import vector_store
from pipeline_next.composer.alignment import resolve_composer_category
from pipeline_next.vision.face_blur import blur_faces

router = APIRouter(prefix="/api", tags=["Upload"])

def run_s1_background(img_path: Path, job_id: str):
    try:
        update_job(job_id=job_id, status="processing")
        job = get_job(job_id) or {}
        item = process_single_flat_lay(
            img_path,
            scene_type="flat_single",
            user_id=job.get("user_id"),
            wardrobe_id=job.get("wardrobe_id"),
        )
        update_job(job_id=job_id, status="completed", result=[item])
    except Exception as e:
        import traceback
        traceback.print_exc()
        update_job(job_id=job_id, status="failed", error=str(e))

def run_s3_background(img_path: Path, job_id: str):
    try:
        update_job(job_id=job_id, status="processing")
        job = get_job(job_id) or {}
        items = process_single_worn_outfit(
            img_path,
            scene_type="single_person",
            user_id=job.get("user_id"),
            wardrobe_id=job.get("wardrobe_id"),
        )
        update_job(job_id=job_id, status="completed", result=items)
    except Exception as e:
        import traceback
        traceback.print_exc()
        update_job(job_id=job_id, status="failed", error=str(e))

@router.post("/upload")
async def upload_image(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    parser_mode: Optional[str] = Form("auto"),
    wardrobe_id: Optional[str] = Form("main"),
):
    """Upload an image and automatically route to the appropriate pipeline."""
    try:
        # Read file bytes
        file_bytes = await file.read()
        
        # Save original upload to disk (validates size/type, raises ValueError)
        img_path = storage_service.save_upload(file_bytes, file.filename)
        
        # Load image into memory for classification
        img = storage_service.load_image(img_path)
        
        h, w = img.shape[:2]
        
        # Run Auto Scene Router
        scene_type, metadata, processed_img = scene_classifier.classify_scene(img)
        
        user_id = optional_user_id(request)
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        
        create_job(
            job_id=job_id,
            status="queued",
            scene_type=scene_type,
            original_image_path=storage_service.get_relative_path(img_path),
            user_id=user_id,
            wardrobe_id=wardrobe_id,
        )
        
        # Route scenario logic
        if scene_type == "flat_single":
            # Run S1 background pipeline
            background_tasks.add_task(run_s1_background, img_path, job_id)
            
        elif scene_type == "flat_multi":
            # Run S2 initial detection (sync/fast) to return preview confirmation coordinates immediately
            try:
                detect_multi_flat_lay(img_path, job_id)
            except Exception as e:
                update_job(job_id=job_id, status="failed", error=f"Multi flat-lay detection failed: {str(e)}")
                
        elif scene_type == "single_person":
            # Run S3 background pipeline
            background_tasks.add_task(run_s3_background, img_path, job_id)
            
        elif scene_type == "group_photo":
            # Run S4 initial detection (sync/fast) to display interactive canvas immediately
            try:
                detect_group_photo(img_path, job_id)
            except Exception as e:
                update_job(job_id=job_id, status="failed", error=f"Group photo detection failed: {str(e)}")
                
        return {
            "job_id": job_id,
            "scene_type": scene_type,
            "original_image_url": storage_service.get_relative_path(img_path),
            "dimensions": {"width": w, "height": h},
            "counts": {
                "faces": metadata["face_count"],
                "people": metadata["person_count"],
                "garments": metadata["garment_count"]
            }
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Image upload & routing failed.")

@router.post("/upload/bulk")
async def upload_images_bulk(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
):
    """
    Accepts multiple uploaded wardrobe images concurrently, auto-classifies
    and tracks separate pipeline jobs for each file in parallel.
    """
    import uuid
    
    responses = []
    
    for file in files:
        try:
            # Read file bytes
            file_bytes = await file.read()
            
            # Save original upload to disk
            img_path = storage_service.save_upload(file_bytes, file.filename)
            
            # Load image into memory for classification
            img = storage_service.load_image(img_path)
            h, w = img.shape[:2]
            
            # Run Auto Scene Router
            scene_type, metadata, processed_img = scene_classifier.classify_scene(img)
            
            # Generate unique Job tracking ID
            job_id = f"job_{uuid.uuid4().hex[:12]}"
            
            # Create Job in SQLite database
            create_job(
                job_id=job_id,
                status="queued",
                scene_type=scene_type,
                original_image_path=storage_service.get_relative_path(img_path)
            )
            
            # Route scenario logic
            if scene_type == "flat_single":
                background_tasks.add_task(run_s1_background, img_path, job_id)
                
            elif scene_type == "flat_multi":
                try:
                    detect_multi_flat_lay(img_path, job_id)
                except Exception as e:
                    update_job(job_id=job_id, status="failed", error=f"Multi flat-lay detection failed: {str(e)}")
                    
            elif scene_type == "single_person":
                background_tasks.add_task(run_s3_background, img_path, job_id)
                
            elif scene_type == "group_photo":
                try:
                    detect_group_photo(img_path, job_id)
                except Exception as e:
                    update_job(job_id=job_id, status="failed", error=f"Group photo detection failed: {str(e)}")
                    
            responses.append({
                "job_id": job_id,
                "scene_type": scene_type,
                "original_image_url": storage_service.get_relative_path(img_path),
                "filename": file.filename,
                "dimensions": {"width": w, "height": h},
                "counts": {
                    "faces": metadata["face_count"],
                    "people": metadata["person_count"],
                    "garments": metadata["garment_count"]
                }
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            
    return responses


logger = logging.getLogger("VestirAI.Upload")

# ---------------------------------------------------------------------------
# Gemini Cutout (Fast) - new default upload mode
# ---------------------------------------------------------------------------


_CATEGORY_HINTS = {
    "hat": "headwear (cap, beanie, hat, bucket hat)",
    "top": "upper-body garment (t-shirt, hoodie, shirt, sweater, jacket)",
    "bottom": "lower-body garment (pants, jeans, trousers, shorts, skirt)",
    "shoes": "pair of shoes",
}


def _persist_gemini_crop(rgba_bytes: bytes, item_id: str) -> Path:
    """Save the keyed RGBA PNG via the standard crop store path."""
    pil = Image.open(io.BytesIO(rgba_bytes)).convert("RGBA")
    rgba_np = np.array(pil)
    return storage_service.save_crop_rgba(rgba_np, item_id)


def _load_crop_rgba(path: Path) -> np.ndarray:
    bgra = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        raise HTTPException(status_code=500, detail="Failed to re-read Gemini crop as RGBA")
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)


def _ingest_gemini_bytes(
    file_bytes: bytes,
    filename: str,
    category_hint: Optional[str] = None,
    *,
    original_path: Optional[Path] = None,
    scene_type: str = "flat_single",
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = "main",
) -> dict:
    """Shared Gemini cutout ingestion used by direct upload and staged flows."""
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty upload")

    # Save the original so the user can audit / fall back to legacy later.
    if original_path is None:
        original_path = storage_service.save_upload(file_bytes, filename or "upload.png")

    hint = (category_hint or "").strip().lower()
    if hint and hint not in _CATEGORY_HINTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown category_hint '{category_hint}'. Use hat | top | bottom | shoes.",
        )
    hint_text = _CATEGORY_HINTS.get(hint) if hint else None

    # Blur faces before cutout extraction so portraits never land on the composer.
    try:
        upload_img = storage_service.load_image(original_path)
        blurred = blur_faces(upload_img)
        ok, buf = cv2.imencode(".jpg", blurred, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            file_bytes = buf.tobytes()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Face blur skipped for Gemini upload: %s", exc)

    try:
        rgba_bytes, gemini_meta = extract_cutout_rgba(file_bytes, category_hint=hint_text)
        if cutout_area_ratio(rgba_bytes) > 0.68:
            raise GeminiImageError(
                "Cutout still includes face or full body. Upload a flat garment photo "
                "or pick the correct category (top / bottom / shoes / hat)."
            )
    except GeminiImageError as exc:
        logger.warning(f"Gemini cutout failed, falling back to classic pipeline: {exc}")
        fallback = process_single_flat_lay(
            original_path,
            scene_type="flat_single",
            user_id=user_id,
            wardrobe_id=wardrobe_id,
        )
        return {
            "id": fallback["id"],
            "item": fallback,
            "composer_category": None,
            "original_image_url": storage_service.get_relative_path(original_path),
            "crop_url": fallback.get("image_path", ""),
            "gemini": {"source_model": "fallback", "cached": False, "cutout_area_ratio": 0.0},
        }

    item_id = f"gem_{uuid.uuid4().hex[:8]}"
    try:
        crop_path = _persist_gemini_crop(rgba_bytes, item_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to save Gemini crop: {exc}")

    rgba_np = cleanup_rgba_crop(_load_crop_rgba(crop_path), label="top_garment")
    crop_path = storage_service.save_crop_rgba(rgba_np, item_id)

    layer_hint = None
    if hint == "hat":
        layer_hint = "hat"
    elif hint == "top":
        layer_hint = "upper"
    elif hint == "bottom":
        layer_hint = "lower"
    elif hint == "shoes":
        layer_hint = "shoes"

    fashion_meta = gemini_analyzer.analyze_garment(rgba_np, layer_hint=layer_hint)
    dominant_colors = fashion_meta.get("colors", [])
    rough_tags: List[str] = list(fashion_meta.get("tags", []))
    embedding_keywords = list(fashion_meta.get("embedding_keywords", []))

    # Honor the user's explicit category hint over whatever Gemini guessed.
    if hint:
        if hint == "hat":
            fashion_meta["garment_type"] = "accessory"
            if not any(k in (fashion_meta.get("subtype") or "").lower() for k in ("cap", "hat", "beanie", "bucket")):
                fashion_meta["subtype"] = "cap"
        elif hint == "top":
            fashion_meta["garment_type"] = "top"
        elif hint == "bottom":
            fashion_meta["garment_type"] = "bottom"
        elif hint == "shoes":
            fashion_meta["garment_type"] = "shoes"

    item_data = {
        "id": item_id,
        "colors": dominant_colors,
        "tags": list(set(rough_tags + [fashion_meta.get("subtype", "garment"), fashion_meta.get("material", "cotton")])),
        "image_path": storage_service.get_relative_path(crop_path),
        "scene_type": scene_type,
        "user_id": user_id,
        "wardrobe_id": wardrobe_id or "main",
        **fashion_meta,
    }
    vector_store.add_item(item_id, ", ".join(embedding_keywords))
    insert_wardrobe_item(item_id, item_data)

    composer_category = resolve_composer_category(
        item_data.get("garment_type"),
        item_data.get("subtype"),
    )

    return {
        "id": item_id,
        "item": item_data,
        "composer_category": composer_category,
        "original_image_url": storage_service.get_relative_path(original_path),
        "crop_url": storage_service.get_relative_path(crop_path),
        "gemini": {
            "source_model": gemini_meta.source_model,
            "cached": gemini_meta.cached,
            "cutout_area_ratio": round(cutout_area_ratio(rgba_bytes), 4),
        },
    }


@router.post("/upload/gemini-stage")
async def upload_image_via_gemini_stage(
    request: Request,
    file: UploadFile = File(...),
    category_hint: Optional[str] = Form(None),
    wardrobe_id: Optional[str] = Form("main"),
):
    """Hybrid Gemini upload.

    If people are visible, create the same Stage-1 person-selection job the
    legacy pipeline uses so the frontend can show the uploaded image and hover
    over people. If no people are visible, fall back to direct Gemini cutout.
    """
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty upload")

    original_path = storage_service.save_upload(file_bytes, file.filename or "upload.png")
    img = storage_service.load_image(original_path)
    h, w = img.shape[:2]
    people = yolo_detector.detect_people(img)

    user_id = optional_user_id(request)
    if people:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        create_job(
            job_id=job_id,
            status="queued",
            scene_type="group_photo",
            original_image_path=storage_service.get_relative_path(original_path),
            user_id=user_id,
            wardrobe_id=wardrobe_id,
        )
        stage = detect_group_photo(original_path, job_id)
        return {
            "mode": "select_person",
            "job_id": job_id,
            "scene_type": "group_photo",
            "original_image_url": stage.get("image_url") or storage_service.get_relative_path(original_path),
            "dimensions": {"width": w, "height": h},
            "counts": {"faces": 0, "people": len(stage.get("people", people)), "garments": 0},
            "detected_items": stage.get("people", []),
            "message": "People detected. Select a person and Gemini will extract their outfit.",
        }

    direct = _ingest_gemini_bytes(
        file_bytes,
        file.filename or "upload.png",
        category_hint=category_hint,
        original_path=original_path,
        user_id=user_id,
        wardrobe_id=wardrobe_id,
    )
    return {"mode": "direct", **direct}


@router.post("/upload/gemini")
async def upload_image_via_gemini(
    request: Request,
    file: UploadFile = File(...),
    category_hint: Optional[str] = Form(None),
    wardrobe_id: Optional[str] = Form("main"),
):
    """Single-request Gemini cutout pipeline_next.

    This endpoint is still available for pure direct extraction. The frontend
    now uses ``/upload/gemini-stage`` so photos containing people can keep the
    Stage-1 hover/click selection UX.
    """
    file_bytes = await file.read()
    return _ingest_gemini_bytes(
        file_bytes,
        file.filename or "upload.png",
        category_hint=category_hint,
        user_id=optional_user_id(request),
        wardrobe_id=wardrobe_id,
    )
