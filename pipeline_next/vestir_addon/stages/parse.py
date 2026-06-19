import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.detectors.face_blur import face_blurrer
from pipeline_next.database.storage import update_job
from pipeline_next.vestir_addon.staging_store import get_addon_job_cache, set_addon_job_cache
from pipeline_next.services.model_registry import model_registry
from pipeline_next.services.storage_service import storage_service
from pipeline_next.vestir_addon.mappers import map_parts_to_garment_cards, part_id_for
from pipeline_next.vestir_addon.part_geometry import crop_purity_score, postprocess_parse_parts
from pipeline_next.vestir_addon.taxonomy import enrich_parsed_parts, filter_reviewable_parts
from pipeline_next.vestir_addon.schemas import AddonJobStatus

logger = logging.getLogger("VestirAI.AddonParse")

_UPPER_LABELS = frozenset({"top_garment", "outerwear"})
_SEGFORMER_BORROW_IOU = 0.35


def _bbox_iou(a: List[float], b: List[float]) -> float:
    from pipeline_next.vestir_addon.part_geometry import _bbox_iou as iou

    return iou(a, b)


def _apply_segformer_crops(
    fine_parts: List[Dict[str, Any]],
    segformer_result: Dict[str, Any],
    *,
    primary_parser: str = "",
) -> List[Dict[str, Any]]:
    """Prefer SegFormer RGBA crops when pure enough — always over geometric fallback."""
    seg_parts = segformer_result.get("parts") or []
    if not seg_parts:
        return fine_parts

    purity_min = float(settings.addon_crop_purity_min)
    primary_is_geometric = str(primary_parser).lower() == "geometric_fallback"

    for fp in fine_parts:
        label = str(fp.get("label", ""))
        best: Optional[Dict[str, Any]] = None
        best_iou = 0.0
        for sp in seg_parts:
            sp_label = str(sp.get("label", ""))
            if sp_label != label and not (label in _UPPER_LABELS and sp_label in _UPPER_LABELS):
                continue
            iou = _bbox_iou(list(fp.get("bbox") or []), list(sp.get("bbox") or []))
            if iou > best_iou:
                best_iou = iou
                best = sp
        if best is None or best_iou < _SEGFORMER_BORROW_IOU:
            continue

        if best.get("label_evidence"):
            fp["label_evidence"] = best["label_evidence"]

        seg_purity = crop_purity_score(best, fine_parts)
        fp_purity = crop_purity_score(fp, fine_parts)
        fp["crop_purity_score"] = round(fp_purity, 3)

        use_segformer = (
            best_iou >= _SEGFORMER_BORROW_IOU
            and (seg_purity >= purity_min or primary_is_geometric)
        )
        if use_segformer:
            for key in ("rgba_crop_path", "mask_path", "grabcut_refined", "pixel_area"):
                val = best.get(key)
                if val:
                    fp[key] = val
            fp["crop_source"] = "segformer"
            fp["crop_purity_score"] = round(seg_purity, 3)
            logger.info(
                "Addon parse borrowed SegFormer crop for %s (iou=%.2f, purity=%.2f)",
                label,
                best_iou,
                seg_purity,
            )
        else:
            logger.info(
                "Addon parse kept primary crop for %s (segformer purity=%.2f < %.2f)",
                label,
                seg_purity,
                purity_min,
            )

    for fp in fine_parts:
        if "crop_purity_score" not in fp:
            fp["crop_purity_score"] = round(crop_purity_score(fp, fine_parts), 3)

    return fine_parts


def _parse_with_semantic_map(
    blurred_img: np.ndarray,
    person_mask: np.ndarray,
    box: List[float],
    polygon: List,
    job_id: str,
    person_idx: int,
) -> Optional[Dict[str, Any]]:
    """Priority 1: SegFormer-first semantic map → clean garment RGBA parts."""
    from pipeline_next.parsing.cutout_extractor import cutout_extractor
    from pipeline_next.detectors.schp_parser import run_semantic_parse
    from pipeline_next.parsing.garment_cleanup import build_parts_from_semantic_map

    cutout_result = cutout_extractor.extract_person_cutout(
        blurred_img, box, polygon, job_id, person_idx
    )

    px1, py1, px2, py2 = [int(v) for v in box]
    pad = 8
    crop_x1 = max(0, px1 - pad)
    crop_y1 = max(0, py1 - pad)
    crop_x2 = min(blurred_img.shape[1], px2 + pad)
    crop_y2 = min(blurred_img.shape[0], py2 + pad)
    person_crop_bgr = blurred_img[crop_y1:crop_y2, crop_x1:crop_x2].copy()
    person_crop_rgb = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGB)

    semantic_map, parser_used = run_semantic_parse(person_crop_rgb)
    if semantic_map is None:
        return None

    parts = build_parts_from_semantic_map(
        person_crop_bgr,
        semantic_map,
        job_id=job_id,
        person_index=person_idx,
        crop_x1=crop_x1,
        crop_y1=crop_y1,
        parser_used=parser_used,
    )
    if not parts:
        return None

    logger.info(
        "Semantic segmentation produced %d garment parts via %s",
        len(parts),
        parser_used,
    )
    return {
        "parts": parts,
        "parser_used": parser_used,
        "cutout": cutout_result,
    }


def _parse_with_segformer(
    blurred_img: np.ndarray,
    person_mask: np.ndarray,
    box: List[float],
    polygon: List,
    job_id: str,
    person_idx: int,
    blocked_mask: np.ndarray,
) -> Dict[str, Any]:
    from pipeline_next.parsing.occlusion_repair import build_blocked_mask
    from pipeline_next.parsing.segformer_parser import segformer_parser

    h, w = blurred_img.shape[:2]
    if blocked_mask is None:
        blocked_mask = build_blocked_mask((h, w), [], person_idx)

    return segformer_parser.parse_clothing_layers(
        blurred_img,
        person_mask,
        box,
        job_id,
        person_idx,
        blocked_mask=blocked_mask,
    )


def _parse_with_fashn_gemini(
    blurred_img: np.ndarray,
    person_mask: np.ndarray,
    box: List[float],
    polygon: List,
    job_id: str,
    person_idx: int,
) -> Dict[str, Any]:
    """YOLO person crop → FASHN human parse → Gemini metadata per garment."""
    from pipeline_next.parsing.cutout_extractor import cutout_extractor
    from pipeline_next.parsing.fashn_gemini_parser import parse_worn_person_garments

    parts = parse_worn_person_garments(
        blurred_img,
        job_id=job_id,
        person_idx=person_idx,
        person_bbox=box,
        person_mask=person_mask,
    )
    cutout = cutout_extractor.extract_person_cutout(
        blurred_img, box, polygon, job_id, person_idx
    )
    return {
        "parts": parts,
        "parser_used": "fashn_gemini",
        "cutout": cutout,
    }


def _parse_with_gemini(
    blurred_img: np.ndarray,
    person_mask: np.ndarray,
    box: List[float],
    polygon: List,
    job_id: str,
    person_idx: int,
) -> Dict[str, Any]:
    """Gemini identifies garments + metadata; Gemini image-edit produces RGBA cutouts."""
    from pipeline_next.parsing.cutout_extractor import cutout_extractor
    from pipeline_next.parsing.gemini_segmenter import process_worn_image

    cutout = cutout_extractor.extract_person_cutout(
        blurred_img, box, polygon, job_id, person_idx
    )

    if settings.gemini_segmenter_only:
        parts = process_worn_image(
            image_rgb=blurred_img,
            job_id=job_id,
            person_idx=person_idx,
            crops_dir=settings.storage_dir / "crops",
            person_bbox=box,
        )
        parser_used = "gemini_segmenter"
    else:
        from pipeline_next.parsing.gemini_garment_parser import parse_garments_from_person_crop
        from pipeline_next.parsing.gemini_segmenter import crop_bbox_with_padding

        person_crop_bgr, crop_x1, crop_y1 = crop_bbox_with_padding(blurred_img, box, pad=12)
        person_mask_local = person_mask[crop_y1 : crop_y1 + person_crop_bgr.shape[0], crop_x1 : crop_x1 + person_crop_bgr.shape[1]].copy()
        parts = parse_garments_from_person_crop(
            person_crop_bgr,
            job_id=job_id,
            person_index=person_idx,
            crop_x1=crop_x1,
            crop_y1=crop_y1,
            person_mask=person_mask_local,
        )
        parser_used = "gemini"

    return {
        "parts": parts,
        "parser_used": parser_used,
        "cutout": cutout,
    }


def _parse_with_fine_parser(
    blurred_img: np.ndarray,
    person_mask: np.ndarray,
    box: List[float],
    polygon: List,
    job_id: str,
    person_idx: int,
) -> Dict[str, Any]:
    from pipeline_next.parsing.cutout_extractor import cutout_extractor
    from pipeline_next.parsing.fine_parser import fine_parser

    cutout_result = cutout_extractor.extract_person_cutout(
        blurred_img, box, polygon, job_id, person_idx
    )
    fine_result = fine_parser.parse_granular_clothing_layers(
        blurred_img, person_mask, box, job_id, person_idx
    )
    fine_result["cutout"] = cutout_result
    return fine_result


def _finish_garment_review(
    job_id: str,
    job_cache: Dict[str, Any],
    parse_result: Dict[str, Any],
    review_box: List[float],
    *,
    person_idx: Optional[int] = None,
) -> Dict[str, Any]:
    parser_used = str(parse_result.get("parser_used", "unknown"))
    raw_parts = parse_result.get("parts", [])
    for part in raw_parts:
        part["parser_used"] = parser_used

    raw_parts = postprocess_parse_parts(raw_parts, review_box)
    for part in raw_parts:
        part["crop_purity_score"] = round(crop_purity_score(part, raw_parts), 3)

    parts = enrich_parsed_parts(raw_parts)
    reviewable_parts = filter_reviewable_parts(parts, review_box)
    parse_result["parts"] = reviewable_parts
    part_index_map = {}
    for idx, part in enumerate(reviewable_parts):
        label = str(part.get("label", "garment"))
        part_index_map[part_id_for(label, idx)] = idx

    garments = map_parts_to_garment_cards(reviewable_parts)
    cutout = parse_result.get("cutout", {})
    cutout_url = cutout.get("rgba_path") or cutout.get("image_path") or cutout.get("rgba_crop_path")

    if person_idx is not None:
        job_cache["person_idx"] = person_idx
    job_cache["parse_result"] = parse_result
    job_cache["part_index_map"] = part_index_map
    set_addon_job_cache(job_id, job_cache)

    update_job(job_id=job_id, status=AddonJobStatus.REQUIRES_GARMENT_REVIEW.value)

    return {
        "job_id": job_id,
        "status": AddonJobStatus.REQUIRES_GARMENT_REVIEW,
        "garments": garments,
        "cutout_url": cutout_url,
        "parsed_parts": parts,
    }


def parse_flat_lay_garments(job_id: str) -> Dict[str, Any]:
    """Flat-lay fallback: YOLO bbox → FASHN API or GrabCut cutout → gemini_analyzer."""
    from pipeline_next.analysis.gemini_analyzer import gemini_analyzer
    from pipeline_next.detectors.sam2_segmenter import sam2_segmenter
    from pipeline_next.parsing.garment_cleanup import (
        cleanup_rgba_crop,
        finalize_fashn_api_cutout,
        prepare_rgba_for_addon_preview,
    )
    from pipeline_next.parsing.gemini_segmenter import crop_bbox_with_padding

    job_cache = get_addon_job_cache(job_id)
    if not job_cache:
        raise ValueError(f"Cache expired or not found for addon job: {job_id}")

    img_path = job_cache["img_path"]
    img = storage_service.load_image(img_path)
    h, w = img.shape[:2]
    garments = list(job_cache.get("cached_garments") or [])
    if not garments:
        from pipeline_next.detectors.yolo_detector import yolo_detector
        from pipeline_next.detectors.duplicate_filter import suppress_duplicates

        garments = suppress_duplicates(yolo_detector.detect_flat_lay_garments(img), iou_threshold=0.4)
        if not garments:
            raise ValueError("No flat-lay garments detected in image.")

    parts: List[Dict[str, Any]] = []
    for idx, garment in enumerate(garments):
        box = garment["box"]
        polygon = garment["polygon"]
        crop_source = "grabcut"
        parser_used = "flat_lay_cv"
        cleaned_rgba = None

        if settings.fashion_api_key and settings.fashn_api_bg_remove:
            from pipeline_next.parsing.fashn_api_client import background_remove_rgba

            crop_bgr, _, _ = crop_bbox_with_padding(img, box, pad=16)
            if crop_bgr.size > 0:
                garment_name = str(garment.get("class_name") or garment.get("label") or "flat_garment")
                api_rgba = background_remove_rgba(crop_bgr, garment_name=garment_name)
                if api_rgba is not None:
                    cleaned_rgba, crop_source = finalize_fashn_api_cutout(
                        crop_bgr,
                        api_rgba,
                        label="top_garment",
                        garment_name=garment_name,
                    )
                    if cleaned_rgba is not None and int(np.sum(cleaned_rgba[:, :, 3] > 0)) >= 80:
                        parser_used = "fashn_api"

        if cleaned_rgba is None:
            mask = sam2_segmenter.refine_mask_from_polygon(img, polygon)
            cropped_rgba = sam2_segmenter.extract_transparent_crop(img, mask, box)
            cleaned_rgba = cleanup_rgba_crop(cropped_rgba, label="top_garment")
        if cleaned_rgba is None or int(np.sum(cleaned_rgba[:, :, 3] > 0)) < 80:
            continue

        fashion_meta = gemini_analyzer.analyze_garment(cleaned_rgba, layer_hint="upper")
        part_id = f"{job_id}_flat_{idx}"
        crop_path = storage_service.save_crop_rgba(
            prepare_rgba_for_addon_preview(cleaned_rgba), part_id
        )
        x1, y1, x2, y2 = [int(v) for v in box]
        pixel_area = int(np.sum(cleaned_rgba[:, :, 3] > 0))

        parts.append({
            "label": "top_garment",
            "rgba_crop_path": storage_service.get_relative_path(crop_path),
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "pixel_area": pixel_area,
            "confidence": 0.88,
            "ingest": True,
            "parser_used": parser_used,
            "grabcut_refined": crop_source in {"grabcut", "grabcut_fallback", "shaped_grabcut", "fashn_api+shaped"},
            "cleanup_applied": True,
            "crop_source": crop_source,
            "fashion_meta": fashion_meta,
            "preview_meta": {
                "subtype": fashion_meta.get("subtype"),
                "primary_color": (fashion_meta.get("colors") or [{}])[0].get("name")
                if fashion_meta.get("colors")
                else None,
                "confidence_label": "high",
                "reasons": ["Flat-lay CV segmentation"],
                "metadata_source": fashion_meta.get("metadata_source", "gemini"),
            },
            "parse_detected_classes": [fashion_meta.get("garment_type", "garment")],
        })

    if not parts:
        raise ValueError("Could not extract any garments from flat-lay image.")

    display_path = job_cache.get("display_path")
    cutout = {}
    if display_path:
        cutout["rgba_crop_path"] = storage_service.get_relative_path(display_path)

    parse_result = {
        "parts": parts,
        "parser_used": "flat_lay_cv",
        "cutout": cutout,
    }
    logger.info("Addon flat-lay parse produced %d part(s) for job %s", len(parts), job_id)
    return _finish_garment_review(job_id, job_cache, parse_result, [0.0, 0.0, float(w), float(h)])


def parse_live_scan_captures(job_id: str) -> Dict[str, Any]:
    """Parse staged live-scan crops (full or vision-only)."""
    job_cache = get_addon_job_cache(job_id)
    if not job_cache:
        raise ValueError(f"Cache expired or not found for addon job: {job_id}")

    if job_cache.get("vision_only"):
        return _parse_live_scan_captures_vision_only(job_id, job_cache)
    return _parse_live_scan_captures_full(job_id, job_cache)


def _live_scan_part_from_staged_capture(
    capture: Dict[str, Any],
    *,
    job_id: str,
    idx: int,
) -> Optional[Dict[str, Any]]:
    """Reuse SAM RGBA + Gemini metadata produced during live capture."""
    existing_rgba = capture.get("rgba_crop_path")
    gemini_meta = capture.get("gemini_meta")
    if not existing_rgba or not gemini_meta:
        return None
    crop_path = capture.get("crop_path")
    if not crop_path:
        return None
    img = storage_service.load_image(Path(str(crop_path)))
    h, w = img.shape[:2]
    fashion_meta = {
        "garment_type": gemini_meta.get("category", "top"),
        "subtype": gemini_meta.get("subcategory", "garment"),
        "primary_color": gemini_meta.get("primaryColor"),
        "colors": [{"name": gemini_meta.get("primaryColor", "neutral")}],
        "metadata_source": gemini_meta.get("metadata_source", "gemini"),
        "pattern": gemini_meta.get("pattern"),
        "material": gemini_meta.get("material"),
        "brand": gemini_meta.get("brand"),
        "tags": gemini_meta.get("tags") or [],
    }
    return {
        "label": "top_garment",
        "rgba_crop_path": existing_rgba,
        "bbox": [0, 0, w, h],
        "pixel_area": int(w * h * 0.5),
        "confidence": float(capture.get("confidence", 0.88)),
        "ingest": True,
        "parser_used": "live_scan_sam_gemini",
        "grabcut_refined": True,
        "cleanup_applied": True,
        "crop_source": capture.get("crop_source", "sam_grabcut"),
        "fashion_meta": fashion_meta,
        "live_scan_track_id": capture.get("track_id"),
        "preview_meta": {
            "subtype": fashion_meta.get("subtype"),
            "primary_color": fashion_meta.get("primary_color"),
            "confidence_label": "high",
            "reasons": ["Live SAM crop + Gemini on capture"],
            "metadata_source": "gemini",
        },
        "parse_detected_classes": [fashion_meta.get("garment_type", "garment")],
    }


def _parse_live_scan_captures_vision_only(job_id: str, job_cache: Dict[str, Any]) -> Dict[str, Any]:
    """YOLO crop + GrabCut only — no FASHN or Gemini."""
    from pipeline_next.detectors.sam2_segmenter import sam2_segmenter
    from pipeline_next.live_scan.capture_processor import vision_only_fashion_meta
    from pipeline_next.parsing.garment_cleanup import cleanup_rgba_crop, prepare_rgba_for_addon_preview

    captures: List[Dict[str, Any]] = list(job_cache.get("captures") or [])
    if not captures:
        raise ValueError("No live scan captures to parse.")

    parts: List[Dict[str, Any]] = []
    max_w, max_h = 0.0, 0.0

    for idx, capture in enumerate(captures):
        crop_path = capture.get("crop_path")
        if not crop_path:
            continue
        img = storage_service.load_image(Path(str(crop_path)))
        h, w = img.shape[:2]
        max_w = max(max_w, float(w))
        max_h = max(max_h, float(h))
        box = [0, 0, w, h]
        polygon = [[0, 0], [w, 0], [w, h], [0, h]]

        mask = sam2_segmenter.refine_mask_from_polygon(img, polygon)
        cropped_rgba = sam2_segmenter.extract_transparent_crop(img, mask, box)
        cleaned_rgba = cleanup_rgba_crop(cropped_rgba, label="top_garment")
        if cleaned_rgba is None or int(np.sum(cleaned_rgba[:, :, 3] > 0)) < 80:
            continue

        class_name = str(capture.get("class_name") or "garment")
        fashion_meta = vision_only_fashion_meta(
            img,
            class_name=class_name,
            confidence=float(capture.get("confidence", 0.5)),
            existing_attrs=capture.get("attributes"),
        )
        part_id = f"{job_id}_live_{idx}"
        crop_out = storage_service.save_crop_rgba(
            prepare_rgba_for_addon_preview(cleaned_rgba), part_id
        )
        pixel_area = int(np.sum(cleaned_rgba[:, :, 3] > 0))

        parts.append({
            "label": "top_garment",
            "rgba_crop_path": storage_service.get_relative_path(crop_out),
            "bbox": [0, 0, w, h],
            "pixel_area": pixel_area,
            "confidence": float(capture.get("confidence", 0.88)),
            "ingest": True,
            "parser_used": "live_scan_vision",
            "grabcut_refined": True,
            "cleanup_applied": True,
            "crop_source": "grabcut",
            "fashion_meta": fashion_meta,
            "live_scan_track_id": capture.get("track_id"),
            "preview_meta": {
                "subtype": fashion_meta.get("subtype"),
                "primary_color": fashion_meta.get("primary_color"),
                "confidence_label": "medium",
                "reasons": ["Vision-only live scan (GrabCut)"],
                "metadata_source": "vision_only",
            },
            "parse_detected_classes": [fashion_meta.get("garment_type", "garment")],
        })

    if not parts:
        raise ValueError("Could not extract any garments from live scan captures.")

    parse_result = {
        "parts": parts,
        "parser_used": "live_scan_vision",
        "cutout": {},
    }
    logger.info("Live scan vision-only parse produced %d part(s) for job %s", len(parts), job_id)
    return _finish_garment_review(
        job_id,
        job_cache,
        parse_result,
        [0.0, 0.0, max_w or 1.0, max_h or 1.0],
    )


def _parse_live_scan_captures_full(job_id: str, job_cache: Dict[str, Any]) -> Dict[str, Any]:
    """Parse staged live-scan crops through flat-lay RGBA + Gemini."""
    from pipeline_next.analysis.gemini_analyzer import gemini_analyzer
    from pipeline_next.detectors.sam2_segmenter import sam2_segmenter
    from pipeline_next.parsing.garment_cleanup import (
        cleanup_rgba_crop,
        finalize_fashn_api_cutout,
        prepare_rgba_for_addon_preview,
    )

    captures: List[Dict[str, Any]] = list(job_cache.get("captures") or [])
    if not captures:
        raise ValueError("No live scan captures to parse.")

    parts: List[Dict[str, Any]] = []
    max_w, max_h = 0.0, 0.0

    for idx, capture in enumerate(captures):
        crop_path = capture.get("crop_path")
        if not crop_path:
            continue

        reused = _live_scan_part_from_staged_capture(capture, job_id=job_id, idx=idx)
        if reused and capture.get("rgba_crop_path"):
            img = storage_service.load_image(Path(str(crop_path)))
            h, w = img.shape[:2]
            max_w = max(max_w, float(w))
            max_h = max(max_h, float(h))
            parts.append(reused)
            continue

        img = storage_service.load_image(Path(str(crop_path)))
        h, w = img.shape[:2]
        max_w = max(max_w, float(w))
        max_h = max(max_h, float(h))
        box = [0, 0, w, h]
        polygon = [[0, 0], [w, 0], [w, h], [0, h]]
        crop_source = "grabcut"
        parser_used = "flat_lay_cv"
        cleaned_rgba = None
        garment_name = str(capture.get("class_name") or "garment")

        if settings.fashion_api_key and settings.fashn_api_bg_remove:
            from pipeline_next.parsing.fashn_api_client import background_remove_rgba

            api_rgba = background_remove_rgba(img, garment_name=garment_name)
            if api_rgba is not None:
                cleaned_rgba, crop_source = finalize_fashn_api_cutout(
                    img,
                    api_rgba,
                    label="top_garment",
                    garment_name=garment_name,
                )
                if cleaned_rgba is not None and int(np.sum(cleaned_rgba[:, :, 3] > 0)) >= 80:
                    parser_used = "fashn_api"

        if cleaned_rgba is None:
            mask = sam2_segmenter.refine_mask_from_polygon(img, polygon)
            cropped_rgba = sam2_segmenter.extract_transparent_crop(img, mask, box)
            cleaned_rgba = cleanup_rgba_crop(cropped_rgba, label="top_garment")
        if cleaned_rgba is None or int(np.sum(cleaned_rgba[:, :, 3] > 0)) < 80:
            continue

        fashion_meta = gemini_analyzer.analyze_garment(cleaned_rgba, layer_hint="upper")
        part_id = f"{job_id}_live_{idx}"
        crop_out = storage_service.save_crop_rgba(
            prepare_rgba_for_addon_preview(cleaned_rgba), part_id
        )
        pixel_area = int(np.sum(cleaned_rgba[:, :, 3] > 0))

        parts.append({
            "label": "top_garment",
            "rgba_crop_path": storage_service.get_relative_path(crop_out),
            "bbox": [0, 0, w, h],
            "pixel_area": pixel_area,
            "confidence": float(capture.get("confidence", 0.88)),
            "ingest": True,
            "parser_used": parser_used,
            "grabcut_refined": crop_source in {"grabcut", "grabcut_fallback", "shaped_grabcut", "fashn_api+shaped"},
            "cleanup_applied": True,
            "crop_source": crop_source,
            "fashion_meta": fashion_meta,
            "live_scan_track_id": capture.get("track_id"),
            "preview_meta": {
                "subtype": fashion_meta.get("subtype"),
                "primary_color": (fashion_meta.get("colors") or [{}])[0].get("name")
                if fashion_meta.get("colors")
                else None,
                "confidence_label": "high",
                "reasons": ["Live scan capture"],
                "metadata_source": fashion_meta.get("metadata_source", "gemini"),
            },
            "parse_detected_classes": [fashion_meta.get("garment_type", "garment")],
        })

    if not parts:
        raise ValueError("Could not extract any garments from live scan captures.")

    parse_result = {
        "parts": parts,
        "parser_used": parts[0].get("parser_used", "flat_lay_cv"),
        "cutout": {},
    }
    logger.info("Live scan parse produced %d part(s) for job %s", len(parts), job_id)
    return _finish_garment_review(
        job_id,
        job_cache,
        parse_result,
        [0.0, 0.0, max_w or 1.0, max_h or 1.0],
    )


def parse_person_garments(job_id: str, person_idx: Optional[int] = None) -> Dict[str, Any]:
    """Stage 2: parse garments for selected person — stops before wardrobe insert."""
    job_cache = get_addon_job_cache(job_id)
    if not job_cache:
        raise ValueError(f"Cache expired or not found for addon job: {job_id}")

    if person_idx is None:
        person_idx = job_cache.get("person_idx")
    cached_people = job_cache.get("cached_people", [])
    if person_idx is None and len(cached_people) == 1:
        person_idx = 0
    if person_idx is None:
        raise ValueError("Person not selected for addon job")

    if person_idx >= len(cached_people):
        raise ValueError(f"Invalid person index: {person_idx}")

    person = cached_people[person_idx]
    box = person["box"]
    polygon = person["polygon"]
    img_path = job_cache["img_path"]

    img = storage_service.load_image(img_path)
    blurred_img, _ = face_blurrer.blur_faces(img)
    h, w = blurred_img.shape[:2]

    person_mask = np.zeros((h, w), dtype=np.uint8)
    poly_pts = np.array(polygon, dtype=np.int32)
    if len(poly_pts) > 0:
        cv2.fillPoly(person_mask, [poly_pts], 255)

    from pipeline_next.parsing.occlusion_repair import build_blocked_mask

    blocked_mask = build_blocked_mask((h, w), cached_people, person_idx)

    parse_result: Optional[Dict[str, Any]] = None

    if settings.fashn_gemini_parse:
        if not settings.gemini_api_key:
            raise ValueError(
                "FASHN→Gemini parse is enabled but GEMINI_API_KEY is not configured."
            )
        try:
            logger.info("Addon FASHN→Gemini parse starting for job %s person %s", job_id, person_idx)
            parse_result = _parse_with_fashn_gemini(
                blurred_img, person_mask, box, polygon, job_id, person_idx
            )
            logger.info(
                "Addon parse used %s for job %s (%d parts)",
                parse_result.get("parser_used", "fashn_gemini"),
                job_id,
                len(parse_result.get("parts") or []),
            )
        except Exception as exc:
            logger.exception("FASHN→Gemini parse failed for addon job %s: %s", job_id, exc)
            raise
    elif settings.addon_gemini_parse_only or settings.gemini_segmenter_only:
        if not settings.gemini_api_key:
            raise ValueError(
                "Gemini segmenter is enabled but GEMINI_API_KEY is not configured."
            )
        try:
            logger.info("Addon Gemini parse starting for job %s person %s", job_id, person_idx)
            parse_result = _parse_with_gemini(
                blurred_img, person_mask, box, polygon, job_id, person_idx
            )
            logger.info(
                "Addon parse used %s for job %s (%d parts)",
                parse_result.get("parser_used", "gemini"),
                job_id,
                len(parse_result.get("parts") or []),
            )
        except Exception as exc:
            logger.exception("Gemini parse failed for addon job %s: %s", job_id, exc)
            raise
    # Priority 1: full SegFormer layers (GrabCut + confidence repair + amodal fill)
    elif model_registry.get_segformer() is not None:
        try:
            from pipeline_next.parsing.cutout_extractor import cutout_extractor

            cutout_result = cutout_extractor.extract_person_cutout(
                blurred_img, box, polygon, job_id, person_idx
            )
            segformer_result = _parse_with_segformer(
                blurred_img, person_mask, box, polygon, job_id, person_idx, blocked_mask
            )
            segformer_result["cutout"] = cutout_result
            parse_result = segformer_result
            logger.info("Addon parse used SegFormer layers for job %s", job_id)
        except Exception as exc:
            logger.warning("SegFormer parse failed for addon job %s: %s", job_id, exc)

    # Priority 2: semantic map fast path (fallback when full parser yields nothing)
    if parse_result is None or not parse_result.get("parts"):
        try:
            semantic_result = _parse_with_semantic_map(
                blurred_img, person_mask, box, polygon, job_id, person_idx
            )
            if semantic_result and semantic_result.get("parts"):
                parse_result = semantic_result
                logger.info(
                    "Addon parse used %s for job %s",
                    parse_result.get("parser_used", "semantic"),
                    job_id,
                )
        except Exception as exc:
            logger.warning("Semantic map parse failed for addon job %s: %s", job_id, exc)

    # Priority 3: fine parser (includes geometric fallback only if semantic paths fail)
    if parse_result is None:
        try:
            parse_result = _parse_with_fine_parser(
                blurred_img, person_mask, box, polygon, job_id, person_idx
            )
            logger.info(
                "Addon parse used %s for job %s",
                parse_result.get("parser_used", "fine_parser"),
                job_id,
            )
        except Exception as exc:
            logger.warning("Fine parser failed for addon job %s: %s", job_id, exc)
            parse_result = {"parts": [], "parser_used": "geometric_fallback", "cutout": {}}

    parser_used = str(parse_result.get("parser_used", "unknown"))
    raw_parts = parse_result.get("parts", [])

    segformer_result: Optional[Dict[str, Any]] = None
    if (
        not settings.addon_gemini_parse_only
        and not settings.gemini_segmenter_only
        and parser_used in {"geometric_fallback", "schp", "fine_parser"}
        and settings.addon_segformer_crop_pass
        and model_registry.get_segformer() is not None
        and not any(p.get("grabcut_refined") for p in raw_parts)
    ):
        try:
            segformer_result = _parse_with_segformer(
                blurred_img, person_mask, box, polygon, job_id, person_idx, blocked_mask
            )
            logger.info("Addon SegFormer crop upgrade pass for job %s", job_id)
        except Exception as exc:
            logger.warning("SegFormer crop upgrade failed for job %s: %s", job_id, exc)

    if segformer_result:
        raw_parts = _apply_segformer_crops(raw_parts, segformer_result, primary_parser=parser_used)
        parse_result["parts"] = raw_parts

    return _finish_garment_review(
        job_id,
        job_cache,
        parse_result,
        box,
        person_idx=person_idx,
    )
