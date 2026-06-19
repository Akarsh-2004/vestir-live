"""YOLO person crop → FASHN human parse → Gemini metadata (+ optional FASHN API cutout)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline.analysis.gemini_analyzer import gemini_analyzer
from pipeline.config import settings
from pipeline.parsing.fashn.inference import run_fashn_inference
from pipeline.parsing.garment_cleanup import cleanup_garment_asset, cleanup_rgba_crop
from pipeline.parsing.mask_cleanup import MaskCleanup
from pipeline.parsing.semantic_mapper import semantic_mapper
from pipeline.services.storage_service import storage_service

logger = logging.getLogger("VestirAI.FashnGeminiParser")

_INGEST_LABELS = frozenset({
    "top_garment",
    "outerwear",
    "bottom_garment",
    "dress",
    "footwear",
    "left_shoe",
    "right_shoe",
    "hat",
})


def _layer_hint(label_type: str) -> Optional[str]:
    if label_type in ("top_garment", "outerwear"):
        return "upper" if label_type == "top_garment" else "outerwear"
    if label_type == "bottom_garment":
        return "lower"
    if label_type in ("footwear", "left_shoe", "right_shoe"):
        return "shoes"
    if label_type == "dress":
        return "dress"
    if label_type == "hat":
        return "hat"
    return None


def _largest_component_only(binary_mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary_mask > 0).astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return binary_mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(binary_mask)
    out[labels == largest] = 255
    return out


def _detected_parse_classes(label: str, label_masks: Dict[str, np.ndarray]) -> List[str]:
    mapping = {
        "top_garment": ["top", "scarf"],
        "outerwear": ["top", "scarf"],
        "bottom_garment": ["pants", "skirt", "belt"],
        "dress": ["dress"],
        "footwear": ["feet"],
        "hat": ["hat"],
    }
    return [name for name in mapping.get(label, []) if name in label_masks]


def _maybe_refine_with_fashn_api(crop_bgr: np.ndarray, rgba: np.ndarray) -> tuple[np.ndarray, str]:
    if not settings.fashn_api_bg_remove or not settings.fashion_api_key:
        return rgba, "fashn"
    try:
        from pipeline.parsing.fashn_api_client import background_remove_rgba

        api_rgba = background_remove_rgba(crop_bgr)
        if api_rgba is not None and int(np.sum(api_rgba[:, :, 3] > 0)) > 80:
            return api_rgba, "fashn_api"
    except Exception as exc:  # noqa: BLE001
        logger.debug("FASHN API cutout refine skipped: %s", exc)
    return rgba, "fashn"


def parse_garments_fashn_gemini(
    person_crop_bgr: np.ndarray,
    *,
    job_id: str,
    person_index: int,
    crop_x1: int = 0,
    crop_y1: int = 0,
    person_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """FASHN semantic masks on person crop, then Gemini metadata per garment."""
    if person_crop_bgr.size == 0:
        return []

    crop_h, crop_w = person_crop_bgr.shape[:2]
    min_pixels = max(400, int(crop_h * crop_w * 0.003))
    person_crop_rgb = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGB)

    parsing_result = run_fashn_inference(person_crop_rgb)
    granular_masks = semantic_mapper.map_fashn_to_granular_parts(parsing_result.label_masks)
    if not granular_masks:
        logger.warning("FASHN produced no granular garment masks for job %s", job_id)
        return []

    dress_mask = granular_masks.get("dress")
    dress_dominant = False
    if dress_mask is not None:
        dress_pixels = int(np.sum(dress_mask > 0))
        dress_dominant = dress_pixels >= max(min_pixels * 2, int(crop_h * crop_w * 0.05))

    parts: List[Dict[str, Any]] = []
    for label, raw_mask in granular_masks.items():
        if label not in _INGEST_LABELS:
            continue
        if dress_dominant and label in {"top_garment", "bottom_garment"}:
            continue

        cleaned_mask, _, local_bbox = MaskCleanup.clean_mask(raw_mask)
        if not np.any(cleaned_mask > 0):
            continue
        if label in {"top_garment", "bottom_garment", "dress"}:
            cleaned_mask = _largest_component_only(cleaned_mask)

        allowed = person_mask
        if allowed is not None and allowed.shape[:2] == cleaned_mask.shape[:2]:
            cleaned_mask = cv2.bitwise_and(cleaned_mask, (allowed > 0).astype(np.uint8) * 255)
        if not np.any(cleaned_mask > 0):
            continue

        cleanup_result = cleanup_garment_asset(
            person_crop_bgr,
            cleaned_mask,
            label,
            schp_label_masks=parsing_result.label_masks,
            allowed_mask=person_mask,
            run_grabcut=False,
            local_bbox=local_bbox,
            leave_body_holes_transparent=True,
        )
        final_mask = cleanup_result.final_mask
        if int(np.sum(final_mask > 0)) < min_pixels // 2:
            continue

        from pipeline.parsing.garment_cleanup import export_garment_rgba

        full_rgba = export_garment_rgba(person_crop_bgr, final_mask, label=label)
        rgba = cleanup_rgba_crop(full_rgba, label=label, preserve_parser_silhouette=True)
        if rgba is None or int(np.sum(rgba[:, :, 3] > 0)) < min_pixels // 2:
            continue

        ys, xs = np.where(final_mask > 0)
        lx1, ly1 = int(xs.min()), int(ys.min())
        lx2, ly2 = int(xs.max()) + 1, int(ys.max()) + 1
        crop_slice = person_crop_bgr[ly1:ly2, lx1:lx2]
        rgba, crop_source = _maybe_refine_with_fashn_api(crop_slice, rgba)

        layer_hint = _layer_hint(label)
        fashion_meta = gemini_analyzer.analyze_garment(
            rgba,
            layer_hint=layer_hint,
            label_type=label,
            parse_context={
                "parse_label": label,
                "detected_classes": _detected_parse_classes(label, parsing_result.label_masks),
                "parser": "fashn",
            },
        )

        part_id = f"{job_id}_person_{person_index}_fashn_{label}"
        rgba_crop_path = storage_service.save_crop_rgba(rgba, part_id)
        gbx1 = lx1 + crop_x1
        gby1 = ly1 + crop_y1
        gbw = lx2 - lx1
        gbh = ly2 - ly1
        pixel_area = int(np.sum(rgba[:, :, 3] > 0))
        subtype = str(fashion_meta.get("subtype") or label)
        primary_color = (fashion_meta.get("colors") or [{}])[0].get("name") if fashion_meta.get("colors") else None

        parts.append({
            "label": label,
            "rgba_crop_path": storage_service.get_relative_path(rgba_crop_path),
            "bbox": [gbx1, gby1, gbw, gbh],
            "pixel_area": pixel_area,
            "confidence": 0.88,
            "ingest": label not in {"bag", "accessory"},
            "parser_used": "fashn_gemini",
            "grabcut_refined": False,
            "cleanup_applied": True,
            "crop_source": crop_source,
            "fashion_meta": fashion_meta,
            "label_evidence": {
                "fashn_classes": _detected_parse_classes(label, parsing_result.label_masks),
            },
            "preview_meta": {
                "subtype": subtype,
                "primary_color": primary_color,
                "confidence_label": "high",
                "reasons": [f"FASHN parse + Gemini metadata: {subtype}"],
                "metadata_source": fashion_meta.get("metadata_source", "gemini"),
            },
            "parse_detected_classes": _detected_parse_classes(label, parsing_result.label_masks),
        })

    parts.sort(key=lambda p: p["pixel_area"], reverse=True)
    logger.info("FASHN→Gemini parser produced %d parts for job %s", len(parts), job_id)
    return parts


def parse_worn_person_garments(
    img_bgr: np.ndarray,
    *,
    job_id: str,
    person_idx: int = 0,
    person_bbox: Optional[List[float]] = None,
    person_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Entry for S3/S4/addon worn flows after YOLO person detection."""
    from pipeline.parsing.gemini_segmenter import crop_bbox_with_padding

    if person_bbox is not None:
        person_crop, crop_x1, crop_y1 = crop_bbox_with_padding(img_bgr, person_bbox, pad=12)
        local_mask = None
        if person_mask is not None:
            ch, cw = person_crop.shape[:2]
            local_mask = person_mask[crop_y1 : crop_y1 + ch, crop_x1 : crop_x1 + cw].copy()
        return parse_garments_fashn_gemini(
            person_crop,
            job_id=job_id,
            person_index=person_idx,
            crop_x1=crop_x1,
            crop_y1=crop_y1,
            person_mask=local_mask,
        )

    return parse_garments_fashn_gemini(
        img_bgr,
        job_id=job_id,
        person_index=person_idx,
        person_mask=person_mask,
    )
