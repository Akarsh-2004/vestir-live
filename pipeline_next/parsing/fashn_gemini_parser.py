"""YOLO person crop → FASHN API garment parse → Gemini metadata (local FASHN model fallback)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline_next.analysis.gemini_analyzer import gemini_analyzer
from pipeline_next.analysis.oklch_scorer import extract_fabric_dominant_colors
from pipeline_next.analysis.siglip_tagger import ColorNames
from pipeline_next.config import settings
from pipeline_next.parsing.fashn.inference import run_fashn_inference
from pipeline_next.parsing.garment_cleanup import (
    cleanup_garment_asset,
    cleanup_rgba_crop,
    finalize_fashn_api_cutout,
    grabcut_rgba_from_crop,
    prepare_rgba_for_addon_preview,
    sanitize_rgba_transparency,
    strip_dark_matte_background,
)
from pipeline_next.parsing.mask_cleanup import MaskCleanup
from pipeline_next.parsing.segformer_parser import infer_clothing_masks
from pipeline_next.parsing.semantic_mapper import semantic_mapper
from pipeline_next.services.model_registry import model_registry
from pipeline_next.services.storage_service import storage_service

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


def _rgba_quality_ok(rgba: np.ndarray, label: str) -> bool:
    """Reject broken masks (slivers, fragments, holes) before review cards."""
    from pipeline_next.parsing.mask_refinement import rgba_passes_quality

    return rgba_passes_quality(rgba, label)


def _fabric_primary_color(rgba: np.ndarray) -> Optional[str]:
    colors = extract_fabric_dominant_colors(rgba, num_colors=2)
    if not colors:
        return None
    top = colors[0]
    return ColorNames.get_closest_name(top["rgb"], top.get("oklch"))


def _crop_mask_dict(
    masks: Dict[str, np.ndarray],
    y1: int,
    x1: int,
    h: int,
    w: int,
) -> Dict[str, np.ndarray]:
    return {k: m[y1 : y1 + h, x1 : x1 + w].copy() for k, m in masks.items()}


def _mask_in_bbox(
    full_mask: np.ndarray,
    local_bbox: List[float],
    *,
    pad: int = 8,
) -> np.ndarray:
    ih, iw = full_mask.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in local_bbox]
    band = np.zeros((ih, iw), dtype=np.uint8)
    band[
        max(0, y1 - pad) : min(ih, y2 + pad),
        max(0, x1 - pad) : min(iw, x2 + pad),
    ] = 255
    return cv2.bitwise_and(full_mask, band)


def _rgba_from_local_fashn_mask(
    person_crop_bgr: np.ndarray,
    label: str,
    local_bbox: List[float],
    *,
    granular_masks: Dict[str, np.ndarray],
    label_masks: Dict[str, np.ndarray],
    person_mask: Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], str]:
    """Fabric-only RGBA from local FASHN human-parser masks (not cloud bg-remove)."""
    from pipeline_next.parsing.gemini_segmenter import crop_bbox_with_padding

    raw_mask = granular_masks.get(label)
    if raw_mask is None:
        return None, "missing_mask"

    constrained = _mask_in_bbox(raw_mask, local_bbox)
    cleaned_mask, _, _ = MaskCleanup.clean_mask(constrained)
    if not np.any(cleaned_mask > 0):
        return None, "empty_mask"
    if label in {"top_garment", "bottom_garment", "dress"}:
        cleaned_mask = _largest_component_only(cleaned_mask)
    if person_mask is not None and person_mask.shape[:2] == cleaned_mask.shape[:2]:
        cleaned_mask = cv2.bitwise_and(cleaned_mask, (person_mask > 0).astype(np.uint8) * 255)
    if not np.any(cleaned_mask > 0):
        return None, "empty_mask"

    crop_bgr, ox, oy = crop_bbox_with_padding(person_crop_bgr, local_bbox, pad=15)
    if crop_bgr.size == 0:
        return None, "empty_crop"
    ch, cw = crop_bgr.shape[:2]
    local_mask = cleaned_mask[oy : oy + ch, ox : ox + cw]
    if not np.any(local_mask > 0):
        return None, "empty_mask"

    local_allowed = None
    if person_mask is not None and person_mask.shape[:2] == cleaned_mask.shape[:2]:
        local_allowed = person_mask[oy : oy + ch, ox : ox + cw]

    ys, xs = np.where(local_mask > 0)
    rel_bbox = [0.0, 0.0, float(cw), float(ch)]
    if len(xs) > 0:
        rel_bbox = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]

    cleanup_result = cleanup_garment_asset(
        crop_bgr,
        local_mask,
        label,
        schp_label_masks=_crop_mask_dict(label_masks, oy, ox, ch, cw),
        allowed_mask=local_allowed,
        run_grabcut=True,
        local_bbox=rel_bbox,
        leave_body_holes_transparent=True,
    )
    final_mask = cleanup_result.final_mask
    from pipeline_next.parsing.garment_cleanup import _alpha_is_bbox_like, export_garment_rgba

    if int(np.sum(final_mask > 0)) < 80 or _alpha_is_bbox_like(final_mask):
        rgba = grabcut_rgba_from_crop(crop_bgr, label=label)
        return rgba, "grabcut_fallback"

    rgba = export_garment_rgba(crop_bgr, final_mask, label=label)
    rgba = cleanup_rgba_crop(rgba, label=label, preserve_parser_silhouette=True)
    if rgba is None or int(np.sum(rgba[:, :, 3] > 0)) < 80:
        rgba = grabcut_rgba_from_crop(crop_bgr, label=label)
        return rgba, "grabcut_fallback"
    return rgba, "fashn_local_mask"


def _cutout_with_fashn_api(
    crop_bgr: np.ndarray,
    mask_rgba: np.ndarray,
    *,
    label: str,
    worn_garment: bool = True,
) -> tuple[np.ndarray, str]:
    """Cloud bg-remove is for flat-lay/product shots — not person garment crops."""
    if worn_garment:
        return mask_rgba, "fashn_local"
    if not settings.fashion_api_key or not settings.fashn_api_bg_remove:
        return mask_rgba, "fashn_local"
    try:
        from pipeline_next.parsing.fashn_api_client import background_remove_rgba

        api_rgba = background_remove_rgba(crop_bgr, garment_name=label)
        if api_rgba is not None:
            return finalize_fashn_api_cutout(
                crop_bgr, api_rgba, label=label, garment_name=label
            )
        logger.warning("FASHN API background-remove returned empty cutout; using local mask")
    except Exception as exc:  # noqa: BLE001
        logger.warning("FASHN API background-remove failed (%s); using local mask", exc)
    return mask_rgba, "fashn_local"


def _lazy_segformer_masks(
    person_crop_bgr: np.ndarray,
    person_mask: Optional[np.ndarray],
    cache: Dict[str, Any],
    *,
    job_id: str,
) -> Dict[str, np.ndarray]:
    """Load clothes SegFormer-B2 only when WORN_SEGFORMER_FALLBACK=1 and FASHN cutout fails."""
    if cache.get("loaded"):
        return cache.get("masks") or {}
    cache["loaded"] = True
    if not settings.worn_segformer_fallback:
        logger.debug("Worn parse job %s: SegFormer fallback disabled", job_id)
        return {}
    if model_registry.get_segformer() is None:
        logger.debug("Worn parse job %s: SegFormer model not loaded", job_id)
        return {}
    try:
        masks, _ = infer_clothing_masks(person_crop_bgr, person_mask)
        cache["masks"] = masks
        logger.info(
            "Worn parse lazy SegFormer fallback for job %s: %s",
            job_id,
            [k for k, v in masks.items() if np.any(v > 0)],
        )
        return masks
    except Exception as exc:
        logger.warning("SegFormer fallback failed for worn parse job %s: %s", job_id, exc)
        return {}


def _parse_garments_fashn_api(
    person_crop_bgr: np.ndarray,
    *,
    job_id: str,
    person_index: int,
    crop_x1: int = 0,
    crop_y1: int = 0,
    person_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Gemini bboxes + FASHN human-parser masks (SegFormer optional lazy fallback)."""
    from pipeline_next.parsing.gemini_garment_parser import (
        _extract_garment_rgba,
        identify_garments_in_person_crop,
    )
    from pipeline_next.parsing.gemini_segmenter import crop_bbox_with_padding
    from pipeline_next.vestir_addon.taxonomy import CATEGORY_TO_PARSE_LABEL

    ih, iw = person_crop_bgr.shape[:2]
    min_pixels = max(400, int(ih * iw * 0.003))
    garments = identify_garments_in_person_crop(person_crop_bgr)
    if not garments:
        logger.warning("FASHN worn parse: Gemini found no garments for job %s", job_id)
        return []

    person_crop_rgb = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGB)
    parsing_result = run_fashn_inference(person_crop_rgb)
    granular_masks = semantic_mapper.map_fashn_to_granular_parts(parsing_result.label_masks)
    if not granular_masks:
        logger.warning("FASHN worn parse: no granular masks for job %s", job_id)

    segformer_cache: Dict[str, Any] = {}
    segformer_used = False

    dress_mask = (granular_masks or {}).get("dress")
    dress_dominant = False
    if dress_mask is not None:
        dress_pixels = int(np.sum(dress_mask > 0))
        dress_dominant = dress_pixels >= max(min_pixels * 2, int(ih * iw * 0.05))

    parts: List[Dict[str, Any]] = []
    pending_meta: List[Dict[str, Any]] = []
    for idx, garment in enumerate(garments):
        category = str(garment.get("category", ""))
        label = CATEGORY_TO_PARSE_LABEL.get(category)
        local_bbox = garment.get("pixel_bbox")
        if not label or not local_bbox:
            continue
        if dress_dominant and label in {"top_garment", "bottom_garment"}:
            continue
        garment_name = str(garment.get("subtype") or garment.get("name") or category)

        rgba: Optional[np.ndarray] = None
        crop_source = "missing"

        from pipeline_next.parsing.extraction_debug import make_trail

        debug_trail = make_trail(job_id, label, category, garment_index=idx)
        rgba, _, crop_source = _extract_garment_rgba(
            person_crop_bgr,
            local_bbox,
            label,
            category,
            person_mask=person_mask,
            fashn_masks=granular_masks or None,
            fashn_label_masks=parsing_result.label_masks,
            debug_trail=debug_trail,
        )
        if rgba is not None and not _rgba_quality_ok(rgba, label):
            logger.warning(
                "FASHN primary cutout low quality for %s job %s",
                category,
                job_id,
            )
            rgba = None

        if rgba is None and settings.worn_segformer_fallback:
            sf_masks = _lazy_segformer_masks(
                person_crop_bgr, person_mask, segformer_cache, job_id=job_id
            )
            if sf_masks:
                segformer_used = True
                rgba, _, crop_source = _extract_garment_rgba(
                    person_crop_bgr,
                    local_bbox,
                    label,
                    category,
                    person_mask=person_mask,
                    segformer_masks=sf_masks,
                    fashn_masks=granular_masks or None,
                    fashn_label_masks=parsing_result.label_masks,
                    debug_trail=debug_trail,
                )
                if rgba is not None and not _rgba_quality_ok(rgba, label):
                    logger.warning(
                        "SegFormer fallback cutout low quality for %s job %s",
                        category,
                        job_id,
                    )
                    rgba = None

        if rgba is None and granular_masks:
            rgba, crop_source = _rgba_from_local_fashn_mask(
                person_crop_bgr,
                label,
                local_bbox,
                granular_masks=granular_masks,
                label_masks=parsing_result.label_masks,
                person_mask=person_mask,
            )
            if rgba is not None and not _rgba_quality_ok(rgba, label):
                logger.warning(
                    "FASHN mask cutout low quality for %s job %s — GrabCut fallback",
                    category,
                    job_id,
                )
                rgba = None

        if rgba is None:
            crop_bgr, _, _ = crop_bbox_with_padding(person_crop_bgr, local_bbox, pad=15)
            if crop_bgr.size > 0:
                rgba = grabcut_rgba_from_crop(crop_bgr, label=label)
                crop_source = "grabcut_fallback"

        if rgba is None or not _rgba_quality_ok(rgba, label):
            logger.warning("All worn cutout paths failed for %s in job %s", category, job_id)
            continue

        fabric_color = _fabric_primary_color(rgba)
        lx1, ly1, lx2, ly2 = [int(v) for v in local_bbox]
        debug_dir = None
        if debug_trail is not None and debug_trail.out_dir is not None:
            try:
                debug_dir = str(debug_trail.out_dir.relative_to(settings.storage_dir))
            except ValueError:
                debug_dir = str(debug_trail.out_dir)
        pending_meta.append({
            "rgba": rgba,
            "label": label,
            "category": category,
            "garment_name": garment_name,
            "crop_source": crop_source,
            "fabric_color": fabric_color,
            "local_bbox": [lx1, ly1, lx2, ly2],
            "debug_dir": debug_dir,
            "idx": idx,
        })

    def _finalize_part(entry: Dict[str, Any]) -> Dict[str, Any]:
        rgba = entry["rgba"]
        label = entry["label"]
        layer_hint = _layer_hint(label)
        analysis_img = prepare_rgba_for_addon_preview(rgba)
        fashion_meta = gemini_analyzer.analyze_garment(
            analysis_img,
            layer_hint=layer_hint,
            label_type=label,
            parse_context={"parse_label": label, "parser": "fashn_gemini"},
        )
        gemini_color = (fashion_meta.get("colors") or [{}])[0].get("name") if fashion_meta.get("colors") else None
        primary_color = entry["fabric_color"] or gemini_color
        category = entry["category"]
        idx = entry["idx"]
        lx1, ly1, lx2, ly2 = entry["local_bbox"]
        crop_source = entry["crop_source"]
        part_id = f"{job_id}_person_{person_index}_fashn_gemini_{category}_{idx}"
        rgba_crop_path = storage_service.save_crop_rgba(
            prepare_rgba_for_addon_preview(rgba), part_id
        )
        return {
            "label": label,
            "rgba_crop_path": storage_service.get_relative_path(rgba_crop_path),
            "bbox": [lx1 + crop_x1, ly1 + crop_y1, lx2 - lx1, ly2 - ly1],
            "pixel_area": int(np.sum(rgba[:, :, 3] > 0)),
            "confidence": 0.88,
            "ingest": label not in {"bag", "accessory"},
            "parser_used": "fashn_gemini",
            "grabcut_refined": crop_source
            in {"grabcut", "grabcut_fallback", "shaped_grabcut", "fashn_api+shaped"},
            "cleanup_applied": True,
            "crop_source": crop_source,
            "fashion_meta": fashion_meta,
            "preview_meta": {
                "subtype": fashion_meta.get("subtype"),
                "primary_color": primary_color,
                "color_source": "fabric_kmeans" if entry["fabric_color"] else "gemini",
                "confidence_label": "high",
                "reasons": [f"FASHN fabric mask + Gemini metadata ({entry['garment_name']})"],
                "metadata_source": fashion_meta.get("metadata_source", "gemini"),
            },
            "parse_detected_classes": _detected_parse_classes(label, parsing_result.label_masks),
            "extraction_debug_dir": entry["debug_dir"],
        }

    if pending_meta:
        workers = min(4, len(pending_meta))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_finalize_part, pending_meta))

    logger.info(
        "FASHN worn parse produced %d parts for job %s (segformer_fallback=%s)",
        len(parts),
        job_id,
        segformer_used,
    )
    return parts


def _parse_garments_fashn_local(
    person_crop_bgr: np.ndarray,
    *,
    job_id: str,
    person_index: int,
    crop_x1: int = 0,
    crop_y1: int = 0,
    person_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Local FASHN human-parser masks when cloud API parse is unavailable."""
    crop_h, crop_w = person_crop_bgr.shape[:2]
    min_pixels = max(400, int(crop_h * crop_w * 0.003))
    person_crop_rgb = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGB)
    parsing_result = run_fashn_inference(person_crop_rgb)
    granular_masks = semantic_mapper.map_fashn_to_granular_parts(parsing_result.label_masks)
    if not granular_masks:
        logger.warning("Local FASHN produced no granular garment masks for job %s", job_id)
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
        )
        final_mask = cleanup_result.final_mask
        if int(np.sum(final_mask > 0)) < min_pixels // 2:
            continue

        full_rgba = cv2.cvtColor(cleanup_result.completed_bgr, cv2.COLOR_BGR2RGBA)
        full_rgba[:, :, 3] = final_mask
        rgba = cleanup_rgba_crop(full_rgba, label=label)
        if rgba is None or int(np.sum(rgba[:, :, 3] > 0)) < min_pixels // 2:
            continue

        ys, xs = np.where(final_mask > 0)
        lx1, ly1 = int(xs.min()), int(ys.min())
        lx2, ly2 = int(xs.max()) + 1, int(ys.max()) + 1
        crop_slice = person_crop_bgr[ly1:ly2, lx1:lx2]
        rgba, crop_source = _cutout_with_fashn_api(
            crop_slice, rgba, label=label, worn_garment=True
        )
        rgba = strip_dark_matte_background(rgba)
        rgba = cleanup_rgba_crop(rgba, label=label)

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
        rgba_crop_path = storage_service.save_crop_rgba(
            prepare_rgba_for_addon_preview(rgba), part_id
        )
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
            "parser_used": "fashn_api" if crop_source == "fashn_api" else "fashn_gemini",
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
    logger.info("Local FASHN parse produced %d parts for job %s", len(parts), job_id)
    return parts


def parse_garments_fashn_gemini(
    person_crop_bgr: np.ndarray,
    *,
    job_id: str,
    person_index: int,
    crop_x1: int = 0,
    crop_y1: int = 0,
    person_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """FASHN API garment isolation when keyed; local FASHN model as fallback."""
    if person_crop_bgr.size == 0:
        return []

    use_api = bool(settings.fashion_api_key) and settings.fashn_parse_via_api
    logger.info(
        "FASHN→Gemini parse job %s: api_primary=%s api_key=%s",
        job_id,
        use_api,
        bool(settings.fashion_api_key),
    )

    if use_api:
        parts = _parse_garments_fashn_api(
            person_crop_bgr,
            job_id=job_id,
            person_index=person_index,
            crop_x1=crop_x1,
            crop_y1=crop_y1,
            person_mask=person_mask,
        )
        if parts:
            return parts
        logger.warning("FASHN API parse returned no parts for job %s — trying local model", job_id)

    try:
        return _parse_garments_fashn_local(
            person_crop_bgr,
            job_id=job_id,
            person_index=person_index,
            crop_x1=crop_x1,
            crop_y1=crop_y1,
            person_mask=person_mask,
        )
    except Exception as exc:
        logger.warning("Local FASHN parse failed for job %s: %s", job_id, exc)
        if settings.fashion_api_key and not use_api:
            return _parse_garments_fashn_api(
                person_crop_bgr,
                job_id=job_id,
                person_index=person_index,
                crop_x1=crop_x1,
                crop_y1=crop_y1,
                person_mask=person_mask,
            )
        raise


def parse_worn_person_garments(
    img_bgr: np.ndarray,
    *,
    job_id: str,
    person_idx: int = 0,
    person_bbox: Optional[List[float]] = None,
    person_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Entry for S3/S4/addon worn flows after YOLO person detection."""
    from pipeline_next.parsing.gemini_segmenter import crop_bbox_with_padding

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
