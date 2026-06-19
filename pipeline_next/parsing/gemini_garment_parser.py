"""Gemini garment detection + local segmentation for vestir-addon."""

from __future__ import annotations

import base64
import json
import logging
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.parsing.garment_cleanup import (
    _adaptive_skin_mask,
    cleanup_garment_asset,
    cleanup_rgba_crop,
    sanitize_rgba_transparency,
)
from pipeline_next.parsing.garment_refiner import garment_refiner
from pipeline_next.parsing.mask_cleanup import MaskCleanup
from pipeline_next.parsing.occlusion_repair import occlusion_repair
from pipeline_next.parsing.segformer_parser import infer_clothing_masks
from pipeline_next.services.model_registry import model_registry
from pipeline_next.services.storage_service import storage_service
from pipeline_next.vestir_addon.taxonomy import CATEGORY_TO_PARSE_LABEL

logger = logging.getLogger("VestirAI.GeminiGarmentParser")

_INGEST_CATEGORIES = frozenset({"top", "bottom", "outerwear", "dress", "shoes", "hat"})
_CATEGORY_TO_SEGFORMER = {
    "top": "top_garment",
    "outerwear": "outerwear",
    "dress": "top_garment",
    "bottom": "bottom_garment",
    "shoes": "footwear",
    "hat": "hat",
}

_CATEGORY_ALIASES = {
    "pants": "bottom",
    "trousers": "bottom",
    "jeans": "bottom",
    "shorts": "bottom",
    "skirt": "bottom",
    "shirt": "top",
    "top": "top",
    "tee": "top",
    "t-shirt": "top",
    "blouse": "top",
    "sweater": "top",
    "hoodie": "top",
    "jacket": "outerwear",
    "coat": "outerwear",
    "vest": "outerwear",
    "sneakers": "shoes",
    "boots": "shoes",
    "shoes": "shoes",
    "footwear": "shoes",
    "cap": "hat",
}


def _normalize_category(raw: str) -> str:
    key = str(raw or "").strip().lower().replace("_", "-")
    if key in _INGEST_CATEGORIES:
        return key
    return _CATEGORY_ALIASES.get(key, key)


def _gemini_json(prompt: str, img_bgr: np.ndarray, timeout: int = 25) -> Dict[str, Any]:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required for Gemini garment parsing")
    from pipeline_next.services.image_privacy import inline_data_for_gemini

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                inline_data_for_gemini(img_bgr, fmt="jpeg", jpeg_quality=90),
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        settings.gemini_generate_content_url(settings.gemini_api_key),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Gemini garment parse returned non-object JSON")
        return parsed


def _parse_bbox(entry: Dict[str, Any], iw: int, ih: int) -> Optional[List[float]]:
    bbox = entry.get("bbox") or {}
    if not isinstance(bbox, dict):
        return None
    x = float(bbox.get("x", 0.0))
    y = float(bbox.get("y", 0.0))
    w = float(bbox.get("w", 0.0))
    h = float(bbox.get("h", 0.0))
    if w <= 0.01 or h <= 0.01:
        return None
    x1 = max(0, min(iw - 1, int(x * iw)))
    y1 = max(0, min(ih - 1, int(y * ih)))
    x2 = max(x1 + 1, min(iw, int((x + w) * iw)))
    y2 = max(y1 + 1, min(ih, int((y + h) * ih)))
    return [float(x1), float(y1), float(x2), float(y2)]


def _clip_bbox_for_category(category: str, bbox: List[float], ih: int, iw: int) -> List[float]:
    """Nudge Gemini boxes into garment bands without crushing height."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    if category == "bottom":
        y1 = max(y1, int(ih * 0.30))
        y2 = min(y2, int(ih * 0.85))
        min_h = max(int(ih * 0.38), 48)
        if (y2 - y1) < min_h:
            y2 = min(int(ih * 0.85), y1 + min_h)
    elif category in {"top", "outerwear"}:
        y1 = min(y1, int(ih * 0.08))
        y2 = max(y2, y1 + max(int(ih * 0.18), 40))
        y2 = min(y2, int(ih * 0.78))
    elif category == "dress":
        y1 = min(y1, int(ih * 0.08))
        y2 = min(ih, max(y2, y1 + int(ih * 0.45)))
    elif category == "shoes":
        y1 = max(y1, int(ih * 0.72))
        min_h = max(int(ih * 0.14), 36)
        if (y2 - y1) < min_h:
            y2 = min(ih, y1 + min_h)
        pad_x = int((x2 - x1) * 0.08)
        x1 = max(0, x1 - pad_x)
        x2 = min(iw, x2 + pad_x)
    elif category == "hat":
        y2 = min(y2, int(ih * 0.30))

    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return bbox
    return [float(x1), float(y1), float(x2), float(y2)]


def _bbox_constraint_mask(shape: Tuple[int, int], local_bbox: List[float], pad: int = 12) -> np.ndarray:
    h, w = shape
    x1, y1, x2, y2 = [int(v) for v in local_bbox]
    out = np.zeros((h, w), dtype=np.uint8)
    out[
        max(0, y1 - pad) : min(h, y2 + pad),
        max(0, x1 - pad) : min(w, x2 + pad),
    ] = 255
    return out


def _bbox_seed_mask(shape: Tuple[int, int], local_bbox: List[float]) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = [int(v) for v in local_bbox]
    inset_x = max(2, int((x2 - x1) * 0.06))
    inset_y = max(2, int((y2 - y1) * 0.06))
    ix1 = max(0, x1 + inset_x)
    iy1 = max(0, y1 + inset_y)
    ix2 = min(w, x2 - inset_x)
    iy2 = min(h, y2 - inset_y)
    if ix2 > ix1 and iy2 > iy1:
        mask[iy1:iy2, ix1:ix2] = 255
    else:
        mask[y1:y2, x1:x2] = 255
    return mask


def _subtract_skin(mask: np.ndarray, region_bgr: np.ndarray, label: str) -> np.ndarray:
    if not np.any(mask > 0):
        return mask
    skin = _adaptive_skin_mask(region_bgr, mask)
    if label == "bottom_garment":
        h = mask.shape[0]
        band = np.zeros_like(mask)
        band[: max(1, int(h * 0.22)), :] = 255
        skin = cv2.bitwise_and(skin, band)
    cleaned = cv2.subtract(mask, skin)
    if int(np.sum(cleaned > 0)) < int(np.sum(mask > 0)) * 0.45:
        return mask
    return cleaned


_FASHN_RAW_CLASSES: Dict[str, Tuple[str, ...]] = {
    "top_garment": ("top", "scarf"),
    "outerwear": ("top", "scarf"),
    "bottom_garment": ("pants", "skirt", "belt"),
    "dress": ("dress",),
    "footwear": ("feet",),
    "hat": ("hat",),
}


def _merge_fashn_raw_mask(
    label: str,
    label_masks: Dict[str, np.ndarray],
) -> Optional[np.ndarray]:
    classes = _FASHN_RAW_CLASSES.get(label, ())
    merged: Optional[np.ndarray] = None
    for name in classes:
        m = label_masks.get(name)
        if m is None or not np.any(m > 0):
            continue
        merged = m.copy() if merged is None else cv2.bitwise_or(merged, m)
    return merged


def _mask_from_fashn(
    label: str,
    local_bbox: List[float],
    granular_masks: Dict[str, np.ndarray],
    person_mask: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    from pipeline_next.parsing.mask_refinement import refine_binary_mask

    base = granular_masks.get(label)
    if base is None or not np.any(base > 0):
        return None
    h, w = base.shape[:2]
    bbox_pad = 20 if label == "bottom_garment" else 12
    constrained = cv2.bitwise_and(base, _bbox_constraint_mask((h, w), local_bbox, pad=bbox_pad))
    if person_mask is not None and person_mask.shape[:2] == base.shape[:2]:
        constrained = cv2.bitwise_and(constrained, (person_mask > 0).astype(np.uint8) * 255)
    if int(np.sum(constrained > 0)) < 80:
        return None

    out = MaskCleanup.repair_silhouette(constrained, label=label)
    min_area = max(80, int(settings.min_component_area * 0.5))
    max_components = 2 if label in {"top_garment", "outerwear"} else 1
    out = MaskCleanup.filter_connected_components(out, min_area=min_area, max_components=max_components)
    out = MaskCleanup.fill_holes(out)
    return out


def _mask_from_segformer(
    category: str,
    local_bbox: List[float],
    segformer_masks: Dict[str, np.ndarray],
    person_mask: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    seg_key = _CATEGORY_TO_SEGFORMER.get(category)
    if not seg_key:
        return None
    base = segformer_masks.get(seg_key)
    if base is None or not np.any(base > 0):
        if category == "outerwear":
            base = segformer_masks.get("top_garment")
        if base is None or not np.any(base > 0):
            return None

    h, w = base.shape[:2]
    constrained = cv2.bitwise_and(base, _bbox_constraint_mask((h, w), local_bbox))
    if person_mask is not None and person_mask.shape[:2] == base.shape[:2]:
        constrained = cv2.bitwise_and(constrained, (person_mask > 0).astype(np.uint8) * 255)

    from pipeline_next.parsing.mask_refinement import refine_binary_mask

    repair = occlusion_repair.repair(seg_key, constrained, allowed_mask=person_mask)
    working = refine_binary_mask(repair.mask, label=seg_key, aggressive=False)
    working = MaskCleanup.repair_silhouette(working, label=seg_key)
    if label_in_bbox_pixels(working, local_bbox) < 120:
        return None
    return working


def label_in_bbox_pixels(mask: np.ndarray, local_bbox: List[float]) -> int:
    x1, y1, x2, y2 = [int(v) for v in local_bbox]
    roi = mask[max(0, y1):y2, max(0, x1):x2]
    return int(np.sum(roi > 0))


def _crop_mask_dict(
    masks: Dict[str, np.ndarray],
    y1: int,
    x1: int,
    h: int,
    w: int,
) -> Dict[str, np.ndarray]:
    return {k: m[y1 : y1 + h, x1 : x1 + w].copy() for k, m in masks.items()}


def _extract_garment_rgba(
    crop_bgr: np.ndarray,
    local_bbox: List[float],
    label: str,
    category: str,
    *,
    person_mask: Optional[np.ndarray] = None,
    segformer_masks: Optional[Dict[str, np.ndarray]] = None,
    fashn_masks: Optional[Dict[str, np.ndarray]] = None,
    fashn_label_masks: Optional[Dict[str, np.ndarray]] = None,
    debug_trail: Optional[Any] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    h, w = crop_bgr.shape[:2]
    working_mask: Optional[np.ndarray] = None
    crop_source = "gemini_grabcut"
    region_bgr = crop_bgr
    local_person = person_mask
    region_ox, region_oy = 0, 0

    if debug_trail is not None:
        if fashn_label_masks:
            raw_fashn = _merge_fashn_raw_mask(label, fashn_label_masks)
            if raw_fashn is not None:
                debug_trail.save_mask_overlay(
                    crop_bgr, raw_fashn, "02_raw_fashn_mask", set_baseline=True
                )
        if fashn_masks and label in fashn_masks:
            debug_trail.save_mask_overlay(
                crop_bgr, fashn_masks[label], "04_after_overlap_subtract"
            )

    fashn_mask = (
        _mask_from_fashn(label, local_bbox, fashn_masks, person_mask)
        if fashn_masks
        else None
    )
    seg_mask = (
        _mask_from_segformer(category, local_bbox, segformer_masks, person_mask)
        if segformer_masks
        else None
    )

    # FASHN human-parser is primary; clothes SegFormer only when passed as explicit fallback.
    if fashn_mask is not None and seg_mask is not None:
        from pipeline_next.parsing.mask_refinement import fuse_parser_masks

        working_mask, fusion = fuse_parser_masks(fashn_mask, seg_mask, label=label)
        crop_source = f"gemini_{fusion}"
    elif fashn_mask is not None:
        working_mask = fashn_mask
        crop_source = "fashn_primary"
    elif seg_mask is not None:
        working_mask = seg_mask
        crop_source = "segformer_fallback"

    if working_mask is not None:
        x1, y1, x2, y2 = [int(v) for v in local_bbox]
        pad = 4
        bx1 = max(0, x1 - pad)
        by1 = max(0, y1 - pad)
        bx2 = min(w, x2 + pad)
        by2 = min(h, y2 + pad)
        region_ox, region_oy = bx1, by1
        region_bgr = crop_bgr[by1:by2, bx1:bx2].copy()
        local_person = person_mask[by1:by2, bx1:bx2] if person_mask is not None else None
        working_mask = working_mask[by1:by2, bx1:bx2].copy()

    if working_mask is None:
        x1, y1, x2, y2 = [int(v) for v in local_bbox]
        pad = 4
        bx1 = max(0, x1 - pad)
        by1 = max(0, y1 - pad)
        bx2 = min(w, x2 + pad)
        by2 = min(h, y2 + pad)
        if bx2 <= bx1 + 8 or by2 <= by1 + 8:
            return None, None, crop_source

        region_bgr = crop_bgr[by1:by2, bx1:bx2].copy()
        rh, rw = region_bgr.shape[:2]
        rel_bbox = [
            float(max(0, x1 - bx1)),
            float(max(0, y1 - by1)),
            float(min(rw, x2 - bx1)),
            float(min(rh, y2 - by1)),
        ]
        seed_mask = _bbox_seed_mask((rh, rw), rel_bbox)
        local_person = None
        if person_mask is not None:
            local_person = person_mask[by1:by2, bx1:bx2]
            if local_person.shape[:2] == seed_mask.shape[:2]:
                seed_mask = cv2.bitwise_and(seed_mask, (local_person > 0).astype(np.uint8) * 255)
        try:
            working_mask = garment_refiner.refine_garment_mask(
                region_bgr,
                seed_mask,
                rel_bbox,
                iterations=3,
                allowed_mask=local_person,
            )
        except Exception as exc:
            logger.debug("Garment GrabCut refine failed: %s", exc)
            working_mask = seed_mask
        working_mask = _subtract_skin(working_mask, region_bgr, label)
        working_mask = MaskCleanup.repair_silhouette(working_mask, label=label)
        region_bgr = region_bgr
        local_person = local_person

    local_schp = None
    if fashn_label_masks:
        ch, cw = region_bgr.shape[:2]
        local_schp = _crop_mask_dict(fashn_label_masks, region_oy, region_ox, ch, cw)
    else:
        try:
            from pipeline_next.parsing.garment_cleanup import try_load_schp_label_masks

            local_schp = try_load_schp_label_masks(region_bgr)
        except Exception:
            local_schp = None

    lx1, ly1, lx2, ly2 = [float(v) for v in local_bbox]
    pad = 4
    rel_bbox = [
        max(0.0, lx1 - max(0, lx1 - pad)),
        max(0.0, ly1 - max(0, ly1 - pad)),
        float(region_bgr.shape[1]),
        float(region_bgr.shape[0]),
    ]
    ys, xs = np.where(working_mask > 0)
    if len(xs) > 0:
        rel_bbox = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]

    # GrabCut initialized from parser mask sharpens collars, sleeves, pant hems.
    use_grabcut = working_mask is not None and crop_source != "gemini_grabcut"
    cleanup = cleanup_garment_asset(
        region_bgr,
        working_mask,
        label,
        schp_label_masks=local_schp,
        allowed_mask=local_person,
        run_grabcut=use_grabcut,
        local_bbox=rel_bbox,
        debug_trail=debug_trail,
        leave_body_holes_transparent=True,
    )
    final_mask = cleanup.final_mask
    if not np.any(final_mask > 0):
        if debug_trail is not None:
            debug_trail.finish(quality_passed=False)
        return None, None, crop_source

    from pipeline_next.parsing.garment_cleanup import export_garment_rgba, mask_to_rgba
    from pipeline_next.parsing.mask_refinement import rgba_passes_quality

    preserve = bool(fashn_masks) or crop_source.startswith("fashn") or crop_source.startswith("gemini_f")
    rgba = export_garment_rgba(region_bgr, final_mask, label=label) if preserve else mask_to_rgba(
        region_bgr, final_mask, label=label, preserve_parser_silhouette=False
    )
    rgba = cleanup_rgba_crop(rgba, label=label, preserve_parser_silhouette=preserve)

    quality_ok = rgba.size > 0 and rgba_passes_quality(rgba, label)
    if debug_trail is not None:
        if quality_ok:
            debug_trail.save_rgba(rgba, "08_final_rgba")
        debug_trail.finish(quality_passed=quality_ok)

    if not quality_ok:
        return None, None, crop_source

    return rgba, final_mask, crop_source


def _build_prompt() -> str:
    return """You are a fashion vision expert analyzing a single person in this photo crop.

List EVERY distinct clothing item visibly worn on this person.
Return ONLY valid JSON:
{
  "garments": [
    {
      "category": "top" | "bottom" | "outerwear" | "dress" | "shoes" | "hat",
      "subtype": "jeans" | "t-shirt" | "sneakers" | "jacket" | ...,
      "confidence": 0.0,
      "bbox": { "x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0 },
      "color": "black",
      "reasons": ["short visual reason"]
    }
  ]
}

Rules:
- bbox: normalized 0-1 relative to THIS image (x,y top-left, w,h size).
- bbox must cover ONLY the fabric of that garment — NEVER include hands, fingers, face, hair, or bare skin.
- bottom/pants/jeans: from waist/hip line to ankles only; NEVER include footwear; stop above the shoe band (~85% image height).
- top/shirt: torso and sleeves fabric only; exclude hands and neck skin.
- shoes: ONLY feet/shoes at the bottom; NEVER include pants legs or cuffs; bbox must include full shoes (not a thin strip).
- Each garment bbox must cover ONLY that garment's fabric — no overlap with other garment regions.
- One entry per garment layer (jacket + shirt = 2 items).
- Dress only: category "dress" (no separate top+bottom).
- Skip skin, hair, bags, jewelry, background.
- confidence 0.0-1.0 for how clearly that garment is visible."""


def _dedupe_garments(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_category: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        cat = _normalize_category(str(entry.get("category", "")))
        if cat not in _INGEST_CATEGORIES:
            continue
        conf = float(entry.get("confidence", 0.5))
        prev = by_category.get(cat)
        if prev is None or conf > float(prev.get("confidence", 0.0)):
            entry["category"] = cat
            by_category[cat] = entry
    order = ("hat", "outerwear", "top", "dress", "bottom", "shoes")
    return [by_category[c] for c in order if c in by_category]


def identify_garments_in_person_crop(person_crop_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """Strict Gemini garment detection on a person crop (bboxes relative to crop pixels)."""
    ih, iw = person_crop_bgr.shape[:2]
    parsed = _gemini_json(_build_prompt(), person_crop_bgr)
    raw_garments = parsed.get("garments") or []
    if not isinstance(raw_garments, list):
        return []

    garments: List[Dict[str, Any]] = []
    for garment in _dedupe_garments([g for g in raw_garments if isinstance(g, dict)]):
        category = str(garment.get("category", ""))
        local_bbox = _parse_bbox(garment, iw, ih)
        if local_bbox is None:
            continue
        local_bbox = _clip_bbox_for_category(category, local_bbox, ih, iw)
        entry = dict(garment)
        entry["category"] = category
        entry["pixel_bbox"] = local_bbox
        garments.append(entry)
    return garments


def parse_garments_from_person_crop(
    person_crop_bgr: np.ndarray,
    *,
    job_id: str,
    person_index: int,
    crop_x1: int = 0,
    crop_y1: int = 0,
    person_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Gemini detects garments; SegFormer segments fabric (GrabCut fallback)."""
    ih, iw = person_crop_bgr.shape[:2]
    min_area = max(400, int(ih * iw * 0.003))

    local_person_mask = person_mask.copy() if person_mask is not None else None
    segformer_masks: Dict[str, np.ndarray] = {}
    if model_registry.get_segformer() is not None:
        try:
            segformer_masks, _ = infer_clothing_masks(person_crop_bgr, local_person_mask)
            logger.info(
                "SegFormer masks for Gemini parse: %s",
                [k for k, v in segformer_masks.items() if np.any(v > 0)],
            )
        except Exception as exc:
            logger.warning("SegFormer mask inference failed for Gemini parse: %s", exc)

    parsed = _gemini_json(_build_prompt(), person_crop_bgr)
    raw_garments = parsed.get("garments") or []
    if not isinstance(raw_garments, list):
        raw_garments = []

    garments = _dedupe_garments([g for g in raw_garments if isinstance(g, dict)])
    parts: List[Dict[str, Any]] = []

    for idx, garment in enumerate(garments):
        category = _normalize_category(str(garment.get("category", "")))
        label = CATEGORY_TO_PARSE_LABEL.get(category)
        if not label:
            continue

        local_bbox = _parse_bbox(garment, iw, ih)
        if local_bbox is None:
            continue
        local_bbox = _clip_bbox_for_category(category, local_bbox, ih, iw)

        rgba, _mask, crop_source = _extract_garment_rgba(
            person_crop_bgr,
            local_bbox,
            label,
            category,
            person_mask=local_person_mask,
            segformer_masks=segformer_masks or None,
        )
        if rgba is None:
            continue

        pixel_area = int(np.sum(rgba[:, :, 3] > 0))
        if pixel_area < min_area:
            continue

        part_id = f"{job_id}_person_{person_index}_gemini_{category}_{idx}"
        rgba_crop_path = storage_service.save_crop_rgba(rgba, part_id)

        lx1, ly1, lx2, ly2 = [int(v) for v in local_bbox]
        global_bbox = [
            lx1 + crop_x1,
            ly1 + crop_y1,
            lx2 - lx1,
            ly2 - ly1,
        ]

        subtype = str(garment.get("subtype") or "").strip()
        color = str(garment.get("color") or "").strip()
        confidence = float(garment.get("confidence", 0.75))
        reasons = [str(r) for r in (garment.get("reasons") or []) if r]
        gemini_reason = f"Gemini review: {category}"
        if subtype:
            gemini_reason += f" / {subtype}"
        gemini_reason += f" ({int(confidence * 100)}%)"
        if reasons:
            gemini_reason = reasons[0] if reasons[0].startswith("Gemini") else gemini_reason

        parts.append({
            "label": label,
            "rgba_crop_path": storage_service.get_relative_path(rgba_crop_path),
            "bbox": global_bbox,
            "pixel_area": pixel_area,
            "confidence": round(min(0.99, max(0.2, confidence)), 4),
            "ingest": label not in {"bag", "accessory"},
            "parser_used": "gemini",
            "grabcut_refined": True,
            "cleanup_applied": True,
            "crop_source": crop_source,
            "label_evidence": {
                "gemini_category": category,
                "gemini_subtype": subtype,
                "gemini_color": color,
            },
            "preview_meta": {
                "subtype": subtype or None,
                "primary_color": color.lower() if color else None,
                "confidence_label": (
                    "high" if confidence >= 0.8 else "medium" if confidence >= 0.55 else "low"
                ),
                "reasons": [gemini_reason],
                "metadata_source": "gemini_parse",
            },
            "parse_detected_classes": [category] + ([subtype] if subtype else []),
        })

    logger.info("Gemini garment parser produced %d segmented parts for job %s", len(parts), job_id)
    return parts
