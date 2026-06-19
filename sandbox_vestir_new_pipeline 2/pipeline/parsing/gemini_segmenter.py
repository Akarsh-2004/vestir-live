"""YOLO bbox + Gemini metadata + Gemini image-edit cutouts (no CV segmentation).

Step 1: YOLO detects people / garment regions (bounding boxes only).
Step 2: Gemini identifies garments + metadata and produces clean RGBA cutouts
        via multimodal image editing (``composer.gemini_image.extract_cutout_rgba``).
"""

from __future__ import annotations

import base64
import json
import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline.analysis.gemini_analyzer import gemini_analyzer
from pipeline.composer.gemini_image import GeminiImageError, extract_cutout_rgba
from pipeline.config import settings
from pipeline.services.storage_service import storage_service
from pipeline.vestir_addon.taxonomy import CATEGORY_TO_PARSE_LABEL

logger = logging.getLogger("VestirAI.GeminiSegmenter")

_DEFAULT_PAD = 20
_INGEST_CATEGORIES = frozenset({"top", "bottom", "outerwear", "dress", "shoes", "hat", "accessory"})

_CATEGORY_ALIASES = {
    "pants": "bottom",
    "trousers": "bottom",
    "jeans": "bottom",
    "shorts": "bottom",
    "skirt": "bottom",
    "shirt": "top",
    "tee": "top",
    "t-shirt": "top",
    "blouse": "top",
    "sweater": "top",
    "hoodie": "top",
    "jacket": "outerwear",
    "coat": "outerwear",
    "sneakers": "shoes",
    "boots": "shoes",
    "footwear": "shoes",
    "cap": "hat",
    "headwear": "hat",
}

_WORN_IDENTIFY_PROMPT = """This is a photo of a person wearing clothes.
Identify every distinct garment visible (top, bottom, outerwear, dress, shoes, hat).
For each garment return a JSON array where each item has:
{
  "name": string,
  "category": string,
  "bbox": {"x": float, "y": float, "w": float, "h": float},
  "colors": [{"name": string, "hex": string, "percentage": float}],
  "material": string,
  "pattern": string,
  "fit": string,
  "style": list of strings,
  "season": list of strings,
  "occasion": list of strings,
  "tags": list of strings
}
bbox values are normalized 0-1 (x,y top-left, w,h size) relative to THIS image crop only.
Rules:
- bbox must cover ONLY that garment's fabric — never hands, face, hair, skin, or other garments.
- bottom/pants/jeans: waist to ankles only; NEVER include footwear (stop above ~85% height).
- shoes: ONLY feet/shoes at bottom; NEVER include pants legs or cuffs.
- Each garment bbox must be mutually exclusive (no overlapping fabric regions).
Return ONLY the JSON array, no markdown."""


def _normalize_category(raw: str) -> str:
    key = str(raw or "").strip().lower().replace("_", "-")
    if key in _INGEST_CATEGORIES:
        return key
    return _CATEGORY_ALIASES.get(key, key)


def crop_bbox_with_padding(
    img_bgr: np.ndarray,
    bbox: List[float],
    *,
    pad: int = _DEFAULT_PAD,
) -> Tuple[np.ndarray, int, int]:
    """Crop *bbox* ``[x1,y1,x2,y2]`` with padding; return crop and origin."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    return img_bgr[cy1:cy2, cx1:cx2].copy(), cx1, cy1


def _encode_jpeg(img_bgr: np.ndarray, quality: int = 92) -> bytes:
    from pipeline.services.image_privacy import encode_for_external_api

    payload, _mime = encode_for_external_api(img_bgr, fmt="jpeg", jpeg_quality=quality)
    return payload


def _gemini_json(
    prompt: str,
    img_bgr: Optional[np.ndarray] = None,
    *,
    timeout: int = 30,
    expect_array: bool = False,
) -> Any:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required for Gemini segmenter")

    parts: List[Dict[str, Any]] = [{"text": prompt}]
    if img_bgr is not None:
        from pipeline.services.image_privacy import inline_data_for_gemini

        parts.append(inline_data_for_gemini(img_bgr, fmt="jpeg", jpeg_quality=92))

    payload = {
        "contents": [{"parts": parts}],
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
        if expect_array and not isinstance(parsed, list):
            if isinstance(parsed, dict):
                for key in ("garments", "items", "clothing"):
                    if isinstance(parsed.get(key), list):
                        return parsed[key]
            raise ValueError("Gemini returned non-array JSON for garment identification")
        return parsed


def _clip_bbox_for_category(category: str, bbox: List[float], ih: int, iw: int) -> List[float]:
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


def _parse_norm_bbox(entry: Dict[str, Any], iw: int, ih: int) -> Optional[List[float]]:
    bbox = entry.get("bbox") or {}
    if not isinstance(bbox, dict):
        return None
    x = float(bbox.get("x", 0.0))
    y = float(bbox.get("y", 0.0))
    bw = float(bbox.get("w", 0.0))
    bh = float(bbox.get("h", 0.0))
    if bw <= 0.01 or bh <= 0.01:
        return None
    x1 = max(0, min(iw - 1, int(x * iw)))
    y1 = max(0, min(ih - 1, int(y * ih)))
    x2 = max(x1 + 1, min(iw, int((x + bw) * iw)))
    y2 = max(y1 + 1, min(ih, int((y + bh) * ih)))
    return [float(x1), float(y1), float(x2), float(y2)]


def extract_garment_cutout(
    crop_bgr: np.ndarray,
    *,
    garment_name: str,
    category: str,
) -> Tuple[np.ndarray, str]:
    """Gemini image-edit cutout from a padded garment crop."""
    hint = garment_name.strip() or category
    crop_bytes = _encode_jpeg(crop_bgr)
    rgba_bytes, meta = extract_cutout_rgba(crop_bytes, category_hint=hint)
    rgba = cv2.imdecode(np.frombuffer(rgba_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim < 3:
        raise GeminiImageError("Gemini cutout decode failed")
    if rgba.shape[2] == 3:
        rgba = cv2.cvtColor(rgba, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = 255
    return rgba, meta.source_model


def identify_worn_garments(img_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """Send image to Gemini; return garment dicts with pixel bboxes."""
    ih, iw = img_bgr.shape[:2]
    raw = _gemini_json(_WORN_IDENTIFY_PROMPT, img_bgr, expect_array=True)
    if not isinstance(raw, list):
        return []

    garments: List[Dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        category = _normalize_category(str(entry.get("category", "")))
        if category not in _INGEST_CATEGORIES:
            continue
        pixel_bbox = _parse_norm_bbox(entry, iw, ih)
        if pixel_bbox is None:
            continue
        pixel_bbox = _clip_bbox_for_category(category, pixel_bbox, ih, iw)
        entry = dict(entry)
        entry["category"] = category
        entry["pixel_bbox"] = pixel_bbox
        garments.append(entry)
    return garments


def _metadata_from_identify(entry: Dict[str, Any], label: str) -> Dict[str, Any]:
    colors = entry.get("colors") or []
    style = entry.get("style") or []
    season = entry.get("season") or []
    occasion = entry.get("occasion") or []
    tags = list(entry.get("tags") or [])
    name = str(entry.get("name") or entry.get("category") or "garment")
    return {
        "garment_type": str(entry.get("category") or "top"),
        "fit": str(entry.get("fit") or "regular"),
        "material": str(entry.get("material") or "cotton"),
        "construction": "woven",
        "pattern": str(entry.get("pattern") or "solid"),
        "subtype": name,
        "brand": entry.get("brand"),
        "style": ", ".join(str(s) for s in style if s) or "casual",
        "occasion": ", ".join(str(s) for s in occasion if s) or "everyday",
        "season": ", ".join(str(s) for s in season if s) or "all-season",
        "archetype": "minimalist",
        "layering_role": "standalone",
        "pairing_suggestions": [],
        "colors": colors,
        "color_harmony": "neutral",
        "tags": tags[:10],
        "embedding_keywords": tags[:8] or [name, str(entry.get("category", "garment"))],
        "metadata_source": "gemini_identify",
        "layer_hint": None,
        "label_type": label,
    }


def _bgr_to_rgba_for_analyze(crop_bgr: np.ndarray) -> np.ndarray:
    rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = 255
    return rgba


def segment_flat_garment(
    img_bgr: np.ndarray,
    bbox: List[float],
    *,
    job_id: str,
    index: int = 0,
) -> Dict[str, Any]:
    """S1/S2: YOLO bbox → Gemini metadata + Gemini cutout."""
    crop_bgr, cx1, cy1 = crop_bbox_with_padding(img_bgr, bbox, pad=_DEFAULT_PAD)
    if crop_bgr.size == 0:
        raise ValueError("Empty flat-lay crop")

    fashion_meta = gemini_analyzer.analyze_garment(_bgr_to_rgba_for_analyze(crop_bgr))
    hint = str(fashion_meta.get("subtype") or fashion_meta.get("garment_type") or "garment")
    rgba, source_model = extract_garment_cutout(
        crop_bgr,
        garment_name=hint,
        category=str(fashion_meta.get("garment_type") or "garment"),
    )

    crop_path = storage_service.save_crop_rgba(rgba, job_id)
    x1, y1, x2, y2 = [int(v) for v in bbox]
    global_bbox = [x1, y1, x2 - x1, y2 - y1]
    pixel_area = int(np.sum(rgba[:, :, 3] > 0))

    return {
        "rgba": rgba,
        "rgba_crop_path": storage_service.get_relative_path(crop_path),
        "bbox": global_bbox,
        "pixel_area": pixel_area,
        "metadata": fashion_meta,
        "crop_source": source_model,
        "origin": (cx1, cy1),
    }


def segment_worn_garments(
    img_bgr: np.ndarray,
    *,
    job_id: str,
    person_index: int = 0,
    identify_image: Optional[np.ndarray] = None,
    origin_x: int = 0,
    origin_y: int = 0,
) -> List[Dict[str, Any]]:
    """S3/S4: Gemini garment list on *identify_image*, cutouts from *img_bgr* coords."""
    source = identify_image if identify_image is not None else img_bgr
    garments = identify_worn_garments(source)
    if not garments:
        logger.warning("Gemini worn identification returned no garments for job %s", job_id)
        return []

    parts: List[Dict[str, Any]] = []
    min_area = max(400, int(img_bgr.shape[0] * img_bgr.shape[1] * 0.003))

    for idx, garment in enumerate(garments):
        category = str(garment.get("category", ""))
        label = CATEGORY_TO_PARSE_LABEL.get(category)
        if not label:
            continue

        local_bbox = garment.get("pixel_bbox")
        if not local_bbox:
            continue

        if identify_image is not None:
            lx1, ly1, lx2, ly2 = [int(v) for v in local_bbox]
            global_bbox = [
                lx1 + origin_x,
                ly1 + origin_y,
                lx2 + origin_x,
                ly2 + origin_y,
            ]
        else:
            global_bbox = [int(v) for v in local_bbox]

        crop_bgr, _, _ = crop_bbox_with_padding(img_bgr, global_bbox, pad=_DEFAULT_PAD)
        if crop_bgr.size == 0:
            continue

        name = str(garment.get("name") or category)
        try:
            rgba, source_model = extract_garment_cutout(
                crop_bgr,
                garment_name=name,
                category=category,
            )
        except (GeminiImageError, Exception) as exc:
            logger.warning("Gemini cutout failed for %s (%s): %s", name, category, exc)
            continue

        pixel_area = int(np.sum(rgba[:, :, 3] > 0))
        if pixel_area < min_area:
            continue

        part_id = f"{job_id}_person_{person_index}_gemini_{category}_{idx}"
        rgba_crop_path = storage_service.save_crop_rgba(rgba, part_id)
        gx1, gy1, gx2, gy2 = global_bbox
        bbox_xywh = [gx1, gy1, gx2 - gx1, gy2 - gy1]
        fashion_meta = _metadata_from_identify(garment, label)
        confidence = 0.85

        parts.append({
            "label": label,
            "rgba_crop_path": storage_service.get_relative_path(rgba_crop_path),
            "bbox": bbox_xywh,
            "pixel_area": pixel_area,
            "confidence": round(confidence, 4),
            "ingest": label not in {"bag", "accessory"},
            "parser_used": "gemini_segmenter",
            "grabcut_refined": False,
            "cleanup_applied": False,
            "crop_source": source_model,
            "label_evidence": {
                "gemini_category": category,
                "gemini_name": name,
            },
            "preview_meta": {
                "subtype": name,
                "primary_color": (
                    (garment.get("colors") or [{}])[0].get("name")
                    if garment.get("colors")
                    else None
                ),
                "confidence_label": "high",
                "reasons": [f"Gemini segmenter: {name}"],
                "metadata_source": "gemini_identify",
            },
            "parse_detected_classes": [category, name],
            "fashion_meta": fashion_meta,
        })

    logger.info("Gemini segmenter produced %d parts for job %s", len(parts), job_id)
    return parts


def process_worn_image(
    image_rgb: np.ndarray,
    *,
    job_id: str,
    person_idx: int = 0,
    crops_dir: Optional[Path] = None,
    person_bbox: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """S3/S4 entry: Gemini garment identification + image-edit cutouts."""
    _ = crops_dir
    img_bgr = image_rgb
    if person_bbox is not None:
        person_crop, origin_x, origin_y = crop_bbox_with_padding(img_bgr, person_bbox, pad=12)
        return segment_worn_garments(
            img_bgr,
            job_id=job_id,
            person_index=person_idx,
            identify_image=person_crop,
            origin_x=origin_x,
            origin_y=origin_y,
        )
    return segment_worn_garments(
        img_bgr,
        job_id=job_id,
        person_index=person_idx,
    )


def save_person_preview(
    img_bgr: np.ndarray,
    bbox: List[float],
    *,
    job_id: str,
    person_index: int,
) -> Dict[str, Any]:
    """Opaque person crop for addon review UI (no mask PNG)."""
    crop_bgr, cx1, cy1 = crop_bbox_with_padding(img_bgr, bbox, pad=12)
    rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = 255
    cutout_dir = settings.storage_dir / "cutouts" / job_id
    cutout_dir.mkdir(parents=True, exist_ok=True)
    rgba_crop_abs = cutout_dir / f"person_{person_index}.png"
    cv2.imwrite(str(rgba_crop_abs), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return {
        "rgba_crop_path": storage_service.get_relative_path(rgba_crop_abs),
        "coverage_ratio": 1.0,
        "method_used": "gemini_segmenter",
        "crop_origin": (cx1, cy1),
    }
