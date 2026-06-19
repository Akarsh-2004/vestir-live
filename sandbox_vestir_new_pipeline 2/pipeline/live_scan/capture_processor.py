"""Quick preview metadata for live scan captures (full parse runs on finalize)."""

from __future__ import annotations

import logging
from typing import Any, Dict

import cv2
import numpy as np

logger = logging.getLogger("VestirAI.LiveScanCaptureProcessor")


def _dominant_color_name(crop: np.ndarray) -> str:
    if crop.size == 0:
        return "unknown"
    small = cv2.resize(crop, (32, 32))
    pixels = small.reshape(-1, 3).astype(np.float32)
    mean_bgr = pixels.mean(axis=0)
    b, g, r = mean_bgr
    if r > 180 and g > 180 and b > 180:
        return "white"
    if r < 60 and g < 60 and b < 60:
        return "black"
    if r > g and r > b:
        return "red" if r > 120 else "brown"
    if g > r and g > b:
        return "green"
    if b > r and b > g:
        return "blue"
    if abs(r - g) < 30 and r > b:
        return "beige"
    return "neutral"


def _map_category(class_name: str) -> str:
    name = class_name.lower()
    if any(k in name for k in ("shirt", "top", "tee", "blouse")):
        return "top"
    if any(k in name for k in ("pant", "jean", "trouser", "short")):
        return "bottom"
    if "dress" in name:
        return "dress"
    if any(k in name for k in ("jacket", "coat", "outer")):
        return "outerwear"
    return "top"


def preview_capture_attributes(
    crop_bgr: np.ndarray,
    *,
    class_name: str,
    confidence: float,
) -> Dict[str, Any]:
    """Lightweight preview attrs when Gemini is unavailable."""
    category = _map_category(class_name)
    color = _dominant_color_name(crop_bgr)
    return {
        "category": category,
        "subcategory": class_name.replace("_", " "),
        "primaryColor": color,
        "pattern": "solid",
        "material": "",
        "style": "casual",
        "confidence": round(min(confidence + 0.1, 0.95), 2),
        "detectionClass": class_name,
        "metadata_source": "vision_only",
        "occasion_tags": ["casual"],
        "description": f"{color.capitalize()} {category} (vision-only estimate)",
    }


def vision_only_fashion_meta(
    crop_bgr: np.ndarray,
    *,
    class_name: str,
    confidence: float,
    existing_attrs: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Offline metadata for vision-only live scan (no Gemini/FASHN)."""
    attrs = existing_attrs or preview_capture_attributes(
        crop_bgr, class_name=class_name, confidence=confidence
    )
    color = str(attrs.get("primaryColor") or "neutral")
    garment_type = str(attrs.get("category") or "top")
    return {
        "garment_type": garment_type,
        "subtype": str(attrs.get("subcategory") or class_name),
        "primary_color": color,
        "colors": [{"name": color}],
        "metadata_source": "vision_only",
        "tags": ["live_scan", "vision_only", garment_type],
    }


def _build_scan_description(meta: Dict[str, Any]) -> str:
    """One-line Gemini-style summary for the live-scan detail panel."""
    color = meta.get("primaryColor") or (
        (meta.get("colors") or [{}])[0].get("name") if meta.get("colors") else None
    )
    garment = meta.get("garment_type") or meta.get("category") or "garment"
    material = meta.get("material") or ""
    pattern = meta.get("pattern") or ""
    style = meta.get("style") or ""
    occasion = meta.get("occasion") or ""
    bits = [b for b in [color, pattern, material, garment] if b]
    headline = " ".join(str(b) for b in bits).strip().capitalize() or "Garment"
    extras: list[str] = []
    if style:
        extras.append(f"Style: {style}")
    if occasion:
        extras.append(f"Wear for {occasion}")
    return f"{headline}. {' '.join(extras)}".strip()


def gemini_meta_to_preview(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Map Gemini fashion_meta to live-scan UI preview attributes."""
    colors = meta.get("colors") or []
    primary = colors[0].get("name") if colors and isinstance(colors[0], dict) else None
    occasion_raw = meta.get("occasion") or ""
    if isinstance(occasion_raw, list):
        occasion_tags = [str(s) for s in occasion_raw if s]
    elif isinstance(occasion_raw, str) and occasion_raw:
        occasion_tags = [s.strip() for s in occasion_raw.split(",") if s.strip()]
    else:
        occasion_tags = list(meta.get("tags") or [])[:5]
    preview = {
        "category": str(meta.get("garment_type") or "top"),
        "subcategory": str(meta.get("subtype") or meta.get("garment_type") or "garment"),
        "primaryColor": primary or "neutral",
        "pattern": str(meta.get("pattern") or "solid"),
        "material": str(meta.get("material") or ""),
        "brand": meta.get("brand"),
        "style": str(meta.get("style") or ""),
        "confidence": 0.9,
        "metadata_source": meta.get("metadata_source", "gemini"),
        "tags": meta.get("tags") or [],
        "occasion_tags": occasion_tags,
        "description": _build_scan_description({
            **meta,
            "primaryColor": primary,
            "category": meta.get("garment_type"),
        }),
    }
    return preview


def enrich_capture_with_gemini(
    rgba: np.ndarray,
    *,
    class_name: str,
    scene_frame_bgr: np.ndarray | None = None,
    parse_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Live Gemini prediction on crop with optional full-scene context."""
    from pipeline.analysis.gemini_analyzer import gemini_analyzer

    ctx = dict(parse_context or {})
    ctx.setdefault("live_scan", True)
    ctx.setdefault("detection_class", class_name)

    try:
        meta = gemini_analyzer.analyze_garment(
            rgba,
            layer_hint="upper",
            parse_context=ctx,
            scene_bgr=scene_frame_bgr,
        )
        if str(meta.get("garment_type", "")).upper() in ("UNKNOWN", "GARMENT", ""):
            raise ValueError("low confidence garment")
        preview = gemini_meta_to_preview(meta)
        if ctx.get("display_context"):
            preview["display_context"] = ctx.get("display_context")
        elif meta.get("display_context"):
            preview["display_context"] = meta.get("display_context")
        return preview
    except Exception as exc:
        logger.warning("Live Gemini capture failed: %s", exc)
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        return preview_capture_attributes(bgr, class_name=class_name, confidence=0.5)
