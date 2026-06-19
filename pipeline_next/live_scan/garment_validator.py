"""Semantic garment validation — CLIP primary, heuristic fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.live_scan.background_validator import (
    GarmentValidation,
    validate_bbox_region,
    validate_isolated_garment,
)
from pipeline_next.live_scan.clip_engine import clip_engine
from pipeline_next.live_scan.types import Detection

logger = logging.getLogger("VestirAI.GarmentValidator")


@dataclass(frozen=True)
class SemanticValidation:
    valid: bool
    garment_confidence: float
    non_garment_confidence: float
    best_label: str
    source: str
    reason: str


def validate_crop_semantic(rgba: np.ndarray) -> SemanticValidation:
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    if settings.live_scan_validator_backend in ("clip", "siglip", "auto"):
        label, g_score, n_score, _ = clip_engine.classify(bgr)
        if n_score > g_score and n_score >= settings.live_scan_min_garment_confidence:
            return SemanticValidation(
                False, g_score, n_score, label, "clip",
                f"looks like {label} (not clothing)",
            )
        if g_score >= settings.live_scan_min_garment_confidence:
            return SemanticValidation(True, g_score, n_score, label, "clip", "ok")

    hv = validate_isolated_garment(rgba)
    return SemanticValidation(
        hv.valid,
        hv.confidence if hv.valid else 1.0 - hv.confidence,
        0.0 if hv.valid else hv.confidence,
        "heuristic",
        "heuristic",
        hv.reason,
    )


def validate_bbox_fast(frame_bgr: np.ndarray, det: Detection) -> SemanticValidation:
    """Lightweight bbox check for the frame loop — no CLIP."""
    hv = validate_bbox_region(frame_bgr, det)
    return SemanticValidation(hv.valid, hv.confidence, 0, "heuristic", "heuristic", hv.reason)


def validate_bbox_semantic(
    frame_bgr: np.ndarray,
    det: Detection,
    *,
    use_clip: bool = True,
) -> SemanticValidation:
    x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2
    crop = frame_bgr[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return SemanticValidation(False, 0, 1, "empty", "heuristic", "empty")

    if (
        use_clip
        and settings.live_scan_validator_backend in ("clip", "siglip", "auto")
    ):
        label, g_score, n_score, _ = clip_engine.classify(crop)
        if n_score > g_score and n_score >= 0.45:
            return SemanticValidation(False, g_score, n_score, label, "clip", "non-garment")
        if g_score >= 0.40:
            return SemanticValidation(True, g_score, n_score, label, "clip", "ok")

    hv = validate_bbox_region(frame_bgr, det)
    return SemanticValidation(hv.valid, hv.confidence, 0, "heuristic", "heuristic", hv.reason)
