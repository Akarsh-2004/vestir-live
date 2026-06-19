"""Build rich multimodal context for live-scan Gemini analysis."""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np

from pipeline_next.live_scan.types import QualityResult


def downscale_bgr(frame_bgr: np.ndarray, max_width: int = 512) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= max_width:
        return frame_bgr.copy()
    scale = max_width / float(w)
    return cv2.resize(
        frame_bgr,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA,
    )


def build_live_scan_context(
    scene_frame_bgr: np.ndarray,
    crop_rgba: np.ndarray,
    *,
    class_name: str,
    box: list[int],
    quality: Optional[QualityResult] = None,
    frame_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """Package scene + crop + metrics for Gemini live-scan prompts."""
    scene_small = downscale_bgr(scene_frame_bgr)
    metrics: Dict[str, Any] = {
        "detection_class": class_name,
        "box": box,
        "live_scan": True,
        "scene_type_hint": "wardrobe_rail_scan",
    }
    if frame_idx is not None:
        metrics["frame_idx"] = frame_idx
    if quality is not None:
        metrics["quality_score"] = quality.score
        metrics["quality_reasons"] = list(quality.reasons)
        metrics["sharpness"] = round(quality.blur_score, 1)
        metrics["occlusion"] = round(quality.occlusion, 3)
        metrics["visibility"] = round(quality.visibility, 3)
        metrics["lighting"] = round(quality.lighting, 3)
        metrics["mask_quality"] = round(quality.mask_quality, 3)

    return {
        "scene_frame_bgr": scene_small,
        "crop_rgba": crop_rgba,
        "parse_context": metrics,
    }
