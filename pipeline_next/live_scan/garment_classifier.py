"""Dedicated garment category classifier — YOLO label if fine-tuned, else CLIP."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from pipeline_next.live_scan.clip_engine import clip_engine
from pipeline_next.live_scan.fashion_taxonomy import parse_roboflow_label

CATEGORY_PROMPTS: tuple[str, ...] = (
    "a shirt",
    "a t-shirt",
    "a hoodie",
    "a sweater",
    "a jacket",
    "a coat",
    "a dress",
    "a skirt",
    "a pair of jeans",
    "a pair of pants",
    "a pair of shorts",
    "a blazer",
    "a cardigan",
    "a vest",
)


_PROMPT_TO_CATEGORY = {
    "a shirt": "top",
    "a t-shirt": "top",
    "a hoodie": "outerwear",
    "a sweater": "top",
    "a jacket": "outerwear",
    "a coat": "outerwear",
    "a dress": "dress",
    "a skirt": "bottom",
    "a pair of jeans": "bottom",
    "a pair of pants": "bottom",
    "a pair of shorts": "bottom",
    "a blazer": "outerwear",
    "a cardigan": "top",
    "a vest": "top",
}


def classify_garment_category(
    image_bgr: np.ndarray,
    *,
    detector_class_name: str | None = None,
) -> Tuple[str, str, float]:
    """Return (vestir_category, raw_label, confidence)."""
    if detector_class_name and detector_class_name not in ("garment", "unknown", ""):
        _base, display, category = parse_roboflow_label(detector_class_name)
        if _base != "garment":
            return category, display, 0.85

    label, g_score, n_score, probs = clip_engine.classify(
        image_bgr,
        garment_prompts=CATEGORY_PROMPTS,
        non_garment_prompts=("not clothing", "background"),
    )
    conf = float(probs.get(label, g_score))
    category = _PROMPT_TO_CATEGORY.get(label, "top")
    if g_score < n_score:
        return "unknown", label, conf
    return category, label, conf
