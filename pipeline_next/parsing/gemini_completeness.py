from __future__ import annotations

import base64
import json
import logging
import urllib.request
from typing import Dict, List, Optional

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.detectors.sam2_segmenter import sam2_segmenter

logger = logging.getLogger("VestirAI.GeminiCompleteness")

_ALLOWED = [
    "hat", "sunglasses", "scarf", "top", "jacket", "vest", "dress", "skirt",
    "pants", "shorts", "belt", "bag", "shoes", "socks", "gloves", "watch", "jewelry",
]


def _gemini_json(prompt: str, img_bgr: np.ndarray, timeout: int = 12) -> Dict:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY unavailable")
    from pipeline_next.services.image_privacy import inline_data_for_gemini

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                inline_data_for_gemini(img_bgr, fmt="png"),
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        settings.gemini_generate_content_url(settings.gemini_api_key, model="gemini-1.5-flash"),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        return json.loads(text)


def find_missing_garments(img_bgr: np.ndarray, detected: List[str]) -> List[str]:
    prompt = (
        "You are a garment detection assistant. Given this image and a list of already-detected garments, "
        "identify ANY garments that are visible but missing from the list.\n"
        "Return ONLY JSON: {\"missing_garments\": [\"garment_type_1\", \"garment_type_2\"]}\n"
        f"Use these garment type names: {', '.join(_ALLOWED)}\n"
        "If nothing is missing return: {\"missing_garments\": []}\n"
        f"Already detected: {detected}. What is visibly missing?"
    )
    try:
        parsed = _gemini_json(prompt, img_bgr)
        items = [str(x).lower().strip() for x in parsed.get("missing_garments", [])]
        return [x for x in items if x in _ALLOWED]
    except Exception as exc:  # noqa: BLE001
        logger.debug("Gemini completeness list failed: %s", exc)
        return []


def get_missing_bbox(img_bgr: np.ndarray, item: str) -> Optional[List[float]]:
    prompt = (
        f"Give me the pixel bounding box of the {item} in this image as JSON: "
        "{x, y, w, h} normalized 0-1."
    )
    try:
        parsed = _gemini_json(prompt, img_bgr)
        x = float(parsed.get("x", 0.0))
        y = float(parsed.get("y", 0.0))
        w = float(parsed.get("w", 0.0))
        h = float(parsed.get("h", 0.0))
        if w <= 0 or h <= 0:
            return None
        ih, iw = img_bgr.shape[:2]
        x1 = max(0, min(iw - 1, int(x * iw)))
        y1 = max(0, min(ih - 1, int(y * ih)))
        x2 = max(x1 + 1, min(iw, int((x + w) * iw)))
        y2 = max(y1 + 1, min(ih, int((y + h) * ih)))
        return [float(x1), float(y1), float(x2), float(y2)]
    except Exception as exc:  # noqa: BLE001
        logger.debug("Gemini completeness bbox failed for %s: %s", item, exc)
        return None


def extract_missing_mask(img_bgr: np.ndarray, item: str) -> Optional[Dict[str, object]]:
    bbox = get_missing_bbox(img_bgr, item)
    if not bbox:
        return None
    try:
        mask = sam2_segmenter.refine_mask_from_box(img_bgr, bbox)
        if int(np.sum(mask > 0)) < 120:
            return None
        return {"item": item, "box": bbox, "mask": mask, "source": "gemini_completeness_pass"}
    except Exception as exc:  # noqa: BLE001
        logger.debug("Gemini completeness extraction failed for %s: %s", item, exc)
        return None
