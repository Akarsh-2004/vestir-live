"""Fashion-aware detection — fine-tuned YOLO when available, COCO YOLO-seg fallback."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pipeline_next.detectors.duplicate_filter import suppress_duplicates
from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.live_scan.fashion_taxonomy import parse_roboflow_label
from pipeline_next.live_scan.fashion_yolo import detect_fashion_garments, fashion_yolo_available
from pipeline_next.live_scan.types import Detection

logger = logging.getLogger("VestirAI.FashionDetector")

# COCO / common YOLO names mapped to fashion taxonomy (fallback path)
_FASHION_CLASS_MAP: dict[str, str] = {
    "tie": "tie",
    "handbag": "bag",
    "backpack": "bag",
    "suitcase": "bag",
    "sports ball": "accessory",
    "umbrella": "accessory",
}

_GARMENT_KEYWORDS = (
    "shirt", "top", "dress", "pant", "jean", "jacket", "coat", "skirt",
    "sweater", "hoodie", "vest", "suit", "blazer", "short", "legging",
)


def _normalize_coco_class(raw: str) -> str:
    name = raw.lower().strip()
    if name in _FASHION_CLASS_MAP:
        return _FASHION_CLASS_MAP[name]
    if any(k in name for k in _GARMENT_KEYWORDS):
        return name
    if name in ("garment", "clothing", "apparel"):
        return "garment"
    return name


def _detect_coco_fallback(frame: np.ndarray, conf_threshold: float) -> list[Detection]:
    garments: list[dict[str, Any]] = suppress_duplicates(
        yolo_detector.detect_flat_lay_garments(frame, conf_threshold=conf_threshold),
        iou_threshold=0.4,
    )
    out: list[Detection] = []
    for g in garments:
        box = g.get("box") or []
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        raw_name = str(g.get("class_name") or g.get("label") or "garment")
        out.append(
            Detection(
                track_id=-1,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=float(g.get("confidence", 0.0)),
                class_name=_normalize_coco_class(raw_name),
                class_id=int(g.get("class_id", 0)),
                polygon=g.get("polygon") if isinstance(g.get("polygon"), list) else None,
            )
        )
    return out


class FashionDetector:
    def __init__(self, conf_threshold: float = 0.28):
        self._conf = conf_threshold
        self._use_fashion_yolo = fashion_yolo_available()
        if self._use_fashion_yolo:
            logger.info("FashionDetector using fine-tuned garment-classifier YOLO")
        else:
            logger.info(
                "FashionDetector using COCO YOLO-seg fallback "
                "(run scripts/train_garment_yolo.py to fine-tune)"
            )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._use_fashion_yolo:
            try:
                dets = detect_fashion_garments(frame, conf_threshold=self._conf)
                if dets:
                    return dets
            except Exception as exc:
                logger.warning("Fashion YOLO failed, falling back to COCO: %s", exc)
        return _detect_coco_fallback(frame, self._conf)

    @property
    def mode(self) -> str:
        if self._use_fashion_yolo:
            return "fashion-yolo-finetuned"
        return "fashion-yolo-seg-coco-fallback"


def classify_from_detection_class(class_name: str) -> tuple[str, str, float]:
    """Map detector class label → (vestir_category, display_name, confidence hint)."""
    _base, display, category = parse_roboflow_label(class_name)
    return category, display, 0.85 if _base != "garment" else 0.5
