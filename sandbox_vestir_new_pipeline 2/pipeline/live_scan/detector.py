"""Garment detection for live scan using the main pipeline YOLO detector."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pipeline.config import settings
from pipeline.detectors.duplicate_filter import suppress_duplicates
from pipeline.detectors.yolo_detector import yolo_detector
from pipeline.live_scan.types import Detection

logger = logging.getLogger("VestirAI.LiveScanDetector")


class LiveScanDetector:
    def __init__(self, conf_threshold: float = 0.38):
        self._conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray) -> list[Detection]:
        garments: list[dict[str, Any]] = suppress_duplicates(
            yolo_detector.detect_flat_lay_garments(frame, conf_threshold=self._conf_threshold),
            iou_threshold=0.4,
        )
        detections: list[Detection] = []
        for g in garments:
            box = g.get("box") or []
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            poly = g.get("polygon")
            detections.append(
                Detection(
                    track_id=-1,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(g.get("confidence", 0.0)),
                    class_name=str(g.get("class_name") or g.get("label") or "garment"),
                    class_id=int(g.get("class_id", 0)),
                    polygon=poly if isinstance(poly, list) else None,
                )
            )
        return detections

    @property
    def mode(self) -> str:
        return "yolo-seg+sam" if settings.live_scan_sam_crops else "yolo-seg"
