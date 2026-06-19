"""Segmentation backends: FastSAM → GrabCut fallback."""

from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.detectors.sam2_segmenter import sam2_segmenter

logger = logging.getLogger("VestirAI.LiveScanSegmentation")

_fastsam_model = None
_fastsam_failed = False


def _load_fastsam():
    global _fastsam_model, _fastsam_failed
    if _fastsam_model is not None:
        return _fastsam_model
    if _fastsam_failed:
        return None
    try:
        from ultralytics import FastSAM

        _fastsam_model = FastSAM("FastSAM-s.pt")
        logger.info("FastSAM loaded for live scan")
        return _fastsam_model
    except Exception as exc:
        logger.warning("FastSAM unavailable: %s", exc)
        _fastsam_failed = True
        return None


def _box_polygon(box: List[float], w: int, h: int) -> List[List[float]]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def segment_garment_mask(
    frame_bgr: np.ndarray,
    box: List[float],
    polygon: Optional[List[List[float]]] = None,
) -> np.ndarray:
    """Return binary mask (uint8 0/255) for garment region."""
    h, w = frame_bgr.shape[:2]
    backend = (settings.live_scan_segmentation_backend or "grabcut").lower()

    if backend in ("fastsam", "sam"):
        model = _load_fastsam()
        if model is not None:
            try:
                x1, y1, x2, y2 = [int(v) for v in box]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                results = model(frame_bgr, points=[[cx, cy]], labels=[1], verbose=False)
                if results and results[0].masks is not None:
                    mask_data = results[0].masks.data[0].cpu().numpy()
                    mask = (mask_data > 0.5).astype(np.uint8) * 255
                    if mask.shape[:2] != (h, w):
                        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                    if int(mask.sum()) > 80:
                        return mask
            except Exception as exc:
                logger.warning("FastSAM segment failed: %s", exc)

    poly = polygon if polygon and len(polygon) >= 3 else _box_polygon(box, w, h)
    try:
        return sam2_segmenter.refine_mask_from_polygon(frame_bgr, poly)
    except Exception as exc:
        logger.warning("GrabCut segment failed: %s", exc)
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = [int(v) for v in box]
        mask[max(0, y1):y2, max(0, x1):x2] = 255
        return mask
