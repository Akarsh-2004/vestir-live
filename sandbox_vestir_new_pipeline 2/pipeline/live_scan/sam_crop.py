"""SAM-style garment crops — segmentation + matting pipeline."""

from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from pipeline.live_scan.matting import extract_garment_rgba
from pipeline.live_scan.segmentation import segment_garment_mask

logger = logging.getLogger("VestirAI.LiveScanSamCrop")


def extract_sam_garment_rgba(
    frame_bgr: np.ndarray,
    box: List[float],
    polygon: Optional[List[List[float]]] = None,
    *,
    fused_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Segment + matte garment crop (FastSAM/rembg with GrabCut/refine fallback)."""
    try:
        mask = fused_mask if fused_mask is not None else segment_garment_mask(
            frame_bgr, box, polygon
        )
        rgba = extract_garment_rgba(frame_bgr, box, mask)
        if rgba is None or int(np.sum(rgba[:, :, 3] > 0)) < 80:
            return None
        return rgba
    except Exception as exc:
        logger.warning("Perception crop failed: %s", exc)
        return None


def bbox_crop_bgr(frame_bgr: np.ndarray, box: List[int], pad: int = 4) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = frame_bgr.shape[:2]
    y1p = max(0, y1 - pad)
    y2p = min(h, y2 + pad)
    x1p = max(0, x1 - pad)
    x2p = min(w, x2 + pad)
    return frame_bgr[y1p:y2p, x1p:x2p].copy()
