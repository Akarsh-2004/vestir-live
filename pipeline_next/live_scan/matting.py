"""AI matting: rembg → alpha refinement fallback."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.detectors.sam2_segmenter import sam2_segmenter
from pipeline_next.parsing.garment_cleanup import cleanup_rgba_crop

logger = logging.getLogger("VestirAI.LiveScanMatting")

_rembg_session = None
_rembg_failed = False


def _load_rembg():
    global _rembg_session, _rembg_failed
    if _rembg_session is not None:
        return _rembg_session
    if _rembg_failed:
        return None
    try:
        from rembg import new_session

        _rembg_session = new_session("u2net")
        logger.info("rembg matting loaded")
        return _rembg_session
    except Exception as exc:
        logger.warning("rembg unavailable: %s", exc)
        _rembg_failed = True
        return None


def _refine_alpha(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    alpha = np.clip(alpha * 1.05, 0, 1)
    out = rgba.copy()
    out[:, :, 3] = (alpha * 255).astype(np.uint8)
    return out


def extract_garment_rgba(
    frame_bgr: np.ndarray,
    box: list[float],
    mask: np.ndarray,
) -> Optional[np.ndarray]:
    backend = (settings.live_scan_matting_backend or "refine").lower()

    if backend in ("rembg", "rmbg", "birefnet"):
        session = _load_rembg()
        if session is not None:
            try:
                from rembg import remove
                from PIL import Image

                x1, y1, x2, y2 = [int(v) for v in box]
                h, w = frame_bgr.shape[:2]
                crop = frame_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                if crop.size == 0:
                    return None
                pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                out = remove(pil, session=session)
                rgba = cv2.cvtColor(np.array(out), cv2.COLOR_RGBA2BGRA)
                cleaned = cleanup_rgba_crop(rgba, label="top_garment")
                if cleaned is not None and int(np.sum(cleaned[:, :, 3] > 0)) >= 80:
                    return cleaned
            except Exception as exc:
                logger.warning("rembg matting failed: %s", exc)

    try:
        rgba = sam2_segmenter.extract_transparent_crop(frame_bgr, mask, box)
        cleaned = cleanup_rgba_crop(rgba, label="top_garment")
        if cleaned is None:
            return None
        return _refine_alpha(cleaned)
    except Exception as exc:
        logger.warning("Matting fallback failed: %s", exc)
        return None
