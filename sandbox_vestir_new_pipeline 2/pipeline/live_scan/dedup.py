"""Duplicate garment detection via CLIP embeddings."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

from pipeline.live_scan.clip_engine import clip_engine

logger = logging.getLogger("VestirAI.LiveScanDedup")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _histogram_signature(image_bgr: np.ndarray) -> np.ndarray | None:
    if image_bgr is None or image_bgr.size == 0:
        return None
    try:
        small = cv2.resize(image_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        vec = hist.astype(np.float32).flatten()
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
        return vec / norm
    except Exception:
        return None


class SessionDedupIndex:
    def __init__(self, threshold: float = 0.92, histogram_threshold: float = 0.88):
        self.threshold = threshold
        self.histogram_threshold = histogram_threshold
        self._embeddings: List[np.ndarray] = []
        self._histograms: List[np.ndarray] = []

    def is_duplicate(self, image_bgr: np.ndarray) -> Tuple[bool, float]:
        vec = clip_engine.embedding(image_bgr)
        if vec is not None:
            for saved in self._embeddings:
                sim = cosine_similarity(vec, saved)
                if sim >= self.threshold:
                    return True, sim

        hist = _histogram_signature(image_bgr)
        if hist is not None:
            for saved in self._histograms:
                sim = cosine_similarity(hist, saved)
                if sim >= self.histogram_threshold:
                    logger.debug("dedup_fallback=histogram sim=%.3f", sim)
                    return True, sim
        return False, 0.0

    def add(self, image_bgr: np.ndarray) -> None:
        vec = clip_engine.embedding(image_bgr)
        if vec is not None:
            self._embeddings.append(vec)
        hist = _histogram_signature(image_bgr)
        if hist is not None:
            self._histograms.append(hist)
