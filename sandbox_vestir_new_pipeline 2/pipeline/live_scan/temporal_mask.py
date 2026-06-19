"""Temporal mask fusion per track."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class TemporalMaskBuffer:
    def __init__(self, max_frames: int = 15):
        self.max_frames = max(1, max_frames)
        self._buffers: dict[int, deque[np.ndarray]] = {}

    def push(self, track_id: int, mask: np.ndarray) -> None:
        buf = self._buffers.setdefault(track_id, deque(maxlen=self.max_frames))
        buf.append(mask.astype(np.float32) / 255.0)

    def fused_mask(self, track_id: int) -> np.ndarray | None:
        buf = self._buffers.get(track_id)
        if not buf:
            return None
        stack = np.stack(list(buf), axis=0)
        fused = (np.median(stack, axis=0) > 0.5).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fused = cv2.morphologyEx(fused, cv2.MORPH_CLOSE, kernel)
        return fused
