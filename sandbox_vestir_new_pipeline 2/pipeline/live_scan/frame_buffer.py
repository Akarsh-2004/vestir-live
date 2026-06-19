"""Rolling per-track frame buffer — pick best quality frame for Gemini."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np


@dataclass
class BufferedFrame:
    frame_idx: int
    frame: np.ndarray
    quality_score: float
    box: list[int]
    polygon: list | None


class TrackFrameBuffer:
    """Keep the last N frames per track_id; select highest quality on tap."""

    def __init__(self, max_size: int = 30):
        self.max_size = max(1, max_size)
        self._buffers: dict[int, Deque[BufferedFrame]] = {}

    def push(
        self,
        track_id: int,
        frame: np.ndarray,
        *,
        frame_idx: int,
        quality_score: float,
        box: list[int],
        polygon: list | None = None,
    ) -> None:
        buf = self._buffers.setdefault(track_id, deque(maxlen=self.max_size))
        buf.append(
            BufferedFrame(
                frame_idx=frame_idx,
                frame=frame.copy(),
                quality_score=quality_score,
                box=list(box),
                polygon=polygon,
            )
        )

    def get_best(self, track_id: int) -> Optional[BufferedFrame]:
        buf = self._buffers.get(track_id)
        if not buf:
            return None
        return max(buf, key=lambda f: self._rank_score(f))

    @staticmethod
    def _rank_score(frame: BufferedFrame) -> float:
        """Weighted score for flat-photo frame selection."""
        return float(frame.quality_score)

    def get_best_ranked(self, track_id: int) -> Optional[BufferedFrame]:
        return self.get_best(track_id)

    def get_latest(self, track_id: int) -> Optional[BufferedFrame]:
        buf = self._buffers.get(track_id)
        if not buf:
            return None
        return buf[-1]

    def clear_track(self, track_id: int) -> None:
        self._buffers.pop(track_id, None)
