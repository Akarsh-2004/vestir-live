"""Exponential moving average smoothing for live-scan bounding boxes."""

from __future__ import annotations


class BboxSmoother:
    def __init__(self, alpha: float = 0.4):
        self.alpha = max(0.05, min(1.0, alpha))
        self._boxes: dict[int, tuple[float, float, float, float]] = {}

    def smooth(self, track_id: int, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = (float(v) for v in box)
        prev = self._boxes.get(track_id)
        if prev is None:
            self._boxes[track_id] = (x1, y1, x2, y2)
        else:
            a = self.alpha
            px1, py1, px2, py2 = prev
            x1 = a * x1 + (1 - a) * px1
            y1 = a * y1 + (1 - a) * py1
            x2 = a * x2 + (1 - a) * px2
            y2 = a * y2 + (1 - a) * py2
            self._boxes[track_id] = (x1, y1, x2, y2)

        sx1, sy1, sx2, sy2 = self._boxes[track_id]
        return int(sx1), int(sy1), int(sx2), int(sy2)

    def drop(self, track_id: int) -> None:
        self._boxes.pop(track_id, None)
