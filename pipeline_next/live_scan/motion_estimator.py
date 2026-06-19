"""Camera motion estimation for document-scanner-style capture timing."""

from __future__ import annotations

from pipeline_next.live_scan.types import Detection


class MotionEstimator:
    """Estimate global camera motion from detection centroid shifts."""

    def __init__(self, still_threshold: float = 0.012, still_frames_required: int = 6):
        self.still_threshold = still_threshold
        self.still_frames_required = max(1, still_frames_required)
        self._prev_centroid: tuple[float, float] | None = None
        self._velocity: float = 1.0
        self._still_streak: int = 0

    @property
    def velocity(self) -> float:
        return self._velocity

    @property
    def is_still(self) -> bool:
        return self._still_streak >= self.still_frames_required

    def update(
        self,
        detections: list[Detection],
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, bool]:
        if not detections or frame_w <= 0 or frame_h <= 0:
            self._still_streak = max(0, self._still_streak - 1)
            return self._velocity, self.is_still

        cx = sum((d.x1 + d.x2) / 2.0 for d in detections) / len(detections)
        cy = sum((d.y1 + d.y2) / 2.0 for d in detections) / len(detections)
        diag = (frame_w ** 2 + frame_h ** 2) ** 0.5

        if self._prev_centroid is not None:
            px, py = self._prev_centroid
            shift = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 / max(diag, 1.0)
            self._velocity = shift
            if shift <= self.still_threshold:
                self._still_streak += 1
            else:
                self._still_streak = 0
        else:
            self._velocity = 0.0
            self._still_streak = 1

        self._prev_centroid = (cx, cy)
        return self._velocity, self.is_still

    def reset(self) -> None:
        self._prev_centroid = None
        self._velocity = 1.0
        self._still_streak = 0
