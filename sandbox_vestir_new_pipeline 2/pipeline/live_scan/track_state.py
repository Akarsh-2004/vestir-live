"""Per-track lifecycle for effortless live scan capture."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TrackStatus(str, Enum):
    DETECTED = "detected"
    TRACKING = "tracking"
    STABLE = "stable"
    CAPTURE_QUEUED = "capture_queued"
    PROCESSING = "processing"
    READY = "ready"
    SAVED = "saved"
    REJECTED = "rejected"


@dataclass
class TrackLifecycle:
    status: TrackStatus = TrackStatus.DETECTED
    consecutive_seen: int = 0
    ready_streak: int = 0
    capture_id: str | None = None
    garment_id: str | None = None
    reject_reason: str | None = None


class TrackLifecycleManager:
    """Manage garment track states across the live session."""

    def __init__(
        self,
        *,
        min_stable_frames: int = 3,
        auto_stable_frames: int = 8,
    ):
        self.min_stable_frames = max(1, min_stable_frames)
        self.auto_stable_frames = max(1, auto_stable_frames)
        self._tracks: dict[int, TrackLifecycle] = {}

    def get(self, track_id: int) -> TrackLifecycle:
        if track_id not in self._tracks:
            self._tracks[track_id] = TrackLifecycle()
        return self._tracks[track_id]

    def update_seen(self, track_id: int, frames_seen: int) -> TrackStatus:
        life = self.get(track_id)
        if life.status in (
            TrackStatus.CAPTURE_QUEUED,
            TrackStatus.PROCESSING,
            TrackStatus.SAVED,
            TrackStatus.REJECTED,
        ):
            return life.status

        life.consecutive_seen = frames_seen
        if frames_seen < self.min_stable_frames:
            life.status = TrackStatus.TRACKING
        elif life.status in (TrackStatus.DETECTED, TrackStatus.TRACKING):
            life.status = TrackStatus.STABLE
        return life.status

    def update_ready_streak(self, track_id: int, ready: bool) -> int:
        life = self.get(track_id)
        if life.status in (
            TrackStatus.CAPTURE_QUEUED,
            TrackStatus.PROCESSING,
            TrackStatus.SAVED,
            TrackStatus.REJECTED,
        ):
            return life.ready_streak
        if ready and life.status == TrackStatus.STABLE:
            life.ready_streak += 1
        else:
            life.ready_streak = 0
        return life.ready_streak

    def visible_to_ui(self, track_id: int) -> bool:
        life = self.get(track_id)
        return life.status in (
            TrackStatus.STABLE,
            TrackStatus.CAPTURE_QUEUED,
            TrackStatus.PROCESSING,
            TrackStatus.READY,
            TrackStatus.SAVED,
        ) and life.consecutive_seen >= self.min_stable_frames

    def should_auto_capture(
        self,
        track_id: int,
        *,
        ready: bool,
        motion_still: bool,
        capture_mode: str,
    ) -> bool:
        if capture_mode not in ("auto", "hybrid"):
            return False
        life = self.get(track_id)
        if life.status != TrackStatus.STABLE:
            return False
        if not ready or not motion_still:
            return False
        return life.ready_streak >= self.auto_stable_frames

    def mark_queued(self, track_id: int, capture_id: str) -> None:
        life = self.get(track_id)
        life.status = TrackStatus.CAPTURE_QUEUED
        life.capture_id = capture_id

    def mark_processing(self, track_id: int) -> None:
        self.get(track_id).status = TrackStatus.PROCESSING

    def mark_saved(self, track_id: int, garment_id: str) -> None:
        life = self.get(track_id)
        life.status = TrackStatus.SAVED
        life.garment_id = garment_id

    def mark_rejected(self, track_id: int, reason: str) -> None:
        life = self.get(track_id)
        life.status = TrackStatus.REJECTED
        life.reject_reason = reason

    def mark_ready(self, track_id: int) -> None:
        life = self.get(track_id)
        if life.status == TrackStatus.PROCESSING:
            life.status = TrackStatus.READY

    def is_terminal(self, track_id: int) -> bool:
        return self.get(track_id).status in (
            TrackStatus.SAVED,
            TrackStatus.REJECTED,
            TrackStatus.CAPTURE_QUEUED,
            TrackStatus.PROCESSING,
        )
