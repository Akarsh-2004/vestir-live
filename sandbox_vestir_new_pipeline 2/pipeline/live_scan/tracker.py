"""IoU tracker for stable garment track IDs across frames."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.live_scan.types import Detection


@dataclass
class Track:
    track_id: int
    last_box: tuple[int, int, int, int]
    frames_seen: int = 1
    frames_since_seen: int = 0
    captured: bool = False
    quality_frames: int = 0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_lost_frames: int = 15):
        self._iou_threshold = iou_threshold
        self._max_lost_frames = max_lost_frames
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)

    def update(self, detections: list[Detection]) -> list[Detection]:
        for t in self._tracks.values():
            t.frames_since_seen += 1

        matched_track_ids: set[int] = set()
        updated: list[Detection] = []

        for det in detections:
            best_id, best_iou = None, 0.0
            for tid, track in self._tracks.items():
                if tid in matched_track_ids:
                    continue
                iou = self._iou(det.box, track.last_box)
                if iou > best_iou:
                    best_iou, best_id = iou, tid

            if best_id is not None and best_iou >= self._iou_threshold:
                track = self._tracks[best_id]
                track.last_box = det.box
                track.frames_seen += 1
                track.frames_since_seen = 0
                matched_track_ids.add(best_id)
                updated.append(
                    Detection(
                        track_id=best_id,
                        x1=det.x1,
                        y1=det.y1,
                        x2=det.x2,
                        y2=det.y2,
                        confidence=det.confidence,
                        class_name=det.class_name,
                        class_id=det.class_id,
                        polygon=det.polygon,
                    )
                )
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = Track(track_id=tid, last_box=det.box)
                matched_track_ids.add(tid)
                updated.append(
                    Detection(
                        track_id=tid,
                        x1=det.x1,
                        y1=det.y1,
                        x2=det.x2,
                        y2=det.y2,
                        confidence=det.confidence,
                        class_name=det.class_name,
                        class_id=det.class_id,
                        polygon=det.polygon,
                    )
                )

        stale = [tid for tid, t in self._tracks.items() if t.frames_since_seen > self._max_lost_frames]
        for tid in stale:
            del self._tracks[tid]

        return updated

    def get_track(self, track_id: int) -> Track | None:
        return self._tracks.get(track_id)

    def mark_captured(self, track_id: int) -> None:
        if track_id in self._tracks:
            self._tracks[track_id].captured = True

    def increment_quality_frame(self, track_id: int) -> None:
        if track_id in self._tracks:
            self._tracks[track_id].quality_frames += 1

    def reset_quality_frames(self, track_id: int) -> None:
        if track_id in self._tracks:
            self._tracks[track_id].quality_frames = 0

    def predict(self) -> list[Detection]:
        out: list[Detection] = []
        for tid, track in self._tracks.items():
            if track.frames_since_seen > self._max_lost_frames:
                continue
            x1, y1, x2, y2 = track.last_box
            out.append(
                Detection(
                    track_id=tid,
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                    confidence=0.5,
                    class_name="garment",
                    class_id=0,
                    polygon=None,
                )
            )
        return out

    def track_frames_seen(self, track_id: int) -> int:
        track = self._tracks.get(track_id)
        return int(track.frames_seen) if track else 0

    def track_stability(self, track_id: int) -> float:
        track = self._tracks.get(track_id)
        if track is None:
            return 0.0
        age = max(1, track.frames_seen)
        return max(0.0, min(1.0, 1.0 - (track.frames_since_seen / max(age, 1))))
