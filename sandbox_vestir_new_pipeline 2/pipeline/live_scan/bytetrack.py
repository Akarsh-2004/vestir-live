"""ByteTrack-inspired tracker with detection confidence weighting."""

from __future__ import annotations

from dataclasses import dataclass, field

from pipeline.live_scan.tracker import IoUTracker
from pipeline.live_scan.types import Detection


@dataclass
class ByteTrack:
    track_id: int
    last_box: tuple[int, int, int, int]
    score: float = 0.0
    frames_seen: int = 1
    frames_since_seen: int = 0
    class_name: str = "garment"
    class_id: int = 0
    polygon: list | None = None


class ByteTrackTracker:
    """Lightweight ByteTrack-style tracker (high-conf first matching)."""

    def __init__(self, iou_threshold: float = 0.35, max_lost_frames: int = 20):
        self._iou_threshold = iou_threshold
        self._max_lost = max_lost_frames
        self._tracks: dict[int, ByteTrack] = {}
        self._next_id = 1
        self._fallback = IoUTracker(iou_threshold, max_lost_frames)

    @staticmethod
    def _iou(a, b) -> float:
        return IoUTracker._iou(a, b)

    def update(self, detections: list[Detection]) -> list[Detection]:
        if not detections:
            for t in self._tracks.values():
                t.frames_since_seen += 1
            self._prune()
            return []

        dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
        for t in self._tracks.values():
            t.frames_since_seen += 1

        matched: set[int] = set()
        updated: list[Detection] = []

        for det in dets:
            best_id, best_iou = None, 0.0
            for tid, track in self._tracks.items():
                if tid in matched:
                    continue
                iou = self._iou(det.box, track.last_box)
                if iou > best_iou:
                    best_iou, best_id = iou, tid

            if best_id is not None and best_iou >= self._iou_threshold:
                tr = self._tracks[best_id]
                tr.last_box = det.box
                tr.score = max(tr.score * 0.7, det.confidence)
                tr.frames_seen += 1
                tr.frames_since_seen = 0
                tr.class_name = det.class_name
                tr.class_id = det.class_id
                tr.polygon = det.polygon
                matched.add(best_id)
                updated.append(self._with_id(det, best_id))
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = ByteTrack(
                    track_id=tid,
                    last_box=det.box,
                    score=det.confidence,
                    class_name=det.class_name,
                    class_id=det.class_id,
                    polygon=det.polygon,
                )
                matched.add(tid)
                updated.append(self._with_id(det, tid))

        self._prune()
        return updated

    def predict(self) -> list[Detection]:
        """Re-emit active tracks on frames without fresh detections."""
        out: list[Detection] = []
        for tid, tr in self._tracks.items():
            if tr.frames_since_seen > self._max_lost:
                continue
            x1, y1, x2, y2 = tr.last_box
            out.append(
                Detection(
                    track_id=tid,
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                    confidence=float(tr.score),
                    class_name=tr.class_name,
                    class_id=int(tr.class_id),
                    polygon=tr.polygon,
                )
            )
        return out

    def track_frames_seen(self, track_id: int) -> int:
        tr = self._tracks.get(track_id)
        return int(tr.frames_seen) if tr else 0

    def track_stability(self, track_id: int) -> float:
        tr = self._tracks.get(track_id)
        if tr is None:
            return 0.0
        age = max(1, tr.frames_seen)
        return max(0.0, min(1.0, 1.0 - (tr.frames_since_seen / max(age, 1))))

    def get_track(self, track_id: int) -> ByteTrack | None:
        return self._tracks.get(track_id)

    def _prune(self) -> None:
        stale = [tid for tid, t in self._tracks.items() if t.frames_since_seen > self._max_lost]
        for tid in stale:
            del self._tracks[tid]

    @staticmethod
    def _with_id(det: Detection, track_id: int) -> Detection:
        return Detection(
            track_id=track_id,
            x1=det.x1,
            y1=det.y1,
            x2=det.x2,
            y2=det.y2,
            confidence=det.confidence,
            class_name=det.class_name,
            class_id=det.class_id,
            polygon=det.polygon,
        )
