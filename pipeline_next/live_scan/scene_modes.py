"""Live-scan scene classification — hanging vs worn vs mirror."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from pipeline_next.live_scan.types import Detection


@dataclass(frozen=True)
class LiveSceneContext:
    mode: str  # hanging_rack | held_garment | worn_person | mirror_selfie | flat_lay | unknown
    people_count: int
    confidence: float


def classify_live_scene(
    frame_shape: tuple[int, int],
    detections: Sequence[Detection],
    *,
    people_boxes: Sequence[tuple[int, int, int, int]],
    face_boxes: Sequence[tuple[int, int, int, int]],
) -> LiveSceneContext:
    h, w = frame_shape
    people_count = len(people_boxes)

    if people_count == 0:
        if len(detections) >= 2:
            return LiveSceneContext("hanging_rack", 0, 0.75)
        if len(detections) == 1:
            return LiveSceneContext("hanging_rack", 0, 0.6)
        return LiveSceneContext("unknown", 0, 0.4)

    if face_boxes:
        for fx1, fy1, fx2, fy2 in face_boxes:
            face_area = max(1, (fx2 - fx1) * (fy2 - fy1))
            frame_area = max(1, h * w)
            if face_area / frame_area > 0.04:
                return LiveSceneContext("mirror_selfie", people_count, 0.8)

    if people_count >= 1 and len(detections) >= 1:
        large = [d for d in detections if d.area_fraction(w, h) > 0.06]
        if large:
            return LiveSceneContext("held_garment", people_count, 0.75)

    if people_count >= 1 and len(detections) == 0:
        return LiveSceneContext("worn_person", people_count, 0.85)

    return LiveSceneContext("worn_person", people_count, 0.7)
