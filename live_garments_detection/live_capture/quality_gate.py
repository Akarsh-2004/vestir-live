"""Quality gating per ML Spec §5 / TAD Stage 3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityThresholds:
    min_blur_score: float = 80.0
    min_box_area: float = 0.04
    max_occlusion_iou: float = 0.30
    min_detection_confidence: float = 0.45
    edge_margin_fraction: float = 0.04
    min_track_frames: int = 3


@dataclass
class Detection:
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_name: str
    class_id: int = 0

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    def area_fraction(self, frame_w: int, frame_h: int) -> float:
        return ((self.x2 - self.x1) * (self.y2 - self.y1)) / (frame_w * frame_h)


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


def laplacian_variance(crop: np.ndarray) -> float:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def max_occlusion(det: Detection, others: Sequence[Detection]) -> float:
    return max(
        (_iou(det.box, o.box) for o in others if o.track_id != det.track_id),
        default=0.0,
    )


def touches_edge(
    det: Detection, frame_w: int, frame_h: int, margin_fraction: float
) -> bool:
    mx = int(frame_w * margin_fraction)
    my = int(frame_h * margin_fraction)
    return (
        det.x1 <= mx
        or det.y1 <= my
        or det.x2 >= frame_w - mx
        or det.y2 >= frame_h - my
    )


@dataclass
class QualityResult:
    passed: bool
    blur_score: float
    occlusion: float
    reasons: list[str]


def evaluate(
    frame: np.ndarray,
    det: Detection,
    all_dets: Sequence[Detection],
    thresholds: QualityThresholds | None = None,
) -> QualityResult:
    th = thresholds or QualityThresholds()
    h, w = frame.shape[:2]
    reasons: list[str] = []

    if det.confidence < th.min_detection_confidence:
        reasons.append("low_confidence")

    area_frac = det.area_fraction(w, h)
    if area_frac < th.min_box_area:
        reasons.append("too_small")

    crop = frame[max(0, det.y1) : det.y2, max(0, det.x1) : det.x2]
    blur = laplacian_variance(crop) if crop.size else 0.0
    if blur < th.min_blur_score:
        reasons.append("blurry")

    occ = max_occlusion(det, all_dets)
    if occ > th.max_occlusion_iou:
        reasons.append("occluded")

    if touches_edge(det, w, h, th.edge_margin_fraction):
        reasons.append("edge_cutoff")

    return QualityResult(passed=len(reasons) == 0, blur_score=blur, occlusion=occ, reasons=reasons)


def quality_score(result: QualityResult, confidence: float) -> float:
    """Keyframe scoring: blur * 0.4 + confidence * 0.4 + (1 - occlusion) * 0.2"""
    blur_norm = min(result.blur_score / 300.0, 1.0)
    occ_penalty = 1.0 - result.occlusion
    return blur_norm * 0.4 + confidence * 0.4 + occ_penalty * 0.2
