"""Quality scoring for live scan detections.

All detections are returned regardless of score — the score drives visual styling,
guidance overlays, and whether Gemini runs on tap.
"""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from pipeline_next.live_scan.guidance import primary_guidance
from pipeline_next.live_scan.types import Detection, QualityResult, QualityThresholds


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


def _lighting_score(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mean_lum = float(gray.mean()) / 255.0
    std_lum = float(gray.std()) / 128.0
    lum_ok = 1.0 - abs(mean_lum - 0.45) * 1.4
    contrast_ok = min(std_lum, 1.0)
    return max(0.0, min(1.0, lum_ok * 0.6 + contrast_ok * 0.4))


def _mask_quality_score(det: Detection, frame_w: int, frame_h: int) -> float:
    if not det.polygon or len(det.polygon) < 3:
        return 0.5
    try:
        mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        pts = np.array(det.polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 255)
        mask_area = float(np.sum(mask > 0))
        box_area = float(max(1, (det.x2 - det.x1) * (det.y2 - det.y1)))
        ratio = mask_area / box_area
        return max(0.0, min(1.0, ratio))
    except Exception:
        return 0.5


def _motion_score(
    det: Detection,
    prev_box: Optional[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> float:
    if prev_box is None:
        return 1.0
    px1, py1, px2, py2 = prev_box
    cx = (det.x1 + det.x2) / 2.0
    cy = (det.y1 + det.y2) / 2.0
    pcx = (px1 + px2) / 2.0
    pcy = (py1 + py2) / 2.0
    diag = (frame_w ** 2 + frame_h ** 2) ** 0.5
    shift = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5 / max(diag, 1.0)
    return max(0.0, min(1.0, 1.0 - shift * 25.0))


def _completeness_ok(det: Detection) -> bool:
    w = max(1, det.x2 - det.x1)
    h = max(1, det.y2 - det.y1)
    aspect = w / h
    return 0.15 <= aspect <= 6.0 and min(w, h) >= 24


def quality_score(
    blur: float,
    confidence: float,
    occlusion: float,
    visibility: float,
    lighting: float,
    motion: float,
    mask_quality: float,
) -> float:
    blur_norm = min(blur / 300.0, 1.0)
    occ_penalty = 1.0 - occlusion
    contrast = min(lighting * 1.2, 1.0)
    return round(
        mask_quality * 0.25
        + visibility * 0.20
        + blur_norm * 0.15
        + contrast * 0.10
        + confidence * 0.10
        + occ_penalty * 0.05
        + motion * 0.05
        + lighting * 0.10,
        3,
    )


def _thresholds_for_scene(scene_mode: str, base: QualityThresholds) -> QualityThresholds:
    mode = (scene_mode or "unknown").lower()
    if mode in ("held_garment", "mirror_selfie"):
        return QualityThresholds(
            min_blur_score=base.min_blur_score * 0.9,
            min_box_area=max(0.025, base.min_box_area * 0.75),
            max_occlusion_iou=min(0.5, base.max_occlusion_iou + 0.15),
            min_detection_confidence=base.min_detection_confidence,
            edge_margin_fraction=base.edge_margin_fraction,
            min_track_frames=base.min_track_frames,
            min_quality_for_gemini=base.min_quality_for_gemini,
            ready_to_capture_score=base.ready_to_capture_score,
        )
    if mode == "hanging_rack":
        return QualityThresholds(
            min_blur_score=base.min_blur_score,
            min_box_area=base.min_box_area,
            max_occlusion_iou=max(0.2, base.max_occlusion_iou - 0.05),
            min_detection_confidence=base.min_detection_confidence,
            edge_margin_fraction=base.edge_margin_fraction,
            min_track_frames=base.min_track_frames,
            min_quality_for_gemini=base.min_quality_for_gemini,
            ready_to_capture_score=base.ready_to_capture_score,
        )
    return base


def evaluate(
    frame: np.ndarray,
    det: Detection,
    all_dets: Sequence[Detection],
    thresholds: QualityThresholds | None = None,
    *,
    prev_box: Optional[tuple[int, int, int, int]] = None,
    scene_mode: str = "unknown",
) -> QualityResult:
    """Score a detection 0–1. All detections are returned regardless of score."""
    base = thresholds or QualityThresholds()
    th = _thresholds_for_scene(scene_mode, base)
    h, w = frame.shape[:2]
    reasons: list[str] = []

    if det.confidence < th.min_detection_confidence:
        reasons.append("low_confidence")

    area_frac = det.area_fraction(w, h)
    visibility = min(area_frac / max(th.min_box_area, 0.01), 1.0)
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

    lighting = _lighting_score(crop)
    if lighting < 0.35:
        reasons.append("low_lighting")

    motion = _motion_score(det, prev_box, w, h)
    if motion < 0.55:
        reasons.append("motion_blur")

    mask_q = _mask_quality_score(det, w, h)
    if mask_q < 0.25:
        reasons.append("low_mask_quality")

    if not _completeness_ok(det):
        reasons.append("incomplete")

    if len(all_dets) > 6 and occ > 0.15:
        reasons.append("cluttered_background")

    score = quality_score(blur, det.confidence, occ, visibility, lighting, motion, mask_q)
    ready = score >= th.ready_to_capture_score and len(reasons) == 0
    hint = primary_guidance(reasons, ready=ready)

    return QualityResult(
        score=score,
        blur_score=blur,
        occlusion=occ,
        visibility=round(visibility, 3),
        lighting=round(lighting, 3),
        motion=round(motion, 3),
        mask_quality=round(mask_q, 3),
        reasons=reasons,
        guidance_hint=hint,
        ready_to_capture=ready,
    )
