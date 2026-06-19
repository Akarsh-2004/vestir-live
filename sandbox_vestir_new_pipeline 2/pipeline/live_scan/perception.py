"""Full live-scan perception orchestrator (Phases A–F)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline.config import settings
from pipeline.live_scan.completeness import evaluate_completeness
from pipeline.live_scan.confidence_cascade import CascadeResult, fuse_confidence
from pipeline.live_scan.dedup import SessionDedupIndex
from pipeline.live_scan.garment_classifier import classify_garment_category
from pipeline.live_scan.garment_validator import SemanticValidation, validate_crop_semantic
from pipeline.live_scan.matting import extract_garment_rgba
from pipeline.live_scan.scene_modes import LiveSceneContext, classify_live_scene
from pipeline.live_scan.segmentation import segment_garment_mask
from pipeline.live_scan.types import Detection

logger = logging.getLogger("VestirAI.LiveScanPerception")


@dataclass
class SelectPerceptionResult:
    rgba: np.ndarray
    mask: np.ndarray
    category: str
    category_confidence: float
    garment_validation: SemanticValidation
    completeness: Any
    cascade: CascadeResult
    duplicate: bool
    duplicate_similarity: float
    scene_mode: str
    class_name: str


@dataclass
class LivePerceptionState:
    scene: LiveSceneContext = field(
        default_factory=lambda: LiveSceneContext("unknown", 0, 0.0)
    )
    dedup: SessionDedupIndex = field(default_factory=SessionDedupIndex)
    saved_embeddings: int = 0


def create_tracker():
    backend = (settings.live_scan_tracker_backend or "bytetrack").lower()
    if backend == "bytetrack":
        from pipeline.live_scan.bytetrack import ByteTrackTracker
        return ByteTrackTracker()
    from pipeline.live_scan.tracker import IoUTracker
    return IoUTracker()


def create_detector():
    backend = (settings.live_scan_detector_backend or "fashion").lower()
    if backend == "fashion":
        from pipeline.live_scan.fashion_detector import FashionDetector
        return FashionDetector()
    from pipeline.live_scan.detector import LiveScanDetector
    return LiveScanDetector()


def update_scene(
    frame_shape: tuple[int, int],
    detections: List[Detection],
    people_boxes: list,
    face_boxes: list,
    state: LivePerceptionState,
) -> LiveSceneContext:
    state.scene = classify_live_scene(
        frame_shape, detections,
        people_boxes=people_boxes,
        face_boxes=face_boxes,
    )
    return state.scene


def process_select(
    frame_bgr: np.ndarray,
    box: List[int],
    polygon: Optional[list],
    *,
    class_name: str,
    detector_conf: float,
    quality_score: float,
    state: LivePerceptionState,
    fused_mask: Optional[np.ndarray] = None,
    track_stability: float = 1.0,
) -> SelectPerceptionResult:
    mask = fused_mask
    if mask is None:
        mask = segment_garment_mask(frame_bgr, [float(v) for v in box], polygon)

    rgba = extract_garment_rgba(frame_bgr, [float(v) for v in box], mask)
    if rgba is None:
        crop = frame_bgr[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
        rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2RGBA)
        rgba[:, :, 3] = 255

    validation = validate_crop_semantic(rgba)
    if not validation.valid:
        raise ValueError(
            f"Not a garment ({validation.reason}). Point at hanging clothes on a rack."
        )

    dup, dup_sim = state.dedup.is_duplicate(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
    if dup:
        raise ValueError(f"Already scanned this garment ({dup_sim:.0%} similar)")

    completeness = evaluate_completeness(rgba)
    if completeness.score < settings.live_scan_min_completeness:
        raise ValueError(
            "Garment not fully visible — step back or center the full item"
        )

    category, _raw, cat_conf = classify_garment_category(
        cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR),
        detector_class_name=class_name,
    )
    if category == "unknown":
        category = class_name if class_name != "garment" else "top"

    mask_quality = float(np.sum(mask > 40)) / max(1, mask.size)
    cascade = fuse_confidence(
        detector_conf=detector_conf,
        garment_conf=validation.garment_confidence,
        mask_quality=min(1.0, mask_quality * 4),
        completeness=completeness.score,
        quality_score=quality_score,
        track_stability=track_stability,
    )

    if cascade.final_confidence < settings.live_scan_min_garment_confidence:
        raise ValueError(
            f"Low confidence ({cascade.final_confidence:.0%}) — adjust camera and try again"
        )

    return SelectPerceptionResult(
        rgba=rgba,
        mask=mask,
        category=category,
        category_confidence=cat_conf,
        garment_validation=validation,
        completeness=completeness,
        cascade=cascade,
        duplicate=False,
        duplicate_similarity=dup_sim,
        scene_mode=state.scene.mode,
        class_name=class_name,
    )


def register_saved_embedding(frame_bgr_or_rgba: np.ndarray, state: LivePerceptionState) -> None:
    if frame_bgr_or_rgba.shape[2] == 4:
        bgr = cv2.cvtColor(frame_bgr_or_rgba, cv2.COLOR_RGBA2BGR)
    else:
        bgr = frame_bgr_or_rgba
    state.dedup.add(bgr)
    state.saved_embeddings += 1
