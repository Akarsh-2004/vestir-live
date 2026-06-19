"""Headless live scan session — effortless continuous capture."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.live_scan.dedup import SessionDedupIndex
from pipeline_next.live_scan.frame_buffer import BufferedFrame, TrackFrameBuffer
from pipeline_next.live_scan.garment_validator import validate_bbox_fast, validate_bbox_semantic
from pipeline_next.live_scan.guidance import READY_HINT
from pipeline_next.live_scan.motion_estimator import MotionEstimator
from pipeline_next.live_scan.perception import (
    LivePerceptionState,
    create_detector,
    create_tracker,
    update_scene,
)
from pipeline_next.live_scan.quality_gate import evaluate
from pipeline_next.live_scan.scene_filter import filter_garment_candidates
from pipeline_next.live_scan.held_garment import detect_held_garments
from pipeline_next.live_scan.segmentation import segment_garment_mask
from pipeline_next.live_scan.temporal_mask import TemporalMaskBuffer
from pipeline_next.live_scan.temporal_smooth import BboxSmoother
from pipeline_next.live_scan.track_state import TrackLifecycleManager, TrackStatus
from pipeline_next.live_scan.types import Detection, QualityThresholds

logger = logging.getLogger("VestirAI.LiveScanSession")

_sessions: dict[str, "LiveScanSession"] = {}


def get_or_create_session(job_id: str) -> "LiveScanSession":
    if job_id not in _sessions:
        _sessions[job_id] = LiveScanSession(job_id=job_id)
    return _sessions[job_id]


def remove_session(job_id: str) -> None:
    _sessions.pop(job_id, None)


def _downscale_frame(frame: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame, 1.0
    scale = max_width / float(w)
    resized = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def _scale_detection(det: Detection, inv_scale: float) -> Detection:
    if inv_scale == 1.0:
        return det
    return Detection(
        track_id=det.track_id,
        x1=int(det.x1 * inv_scale),
        y1=int(det.y1 * inv_scale),
        x2=int(det.x2 * inv_scale),
        y2=int(det.y2 * inv_scale),
        confidence=det.confidence,
        class_name=det.class_name,
        class_id=det.class_id,
        polygon=[[p[0] * inv_scale, p[1] * inv_scale] for p in det.polygon]
        if det.polygon
        else None,
    )


def _scale_polygon(poly: list, inv_scale: float) -> list:
    if inv_scale == 1.0:
        return poly
    return [[p[0] * inv_scale, p[1] * inv_scale] for p in poly]


def _det_with_box(det: Detection, box: tuple[int, int, int, int]) -> Detection:
    x1, y1, x2, y2 = box
    return Detection(
        track_id=det.track_id,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        confidence=det.confidence,
        class_name=det.class_name,
        class_id=det.class_id,
        polygon=det.polygon,
    )


class LiveScanSession:
    def __init__(
        self,
        job_id: str,
        *,
        detect_every_n_frames: Optional[int] = None,
    ):
        self.job_id = job_id
        self.detect_every_n = detect_every_n_frames or settings.live_scan_detect_interval
        self.frame_max_width = settings.live_scan_frame_max_width
        self.capture_mode = settings.live_scan_capture_mode

        self.detector = create_detector()
        self.tracker = create_tracker()
        self.perception = LivePerceptionState(
            dedup=SessionDedupIndex(settings.live_scan_dedup_threshold),
        )
        self.mask_buffer = TemporalMaskBuffer(settings.live_scan_temporal_mask_frames)
        self.thresholds = QualityThresholds(
            min_quality_for_gemini=settings.live_scan_min_quality_for_gemini,
            ready_to_capture_score=settings.live_scan_ready_score,
            min_track_frames=settings.live_scan_stable_frames,
        )
        self.frame_buffer = TrackFrameBuffer(max_size=settings.live_scan_frame_buffer_size)
        self.lifecycle = TrackLifecycleManager(
            min_stable_frames=settings.live_scan_stable_frames,
            auto_stable_frames=settings.live_scan_auto_stable_frames,
        )
        self.bbox_smoother = BboxSmoother(alpha=settings.live_scan_bbox_smooth_alpha)
        self.motion = MotionEstimator(still_frames_required=settings.live_scan_motion_stop_frames)

        self.frame_idx = 0
        self.current_detections: list[Detection] = []
        self.track_polygons: dict[int, list] = {}
        self.track_prev_boxes: dict[int, tuple[int, int, int, int]] = {}
        self.track_quality: dict[int, Any] = {}
        self.track_garment_conf: dict[int, float] = {}

        self.track_frames: dict[int, np.ndarray] = {}
        self.full_frame: Optional[np.ndarray] = None
        self.people_in_frame = False
        self.scene_mode = "unknown"
        self.tray_items: dict[str, dict[str, Any]] = {}
        self._auto_capture_callback: Optional[Callable[[int, str], None]] = None

    def set_auto_capture_callback(self, cb: Callable[[int, str], None]) -> None:
        self._auto_capture_callback = cb

    def _track_frames_seen(self, track_id: int) -> int:
        if hasattr(self.tracker, "track_frames_seen"):
            return int(self.tracker.track_frames_seen(track_id))
        track = self.tracker.get_track(track_id) if hasattr(self.tracker, "get_track") else None
        return int(track.frames_seen) if track else 0

    def _track_stability(self, track_id: int) -> float:
        if hasattr(self.tracker, "track_stability"):
            return float(self.tracker.track_stability(track_id))
        return 1.0

    def _run_held_garment_fallback(
        self,
        scaled: np.ndarray,
        people_boxes: list[tuple[int, int, int, int]],
        sw: int,
        sh: int,
        face_boxes: list[tuple[int, int, int, int]],
    ) -> list[Detection]:
        try:
            held = detect_held_garments(
                scaled,
                people_boxes,
                allow_without_person=not people_boxes,
            )
            if not held:
                return []
            return filter_garment_candidates(
                held,
                person_boxes=people_boxes,
                face_boxes=face_boxes,
                frame_size=(sw, sh),
            )
        except Exception as exc:
            logger.debug("Held garment fallback failed: %s", exc)
            return []

    def process_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        self.full_frame = frame_bgr
        self.frame_idx += 1

        scaled, scale = _downscale_frame(frame_bgr, self.frame_max_width)
        inv_scale = 1.0 / scale if scale else 1.0
        sh, sw = scaled.shape[:2]

        people_boxes: list[tuple[int, int, int, int]] = []
        face_boxes: list[tuple[int, int, int, int]] = []
        is_detect_frame = self.frame_idx % self.detect_every_n == 0

        if is_detect_frame:
            raw_dets = self.detector.detect(scaled)

            if settings.live_scan_scene_filter_enabled:
                try:
                    people = yolo_detector.detect_people(scaled)
                    people_boxes = [
                        (int(p["box"][0]), int(p["box"][1]), int(p["box"][2]), int(p["box"][3]))
                        for p in people
                    ]
                    self.people_in_frame = bool(people_boxes)
                except Exception as exc:
                    logger.debug("Person detect failed: %s", exc)

                try:
                    from pipeline_next.detectors.face_blur import face_blurrer
                    face_boxes = face_blurrer.detect_face_boxes(scaled)
                except Exception as exc:
                    logger.debug("Face detect failed: %s", exc)

                if not raw_dets:
                    raw_dets = self._run_held_garment_fallback(
                        scaled, people_boxes, sw, sh, face_boxes,
                    )

                raw_dets = filter_garment_candidates(
                    raw_dets,
                    person_boxes=people_boxes,
                    face_boxes=face_boxes,
                    frame_size=(sw, sh),
                )

                if not raw_dets:
                    raw_dets = self._run_held_garment_fallback(
                        scaled, people_boxes, sw, sh, face_boxes,
                    )

            scaled_tracked = self.tracker.update(raw_dets)
            self.current_detections = [_scale_detection(d, inv_scale) for d in scaled_tracked]
            for det in self.current_detections:
                if det.polygon:
                    self.track_polygons[det.track_id] = _scale_polygon(det.polygon, inv_scale)

            scene = update_scene(
                frame_bgr.shape[:2],
                self.current_detections,
                people_boxes=[(
                    int(x1 * inv_scale), int(y1 * inv_scale),
                    int(x2 * inv_scale), int(y2 * inv_scale),
                ) for x1, y1, x2, y2 in people_boxes],
                face_boxes=[(
                    int(x1 * inv_scale), int(y1 * inv_scale),
                    int(x2 * inv_scale), int(y2 * inv_scale),
                ) for x1, y1, x2, y2 in face_boxes],
                state=self.perception,
            )
            self.scene_mode = scene.mode

            if settings.live_scan_heavy_models_on != "tap_only":
                for det in self.current_detections:
                    try:
                        mask = segment_garment_mask(
                            frame_bgr,
                            [float(det.x1), float(det.y1), float(det.x2), float(det.y2)],
                            det.polygon,
                        )
                        self.mask_buffer.push(det.track_id, mask)
                    except Exception:
                        pass
        elif hasattr(self.tracker, "predict"):
            scaled_tracked = self.tracker.predict()
            self.current_detections = [_scale_detection(d, inv_scale) for d in scaled_tracked]

        motion_vel, motion_still = self.motion.update(self.current_detections, sw, sh)

        use_clip_on_frame = settings.live_scan_heavy_models_on != "tap_only"
        validate_bbox = validate_bbox_semantic if use_clip_on_frame else validate_bbox_fast
        show_polygons = settings.live_scan_dev_overlay

        overlay_dets: list[Dict[str, Any]] = []
        for det in self.current_detections:
            sm_box = self.bbox_smoother.smooth(det.track_id, det.box)
            det = _det_with_box(det, sm_box)

            frames_seen = self._track_frames_seen(det.track_id)
            self.lifecycle.update_seen(det.track_id, frames_seen)

            sem = validate_bbox(frame_bgr, det)
            if not sem.valid:
                continue

            prev_box = self.track_prev_boxes.get(det.track_id)
            qr = evaluate(
                frame_bgr,
                det,
                self.current_detections,
                self.thresholds,
                prev_box=prev_box,
                scene_mode=self.scene_mode,
            )

            garment_conf = sem.garment_confidence
            track_stability = self._track_stability(det.track_id)
            combined = round(qr.score * 0.55 + garment_conf * 0.35 + track_stability * 0.10, 3)
            ready = (
                combined >= self.thresholds.ready_to_capture_score
                and not qr.reasons
                and frames_seen >= self.thresholds.min_track_frames
            )

            self.lifecycle.update_ready_streak(det.track_id, ready)

            if not self.lifecycle.visible_to_ui(det.track_id):
                self.track_prev_boxes[det.track_id] = det.box
                continue

            if self.lifecycle.should_auto_capture(
                det.track_id,
                ready=ready,
                motion_still=motion_still,
                capture_mode=self.capture_mode,
            ) and self._auto_capture_callback is not None:
                capture_id = f"cap_{det.track_id}_{self.frame_idx}"
                self.lifecycle.mark_queued(det.track_id, capture_id)
                self.tray_items[capture_id] = {
                    "capture_id": capture_id,
                    "track_id": det.track_id,
                    "status": "processing",
                    "stage": "detected",
                    "label": det.class_name.replace("_", " ").title(),
                    "thumbnail_b64": None,
                    "garment_id": None,
                }
                try:
                    self._auto_capture_callback(det.track_id, capture_id)
                except Exception as exc:
                    logger.warning("Auto-capture enqueue failed: %s", exc)
                    self.lifecycle.mark_rejected(det.track_id, str(exc))

            self.track_prev_boxes[det.track_id] = det.box
            self.track_quality[det.track_id] = qr
            self.track_garment_conf[det.track_id] = garment_conf
            self.track_frames[det.track_id] = frame_bgr

            poly = det.polygon or self.track_polygons.get(det.track_id)
            self.frame_buffer.push(
                det.track_id,
                frame_bgr,
                frame_idx=self.frame_idx,
                quality_score=combined,
                box=[det.x1, det.y1, det.x2, det.y2],
                polygon=poly if show_polygons else None,
            )

            life = self.lifecycle.get(det.track_id)
            hint = qr.guidance_hint if not ready else READY_HINT
            if life.status == TrackStatus.CAPTURE_QUEUED:
                hint = f"{det.class_name.replace('_', ' ').title()} — adding to wardrobe"
            elif ready:
                hint = f"{det.class_name.replace('_', ' ').title()} — hold steady"

            overlay_dets.append({
                "track_id": det.track_id,
                "box": [det.x1, det.y1, det.x2, det.y2],
                "class_name": det.class_name,
                "confidence": round(det.confidence, 3),
                "quality_score": combined,
                "garment_confidence": round(garment_conf, 3),
                "quality_reasons": list(qr.reasons),
                "guidance_hint": hint,
                "ready_to_capture": ready,
                "track_status": life.status.value,
                "polygon": poly if show_polygons else None,
            })

        return {
            "frame_idx": self.frame_idx,
            "detections": overlay_dets,
            "detection_mode": getattr(self.detector, "mode", "yolo"),
            "people_in_frame": self.people_in_frame,
            "scene_mode": self.scene_mode,
            "motion_still": motion_still,
            "capture_mode": self.capture_mode,
        }

    def get_fused_mask(self, track_id: int) -> Optional[np.ndarray]:
        return self.mask_buffer.fused_mask(track_id)

    def get_track_frame(self, track_id: int) -> Optional[np.ndarray]:
        return self.track_frames.get(track_id)

    def get_best_track_frame(self, track_id: int) -> Optional[np.ndarray]:
        best = self.frame_buffer.get_best(track_id)
        return best.frame if best else self.track_frames.get(track_id)

    def get_best_buffered(self, track_id: int) -> Optional[BufferedFrame]:
        return self.frame_buffer.get_best(track_id)

    def get_track_quality(self, track_id: int) -> Optional[Any]:
        return self.track_quality.get(track_id)

    def get_track_polygon(self, track_id: int) -> list | None:
        return self.track_polygons.get(track_id)

    def update_tray_item(self, capture_id: str, **fields: Any) -> None:
        item = dict(self.tray_items.get(capture_id) or {})
        item.update(fields)
        self.tray_items[capture_id] = item

    def get_tray_items(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in self.tray_items.values():
            row = dict(item)
            if row.get("thumbnail_b64") is None:
                row.pop("thumbnail_b64", None)
            out.append(row)
        return out

    def extract_crop(self, box: List[int], pad: int = 4) -> np.ndarray:
        frame = self.full_frame
        if frame is None:
            raise ValueError("No frame available")
        x1, y1, x2, y2 = [int(v) for v in box]
        h, w = frame.shape[:2]
        return frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)].copy()
