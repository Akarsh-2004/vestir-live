"""Live camera session with hover detection and auto-capture."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from detector import GarmentDetector
from processor import AsyncProcessor
from quality_gate import QualityThresholds, evaluate, quality_score
from review import run_review
from tracker import IoUTracker

CAPTURES_DIR = Path(__file__).parent / "captures"


class LiveCaptureSession:
    """
    V2 Rail Scan desktop prototype:
    - Live camera feed with bounding boxes
    - Hover over items (mouse) to highlight
    - Auto-capture when item is clearly visible
    - Background async processing of all snapshots
    - Review screen after exiting live mode
    """

    def __init__(
        self,
        camera_index: int = 0,
        detect_every_n_frames: int = 3,
        dwell_frames: int = 8,
        auto_capture_without_hover: bool = True,
    ):
        self.camera_index = camera_index
        self.detect_every_n = detect_every_n_frames
        self.dwell_frames = dwell_frames
        self.auto_capture_without_hover = auto_capture_without_hover

        self.detector = GarmentDetector()
        self.tracker = IoUTracker()
        self.processor = AsyncProcessor(max_workers=4)
        self.thresholds = QualityThresholds()

        self.mouse_pos: tuple[int, int] = (0, 0)
        self.hovered_track_id: int | None = None
        self.frame_idx = 0
        self.captured_tracks: set[int] = set()
        self.current_detections: list = []
        self.session_start = 0.0

    def _mouse_callback(self, event, x, y, _flags, _param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.mouse_pos = (x, y)

    @staticmethod
    def _point_in_box(px: int, py: int, det) -> bool:
        return det.x1 <= px <= det.x2 and det.y1 <= py <= det.y2

    def _find_hovered(self) -> int | None:
        for det in reversed(self.current_detections):
            if self._point_in_box(*self.mouse_pos, det):
                return det.track_id
        return None

    def _extract_crop(self, frame: np.ndarray, det) -> np.ndarray:
        pad = 4
        h, w = frame.shape[:2]
        y1 = max(0, det.y1 - pad)
        y2 = min(h, det.y2 + pad)
        x1 = max(0, det.x1 - pad)
        x2 = min(w, det.x2 + pad)
        return frame[y1:y2, x1:x2].copy()

    def _try_capture(self, frame: np.ndarray, det, quality_result):
        if det.track_id in self.captured_tracks:
            return
        track = self.tracker.get_track(det.track_id)
        if not track or track.quality_frames < self.thresholds.min_track_frames:
            return

        score = quality_score(quality_result, det.confidence)
        crop = self._extract_crop(frame, det)
        self.processor.submit(
            crop=crop,
            track_id=det.track_id,
            class_name=det.class_name,
            confidence=det.confidence,
            blur_score=quality_result.blur_score,
            quality_score=score,
        )
        self.captured_tracks.add(det.track_id)
        self.tracker.mark_captured(det.track_id)
        CAPTURES_DIR.mkdir(exist_ok=True)
        cv2.imwrite(str(CAPTURES_DIR / f"track_{det.track_id}.jpg"), crop)

    def _draw_ui(self, frame: np.ndarray) -> np.ndarray:
        display = frame.copy()
        h, w = display.shape[:2]

        for det in self.current_detections:
            is_hovered = det.track_id == self.hovered_track_id
            is_captured = det.track_id in self.captured_tracks
            qr = evaluate(frame, det, self.current_detections, self.thresholds)

            if is_captured:
                color = (100, 100, 255)
            elif is_hovered:
                color = (0, 255, 255)
            elif qr.passed:
                color = (0, 220, 100)
            else:
                color = (0, 165, 255)

            thickness = 3 if is_hovered else 2
            cv2.rectangle(display, (det.x1, det.y1), (det.x2, det.y2), color, thickness)

            label = f"#{det.track_id} {det.class_name} {det.confidence:.0%}"
            if is_captured:
                label += " [captured]"
            elif is_hovered and qr.passed:
                track = self.tracker.get_track(det.track_id)
                prog = track.quality_frames if track else 0
                label += f" hover {prog}/{self.dwell_frames}"
            elif not qr.passed:
                label += f" ({qr.reasons[0]})"

            cv2.putText(display, label, (det.x1, max(det.y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        elapsed = time.time() - self.session_start
        cv2.putText(display, "LIVE CAPTURE", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(display, f"Items: {len(self.captured_tracks)} | Processing: {self.processor.pending_count}",
                    (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(display, f"Time: {elapsed:.0f}s | Hover item to capture | D=Done  Q=Quit",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

        # Quality bar (green/amber/red)
        motion_quality = "good"
        bar_color = (0, 200, 100)
        if self.hovered_track_id:
            hovered = next((d for d in self.current_detections if d.track_id == self.hovered_track_id), None)
            if hovered:
                qr = evaluate(frame, hovered, self.current_detections, self.thresholds)
                if not qr.passed:
                    motion_quality = "adjust"
                    bar_color = (0, 165, 255)
        cv2.rectangle(display, (w // 2 - 80, h - 40), (w // 2 + 80, h - 28), (50, 50, 50), -1)
        cv2.rectangle(display, (w // 2 - 78, h - 38), (w // 2 - 78 + int(156 * (1 if motion_quality == "good" else 0.5)), h - 30), bar_color, -1)

        return display

    def run(self):
        camera = cv2.VideoCapture(self.camera_index)
        if not camera.isOpened():
            raise RuntimeError("Unable to access webcam.")

        window = "Vestir Live Capture"
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, self._mouse_callback)

        self.session_start = time.time()
        done = False

        mode_shown = False

        while not done:
            success, frame = camera.read()
            if not success:
                break

            self.frame_idx += 1
            self.hovered_track_id = self._find_hovered()

            if self.frame_idx % self.detect_every_n == 0:
                raw_dets = self.detector.detect(frame, self.frame_idx)
                self.current_detections = self.tracker.update(raw_dets)

            for det in self.current_detections:
                qr = evaluate(frame, det, self.current_detections, self.thresholds)
                if qr.passed:
                    self.tracker.increment_quality_frame(det.track_id)
                else:
                    self.tracker.reset_quality_frames(det.track_id)

                should_capture = False
                if det.track_id == self.hovered_track_id and qr.passed:
                    track = self.tracker.get_track(det.track_id)
                    if track and track.quality_frames >= self.dwell_frames:
                        should_capture = True
                elif self.auto_capture_without_hover and qr.passed:
                    track = self.tracker.get_track(det.track_id)
                    if track and track.quality_frames >= self.dwell_frames * 2:
                        should_capture = True

                if should_capture:
                    self._try_capture(frame, det, qr)

            if not mode_shown and self.frame_idx > 3:
                print(f"Detection mode: {self.detector.mode}")
                mode_shown = True

            display = self._draw_ui(frame)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("d")):
                done = True

            if time.time() - self.session_start > 90:
                done = True

        camera.release()
        cv2.destroyWindow(window)

        print(f"\nSession ended. {len(self.captured_tracks)} items captured, processing in background...")
        return run_review(self.processor)
