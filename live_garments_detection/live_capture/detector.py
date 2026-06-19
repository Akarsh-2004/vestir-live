"""Garment detection — YOLO primary, OpenCV fallback."""

from __future__ import annotations

import cv2
import numpy as np

from quality_gate import Detection


class GarmentDetector:
    """Wraps Ultralytics YOLO when available; falls back to contour detection."""

    COCO_CLOTHING = {0, 24, 26, 27, 28, 31, 32, 33}  # person + clothing-ish classes

    def __init__(self, model_name: str = "yolo11n.pt", confidence: float = 0.35):
        self._confidence = confidence
        self._model = None
        self._model_name = model_name
        self._use_yolo = True
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=40)
        self._frame_count = 0

    def _try_load_yolo(self) -> bool:
        if self._model is not None:
            return True
        try:
            from ultralytics import YOLO

            self._model = YOLO(self._model_name)
            return True
        except Exception:
            self._use_yolo = False
            return False

    def detect(self, frame, frame_idx: int = 0) -> list[Detection]:
        self._frame_count += 1
        if self._try_load_yolo():
            return self._detect_yolo(frame)
        return self._detect_fallback(frame)

    def _detect_yolo(self, frame) -> list[Detection]:
        results = self._model(frame, conf=self._confidence, verbose=False)[0]
        detections: list[Detection] = []
        if results.boxes is None:
            return detections

        names = results.names or {}
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            class_name = names.get(cls_id, str(cls_id))

            # Prefer clothing-related COCO classes; keep others at lower priority
            if cls_id not in self.COCO_CLOTHING and cls_id not in range(0, 80):
                continue

            detections.append(
                Detection(
                    track_id=-1,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=conf,
                    class_name=class_name,
                    class_id=cls_id,
                )
            )

        return detections

    def _detect_fallback(self, frame) -> list[Detection]:
        """Contour-based fallback when YOLO is unavailable."""
        h, w = frame.shape[:2]
        fg_mask = self._bg_subtractor.apply(frame)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < (w * h * 0.02):
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            aspect = bw / max(bh, 1)
            if aspect < 0.2 or aspect > 5.0:
                continue

            crop = frame[y : y + bh, x : x + bw]
            if crop.size == 0:
                continue
            color_std = np.std(crop)
            conf = min(0.55 + color_std / 200.0, 0.85)

            detections.append(
                Detection(
                    track_id=-1,
                    x1=x,
                    y1=y,
                    x2=x + bw,
                    y2=y + bh,
                    confidence=conf,
                    class_name="garment",
                    class_id=0,
                )
            )

        return detections[:8]

    @property
    def mode(self) -> str:
        return "yolo" if self._use_yolo and self._model else "fallback"
