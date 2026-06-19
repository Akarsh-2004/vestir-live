"""Detect garments held toward the camera (plain shirts, low-light)."""

from __future__ import annotations

import logging
from typing import Sequence

import cv2
import numpy as np

from pipeline.live_scan.types import Detection

logger = logging.getLogger("VestirAI.HeldGarment")


def _contours_to_detections(
    contours: list,
    frame_h: int,
    frame_w: int,
    *,
    min_area_frac: float = 0.05,
    max_area_frac: float = 0.92,
    source: str,
) -> list[Detection]:
    out: list[Detection] = []
    frame_area = float(frame_h * frame_w)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * min_area_frac or area > frame_area * max_area_frac:
            continue
        x, y, gw, gh = cv2.boundingRect(cnt)
        if gw < 8 or gh < 8:
            continue
        aspect = gw / max(1, gh)
        if aspect < 0.3 or aspect > 4.0:
            continue
        epsilon = 0.002 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        poly = approx.reshape((-1, 2)).astype(float).tolist()
        conf = min(0.95, float(area / frame_area) + 0.15)
        out.append(
            Detection(
                track_id=-1,
                x1=int(x),
                y1=int(y),
                x2=int(x + gw),
                y2=int(y + gh),
                confidence=conf,
                class_name="garment",
                class_id=-1,
                polygon=poly,
            )
        )
    return out


def _otsu_contours(gray: np.ndarray) -> list:
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    boundary = np.concatenate([thresh[0, :], thresh[-1, :], thresh[:, 0], thresh[:, -1]])
    if np.mean(boundary) > 127:
        thresh = cv2.bitwise_not(thresh)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def _clahe_contours(gray: np.ndarray) -> list:
    """Boost contrast for plain / dark garments in low light."""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return _otsu_contours(enhanced)


def _edge_contours(gray: np.ndarray) -> list:
    """Find garment outline when fill segmentation fails (plain black tee)."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def _center_bias_score(det: Detection, frame_w: int, frame_h: int) -> float:
    cx = (det.x1 + det.x2) / 2.0
    cy = (det.y1 + det.y2) / 2.0
    dx = abs(cx - frame_w / 2) / max(1, frame_w / 2)
    dy = abs(cy - frame_h / 2) / max(1, frame_h / 2)
    return max(0.0, 1.0 - (dx * 0.6 + dy * 0.4))


def detect_held_garments(
    frame_bgr: np.ndarray,
    person_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    *,
    allow_without_person: bool = False,
) -> list[Detection]:
    """
    Find clothing held toward the camera when YOLO misses plain / dark items.
    With allow_without_person, also supports flat lay / rack without a person.
    """
    if not person_boxes and not allow_without_person:
        return []

    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    candidates: list[Detection] = []
    for contours, source in (
        (_otsu_contours(gray), "held-otsu"),
        (_clahe_contours(gray), "held-clahe"),
        (_edge_contours(gray), "held-edge"),
    ):
        candidates.extend(_contours_to_detections(contours, h, w, source=source))

    if not candidates:
        return []

    # Prefer large, centered blobs (typical held-shirt pose)
    scored = sorted(
        candidates,
        key=lambda d: (
            d.area_fraction(w, h) * 0.6
            + _center_bias_score(d, w, h) * 0.25
            + d.confidence * 0.15
        ),
        reverse=True,
    )

    best = scored[0]
    # Tag as shirt/top so scene filter accepts it with person present
    return [
        Detection(
            track_id=-1,
            x1=best.x1,
            y1=best.y1,
            x2=best.x2,
            y2=best.y2,
            confidence=best.confidence,
            class_name="shirt",
            class_id=best.class_id,
            polygon=best.polygon,
        )
    ]
