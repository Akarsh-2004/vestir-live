"""Reject wall/mirror/background blobs before Gemini or save."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pipeline_next.live_scan.types import Detection


@dataclass(frozen=True)
class GarmentValidation:
    valid: bool
    confidence: float
    reason: str


def _visible_rgb(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[:, :, 3] if rgba.shape[2] == 4 else np.full(rgba.shape[:2], 255, dtype=np.uint8)
    mask = alpha > 40
    if not np.any(mask):
        return np.empty((0, 3), dtype=np.uint8)
    rgb = rgba[:, :, :3][mask]
    return rgb.astype(np.float32)


def _uniform_surface_score(pixels: np.ndarray) -> float:
    """0 = textured garment, 1 = flat wall/mirror."""
    if pixels.size == 0:
        return 1.0
    std = float(np.std(pixels))
    if std < 10.0:
        return 0.95
    if std < 18.0:
        return 0.75
    mean = pixels.mean(axis=0)
    dist = np.linalg.norm(pixels - mean, axis=1)
    tight = float(np.mean(dist < 22.0))
    return max(0.0, min(1.0, tight * 0.85 + (1.0 - min(std / 45.0, 1.0)) * 0.15))


def _texture_score(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return min(float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 180.0, 1.0)


def _mask_quality_score(rgba: np.ndarray) -> float:
    alpha = rgba[:, :, 3]
    mask = (alpha > 40).astype(np.uint8)
    if mask.sum() < 80:
        return 0.0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 1:
        return 0.0
    solidity = area / hull_area
    # Perfect rectangles (walls) ≈ 1.0; garments usually more irregular
    if solidity > 0.98 and area > 4000:
        return 0.25
    return min(1.0, solidity * 0.6 + 0.4)


def validate_isolated_garment(rgba: np.ndarray) -> GarmentValidation:
    """Check RGBA crop looks like clothing, not wall/mirror/background."""
    pixels = _visible_rgb(rgba)
    if pixels.shape[0] < 120:
        return GarmentValidation(False, 0.0, "region too small")

    uniform = _uniform_surface_score(pixels)
    gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2GRAY)
    alpha = rgba[:, :, 3] if rgba.shape[2] == 4 else np.full(gray.shape, 255, dtype=np.uint8)
    tex = _texture_score(gray[alpha > 40])
    mask_q = _mask_quality_score(rgba)

    confidence = round((1.0 - uniform) * 0.45 + tex * 0.35 + mask_q * 0.20, 3)

    if uniform > 0.82 and tex < 0.18:
        return GarmentValidation(False, confidence, "looks like a wall or mirror")
    if tex < 0.08 and uniform > 0.65:
        return GarmentValidation(False, confidence, "surface is too flat for clothing")
    if confidence < 0.42:
        return GarmentValidation(False, confidence, "not an isolated garment")
    return GarmentValidation(True, confidence, "ok")


def validate_bbox_region(frame_bgr: np.ndarray, det: Detection) -> GarmentValidation:
    """Fast pre-filter on frame bbox before showing tap target."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, det.x1)
    y1 = max(0, det.y1)
    x2 = min(w, det.x2)
    y2 = min(h, det.y2)
    if x2 <= x1 or y2 <= y1:
        return GarmentValidation(False, 0.0, "invalid box")

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return GarmentValidation(False, 0.0, "empty region")

    pixels = crop.reshape(-1, 3).astype(np.float32)
    uniform = _uniform_surface_score(pixels)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    tex = _texture_score(gray)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edge_density = float(np.count_nonzero(edges)) / max(1, edges.size)
    confidence = round((1.0 - uniform) * 0.45 + tex * 0.35 + min(edge_density * 8, 1.0) * 0.20, 3)

    if uniform > 0.88 and tex < 0.12 and edge_density < 0.02:
        return GarmentValidation(False, confidence, "background surface")
    if confidence < 0.28:
        return GarmentValidation(False, confidence, "low garment confidence")
    return GarmentValidation(True, confidence, "ok")
