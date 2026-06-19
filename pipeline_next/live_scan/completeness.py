"""Garment completeness and integrity scoring."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CompletenessResult:
    score: float
    visible_fraction: float
    truncated_edges: list[str]
    reasons: list[str]


def _edge_truncation(mask: np.ndarray, margin: int = 3) -> list[str]:
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 40)
    if len(xs) == 0:
        return ["empty_mask"]
    truncated = []
    if xs.min() <= margin:
        truncated.append("left_cut")
    if ys.min() <= margin:
        truncated.append("top_cut")
    if xs.max() >= w - margin - 1:
        truncated.append("right_cut")
    if ys.max() >= h - margin - 1:
        truncated.append("bottom_cut")
    return truncated


def evaluate_completeness(rgba: np.ndarray, *, min_visible: float = 0.72) -> CompletenessResult:
    alpha = rgba[:, :, 3] if rgba.shape[2] == 4 else np.full(rgba.shape[:2], 255, dtype=np.uint8)
    h, w = alpha.shape[:2]
    visible = alpha > 40
    visible_fraction = float(visible.sum()) / max(1, h * w)

    truncated = _edge_truncation(alpha)
    reasons: list[str] = []

    # Mask solidity / hole detection
    mask_u8 = (visible.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = 0.5
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area > 1:
            solidity = area / hull_area

    edge_penalty = len(truncated) * 0.12
    score = visible_fraction * 0.5 + solidity * 0.35 + max(0, 1.0 - edge_penalty) * 0.15
    score = round(max(0.0, min(1.0, score)), 3)

    if visible_fraction < min_visible:
        reasons.append("incomplete")
    if "bottom_cut" in truncated or "top_cut" in truncated:
        reasons.append("garment_truncated")
    if solidity < 0.55:
        reasons.append("fragmented_mask")

    return CompletenessResult(
        score=score,
        visible_fraction=round(visible_fraction, 3),
        truncated_edges=truncated,
        reasons=reasons,
    )
