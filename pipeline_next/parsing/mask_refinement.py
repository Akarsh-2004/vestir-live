"""Mask refinement, parser fusion, quality metrics, and clean RGBA export.

Used by worn + flat-lay extraction paths. Does not change pipeline routing —
only improves segmentation output quality before wardrobe export.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.parsing.mask_cleanup import MaskCleanup

logger = logging.getLogger("VestirAI.MaskRefinement")


@dataclass
class MaskQualityMetrics:
    foreground_pixels: int
    bbox_fill: float
    solidity: float
    num_components: int
    hole_pixels: int
    aspect: float
    height_ratio: float
    width_ratio: float

    def score(self) -> float:
        """0–1 aggregate quality (higher = better)."""
        if self.foreground_pixels < 80:
            return 0.0
        s = 0.0
        s += min(1.0, self.bbox_fill) * 0.25
        s += min(1.0, self.solidity) * 0.25
        s += (1.0 if self.num_components <= 2 else max(0.0, 1.0 - 0.2 * (self.num_components - 2))) * 0.2
        s += (1.0 if self.hole_pixels < self.foreground_pixels * 0.08 else 0.4) * 0.15
        s += min(1.0, min(self.height_ratio, self.width_ratio) / 0.2) * 0.15
        return float(np.clip(s, 0.0, 1.0))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a_fg = a > 0
    b_fg = b > 0
    inter = int(np.sum(a_fg & b_fg))
    union = int(np.sum(a_fg | b_fg))
    if union == 0:
        return 0.0
    return inter / union


def fuse_parser_masks(
    primary: np.ndarray,
    secondary: np.ndarray,
    *,
    label: str,
) -> Tuple[np.ndarray, str]:
    """
    Combine FASHN (primary) + clothes SegFormer (secondary) when fallback fusion runs.

    High IoU → intersection; moderate IoU → union; low IoU → keep FASHN primary.
    """
    if primary is None or not np.any(primary > 0):
        return secondary, "segformer_fallback"
    if secondary is None or not np.any(secondary > 0):
        return primary, "fashn_primary"

    iou = mask_iou(primary, secondary)
    if iou >= 0.55:
        fused = cv2.bitwise_and(primary, secondary)
        if int(np.sum(fused > 0)) < int(np.sum(primary > 0)) * 0.35:
            fused = cv2.bitwise_or(primary, secondary)
        source = "fused_intersection"
    elif iou >= 0.25:
        fused = cv2.bitwise_or(primary, secondary)
        source = "fused_union"
    else:
        # Large disagreement — trust FASHN human-parser (fashion-specific classes).
        fused = primary
        source = "fashn_primary"

    fused = refine_binary_mask(fused, label=label, aggressive=False)
    logger.debug("Parser fusion %s IoU=%.2f source=%s", label, iou, source)
    return fused, source


def refine_binary_mask(
    mask: np.ndarray,
    *,
    label: str = "top_garment",
    aggressive: bool = True,
) -> np.ndarray:
    """
    Standard post-processing: close → fill holes → drop specks → largest component(s) → smooth.
    """
    if mask is None or mask.size == 0 or not np.any(mask > 0):
        return mask.copy() if mask is not None else mask

    out = ((mask > 0).astype(np.uint8) * 255).copy()
    out = MaskCleanup.repair_silhouette(out, label=label)

    min_area = max(80, int(settings.min_component_area * (0.5 if not aggressive else 1.0)))
    max_components = 2 if label == "bottom_garment" else 1
    out = MaskCleanup.filter_connected_components(out, min_area=min_area, max_components=max_components)
    out = MaskCleanup.fill_holes(out)

    if aggressive and label in {"top_garment", "outerwear", "dress"}:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k, iterations=1)

    return out


def edge_aware_alpha(alpha: np.ndarray, guide_bgr: np.ndarray) -> np.ndarray:
    """Edge-preserving alpha smooth — reduces jaggies without shrinking collars/cuffs."""
    if alpha is None or not np.any(alpha > 0):
        return alpha
    guide_gray = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY)
    smoothed = cv2.bilateralFilter(alpha, d=5, sigmaColor=40, sigmaSpace=40)
    edge = cv2.Canny(guide_gray, 60, 120)
    edge = cv2.dilate(edge, np.ones((3, 3), np.uint8), iterations=1)
    blend = np.where(edge > 0, alpha, smoothed)
    interior = alpha > 200
    out = np.where(interior, 255, blend)
    return np.where(out < 16, 0, out).astype(np.uint8)


def compute_mask_quality(
    mask: np.ndarray,
    *,
    label: str,
    crop_h: int,
    crop_w: int,
) -> MaskQualityMetrics:
    fg = int(np.sum(mask > 50))
    ys, xs = np.where(mask > 50)
    if fg == 0 or len(xs) == 0:
        return MaskQualityMetrics(0, 0, 0, 0, 0, 0, 0, 0)

    mh = int(ys.max() - ys.min() + 1)
    mw = int(xs.max() - xs.min() + 1)
    tight_area = max(1, mh * mw)
    solidity = fg / tight_area
    bbox_fill = fg / max(1, crop_h * crop_w)

    contours, _ = cv2.findContours(
        (mask > 50).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    num_components = len(contours)

    holes = _internal_hole_pixels(mask)
    aspect = mw / max(1, mh)

    return MaskQualityMetrics(
        foreground_pixels=fg,
        bbox_fill=bbox_fill,
        solidity=solidity,
        num_components=num_components,
        hole_pixels=holes,
        aspect=aspect,
        height_ratio=mh / max(1, crop_h),
        width_ratio=mw / max(1, crop_w),
    )


def _internal_hole_pixels(mask: np.ndarray) -> int:
    fg = (mask > 50).astype(np.uint8) * 255
    inv = cv2.bitwise_not(fg)
    flood = inv.copy()
    pad = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, pad, (0, 0), 0)
    holes = np.logical_and(flood > 0, fg == 0)
    return int(np.sum(holes))


def mask_passes_quality(metrics: MaskQualityMetrics, label: str) -> bool:
    min_fg = max(400, 120)
    if metrics.foreground_pixels < min_fg:
        return False

    min_coverage = float(getattr(settings, "worn_mask_min_coverage", 0.28))
    min_height = float(getattr(settings, "worn_mask_min_height_ratio", 0.25))
    max_aspect = float(getattr(settings, "worn_mask_max_aspect", 4.0))
    max_components = int(getattr(settings, "worn_mask_max_components", 3))

    if metrics.solidity < 0.22:
        return False
    if metrics.num_components > max_components:
        return False
    if metrics.bbox_fill < min_coverage:
        return False

    if label in {"top_garment", "outerwear", "dress"}:
        if metrics.aspect > max_aspect or metrics.height_ratio < min_height:
            return False
    if label == "bottom_garment":
        if metrics.height_ratio < min_height or metrics.width_ratio < 0.18:
            return False
        if metrics.aspect > max_aspect:
            return False
    if label in {"footwear", "left_shoe", "right_shoe"}:
        if metrics.height_ratio < 0.08:
            return False

    return metrics.score() >= 0.42


def rgba_has_opaque_black_artifacts(rgba: np.ndarray, *, lum_thresh: int = 18) -> bool:
    """True when too many foreground pixels are near-black (inpaint failure)."""
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
        return True
    alpha = rgba[:, :, 3]
    fg = alpha >= 8
    if not np.any(fg):
        return True
    lum = np.max(rgba[:, :, :3], axis=2)
    black_fg = int(np.sum(fg & (lum < lum_thresh)))
    return black_fg > max(80, int(np.sum(fg) * 0.08))


def rgba_passes_quality(rgba: np.ndarray, label: str) -> bool:
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
        return False
    if rgba_has_opaque_black_artifacts(rgba):
        return False
    h, w = rgba.shape[:2]
    metrics = compute_mask_quality(rgba[:, :, 3], label=label, crop_h=h, crop_w=w)
    return mask_passes_quality(metrics, label)


def build_rgba_from_mask(crop_bgr: np.ndarray, mask: np.ndarray, *, label: str) -> np.ndarray:
    """
    Clean RGBA: original BGR→RGB, alpha from mask, zero RGB where transparent.
    Prevents black/dark halos in PNG viewers (non-premultiplied export).
    """
    refined = refine_binary_mask(mask, label=label)
    alpha = edge_aware_alpha(refined, crop_bgr)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgba = np.zeros((*crop_bgr.shape[:2], 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = alpha
    transparent = alpha < 8
    rgba[transparent, :3] = 0
    return rgba


def apply_confidence_gate(mask: np.ndarray, confidence_map: np.ndarray, min_conf: float = 0.35) -> np.ndarray:
    """Drop SegFormer pixels where class confidence is below threshold."""
    if mask is None or confidence_map is None:
        return mask
    if confidence_map.shape[:2] != mask.shape[:2]:
        return mask
    gate = (confidence_map >= min_conf).astype(np.uint8) * 255
    return cv2.bitwise_and(mask, gate)
