"""Confidence fusion across detector, CLIP, mask, and quality."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CascadeResult:
    final_confidence: float
    detector_conf: float
    garment_conf: float
    mask_quality: float
    completeness: float
    quality_score: float


def fuse_confidence(
    *,
    detector_conf: float,
    garment_conf: float,
    mask_quality: float,
    completeness: float,
    quality_score: float,
    track_stability: float = 1.0,
) -> CascadeResult:
    final = (
        detector_conf * 0.18
        + garment_conf * 0.22
        + mask_quality * 0.18
        + completeness * 0.18
        + quality_score * 0.14
        + track_stability * 0.10
    )
    return CascadeResult(
        final_confidence=round(min(1.0, max(0.0, final)), 3),
        detector_conf=round(detector_conf, 3),
        garment_conf=round(garment_conf, 3),
        mask_quality=round(mask_quality, 3),
        completeness=round(completeness, 3),
        quality_score=round(quality_score, 3),
    )
