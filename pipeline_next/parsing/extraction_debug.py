"""Per-stage debug exports for worn-garment extraction (post-FASHN inference)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline_next.config import settings

logger = logging.getLogger("VestirAI.ExtractionDebug")

STAGE_ORDER = (
    "02_raw_fashn_mask",
    "04_after_overlap_subtract",
    "05_after_body_subtract",
    "07_after_grabcut",
    "08_final_rgba",
)


@dataclass
class StageRecord:
    name: str
    pixels: int = 0
    retain_ratio: float = 1.0
    path: str = ""


@dataclass
class ExtractionDebugTrail:
    job_id: str
    label: str
    category: str
    garment_index: int = 0
    enabled: bool = True
    stages: List[StageRecord] = field(default_factory=list)
    _baseline_pixels: int = 0
    _dir: Optional[Path] = None

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        slug = f"{self.label}_{self.garment_index:02d}"
        self._dir = settings.storage_dir / "debug" / "worn_extraction" / self.job_id / slug
        self._dir.mkdir(parents=True, exist_ok=True)

    @property
    def out_dir(self) -> Optional[Path]:
        return self._dir

    def save_mask_overlay(
        self,
        crop_bgr: np.ndarray,
        mask: Optional[np.ndarray],
        stage: str,
        *,
        tint: Tuple[int, int, int] = (0, 220, 0),
        alpha: float = 0.45,
        set_baseline: bool = False,
    ) -> None:
        if not self.enabled or self._dir is None or mask is None:
            return
        pixels = int(np.sum(mask > 0))
        if set_baseline and pixels > 0:
            self._baseline_pixels = pixels
        retain = pixels / max(1, self._baseline_pixels) if self._baseline_pixels else 1.0
        overlay = render_mask_overlay(crop_bgr, mask, tint=tint, alpha=alpha)
        path = self._dir / f"{self._slug(stage)}.png"
        cv2.imwrite(str(path), overlay)
        mask_path = self._dir / f"{self._slug(stage)}_mask.png"
        cv2.imwrite(str(mask_path), (mask > 0).astype(np.uint8) * 255)
        self._record(stage, pixels, path, retain)

    def save_rgba(self, rgba: np.ndarray, stage: str = "08_final_rgba") -> None:
        if not self.enabled or self._dir is None:
            return
        pixels = int(np.sum(rgba[:, :, 3] > 0)) if rgba is not None and rgba.ndim == 3 else 0
        retain = pixels / max(1, self._baseline_pixels) if self._baseline_pixels else 1.0
        path = self._dir / f"{self._slug(stage)}.png"
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        cv2.imwrite(str(path), bgra)
        self._record(stage, pixels, path, retain)

    def _slug(self, stage: str) -> str:
        return stage

    def _record(self, stage: str, pixels: int, path: Path, retain: float = 1.0) -> None:
        self.stages = [s for s in self.stages if s.name != stage]
        self.stages.append(
            StageRecord(name=stage, pixels=pixels, retain_ratio=retain, path=str(path))
        )

    def finish(self, quality_passed: bool) -> Dict[str, Any]:
        report = self.build_report(quality_passed)
        if self.enabled and self._dir is not None:
            report_path = self._dir / "stage_report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            logger.info(
                "Worn extraction debug %s/%s worst=%s retain=%.2f → %s",
                self.job_id,
                self.label,
                report.get("worst_stage"),
                report.get("worst_retain_ratio", 1.0),
                self._dir,
            )
        return report

    def build_report(self, quality_passed: bool) -> Dict[str, Any]:
        ordered = sorted(
            self.stages,
            key=lambda s: STAGE_ORDER.index(s.name) if s.name in STAGE_ORDER else 99,
        )
        worst_stage = ""
        worst_ratio = 1.0
        prev_pixels = self._baseline_pixels
        transitions: List[Dict[str, Any]] = []

        for rec in ordered:
            if rec.pixels <= 0:
                continue
            if prev_pixels > 0 and rec.pixels > 0:
                ratio = rec.pixels / prev_pixels
                transitions.append({
                    "stage": rec.name,
                    "pixels": rec.pixels,
                    "retain_from_prev": round(ratio, 4),
                    "loss_from_prev": round(1.0 - ratio, 4),
                })
                if ratio < worst_ratio:
                    worst_ratio = ratio
                    worst_stage = rec.name
                prev_pixels = rec.pixels
            elif rec.pixels > 0 and self._baseline_pixels > 0:
                ratio = rec.pixels / self._baseline_pixels
                if ratio < worst_ratio:
                    worst_ratio = ratio
                    worst_stage = rec.name
                prev_pixels = rec.pixels

        return {
            "job_id": self.job_id,
            "label": self.label,
            "category": self.category,
            "quality_gate_passed": quality_passed,
            "baseline_pixels": self._baseline_pixels,
            "worst_stage": worst_stage,
            "worst_retain_ratio": round(worst_ratio, 4),
            "stages": [
                {
                    "name": s.name,
                    "pixels": s.pixels,
                    "retain_ratio": round(s.retain_ratio, 4),
                    "path": s.path,
                }
                for s in ordered
            ],
            "transitions": transitions,
        }


def render_mask_overlay(
    crop_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    tint: Tuple[int, int, int] = (0, 220, 0),
    alpha: float = 0.45,
) -> np.ndarray:
    out = crop_bgr.copy()
    if mask.shape[:2] != crop_bgr.shape[:2]:
        mask = cv2.resize(mask, (crop_bgr.shape[1], crop_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    fg = mask > 0
    if not np.any(fg):
        return out
    tint_arr = np.array(tint, dtype=np.float32)
    out[fg] = (out[fg].astype(np.float32) * (1 - alpha) + tint_arr * alpha).astype(np.uint8)
    return out


def debug_enabled() -> bool:
    return bool(getattr(settings, "worn_extraction_debug", settings.debug_exports_enabled))


def make_trail(
    job_id: str,
    label: str,
    category: str,
    garment_index: int = 0,
) -> Optional[ExtractionDebugTrail]:
    if not debug_enabled():
        return None
    return ExtractionDebugTrail(
        job_id=job_id,
        label=label,
        category=category,
        garment_index=garment_index,
        enabled=True,
    )
