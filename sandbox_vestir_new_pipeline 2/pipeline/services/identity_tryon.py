"""Identity-preserving try-on orchestration (sandbox tree)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from pipeline.config import settings
from pipeline.composer.gemini_image import (
    GeminiImageError,
    identity_swap_tryon,
)

logger = logging.getLogger("VestirAI.IdentityTryOn")


@dataclass
class IdentityTryOnResult:
    png_bytes: bytes
    source_model: str
    gemini_used: bool
    preview_only: bool
    gemini_note: str


def _try_instantid(model_bytes: bytes, user_bytes: bytes) -> Optional[IdentityTryOnResult]:
    if not settings.instantid_enabled:
        return None
    logger.info("[IdentityTryOn] INSTANTID_ENABLED=1 but local VTON weights are not installed yet")
    return None


def run_identity_swap(model_bytes: bytes, user_bytes: bytes) -> IdentityTryOnResult:
    instantid = _try_instantid(model_bytes, user_bytes)
    if instantid is not None:
        return instantid

    gemini_note = ""
    try:
        gi = identity_swap_tryon(model_bytes, user_bytes)
        return IdentityTryOnResult(
            png_bytes=gi.png_bytes,
            source_model=gi.source_model,
            gemini_used=True,
            preview_only=False,
            gemini_note=f"Generated with {gi.source_model}",
        )
    except GeminiImageError as exc:
        err_text = str(exc)
        gemini_note = err_text[:280]
        if "429" in err_text or "quota" in err_text.lower():
            gemini_note = (
                "Gemini image quota exceeded. Enable billing or wait for quota reset. "
                "See https://ai.google.dev/gemini-api/docs/rate-limits"
            )
        logger.warning("[IdentityTryOn] Gemini failed: %s", exc)

    if settings.allow_opencv_tryon_fallback:
        try:
            from pipeline.api.tryon import _opencv_face_swap

            png = _opencv_face_swap(model_bytes, user_bytes)
            return IdentityTryOnResult(
                png_bytes=png,
                source_model="opencv-face-swap",
                gemini_used=False,
                preview_only=True,
                gemini_note=gemini_note or "Local face-preview fallback (not AI try-on).",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[IdentityTryOn] OpenCV fallback failed: %s", exc)

    raise GeminiImageError(
        gemini_note
        or "Identity swap failed. Gemini image generation unavailable and OpenCV fallback is disabled."
    )
