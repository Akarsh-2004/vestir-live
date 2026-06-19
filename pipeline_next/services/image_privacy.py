"""Strip EXIF and other embedded metadata before external API calls (Gemini, etc.)."""

from __future__ import annotations

import base64
import io
import logging
from typing import Literal, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger("VestirAI.ImagePrivacy")

ImageArray = np.ndarray


def scrub_upload_bytes(file_bytes: bytes) -> bytes:
    """
    Re-encode uploaded image bytes as JPEG with no EXIF/IPTC/XMP.

    Used when persisting uploads so the pipeline never retains camera GPS, device IDs, etc.
    """
    if not file_bytes:
        return file_bytes
    try:
        from PIL import Image

        pil = Image.open(io.BytesIO(file_bytes))
        pil = pil.convert("RGB")
        out = io.BytesIO()
        pil.save(out, format="JPEG", quality=92, optimize=True)
        return out.getvalue()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Upload metadata scrub failed, storing raw bytes: %s", exc)
        return file_bytes


def scrub_bytes_for_external_api(
    image_bytes: bytes,
    *,
    prefer_jpeg: bool = True,
    jpeg_quality: int = 92,
) -> Tuple[bytes, str]:
    """
    Decode arbitrary image bytes and re-encode without metadata.

    Returns (payload_bytes, mime_type).
    """
    if not image_bytes:
        return image_bytes, "application/octet-stream"
    try:
        from PIL import Image

        pil = Image.open(io.BytesIO(image_bytes))
        if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
            pil = pil.convert("RGBA")
            out = io.BytesIO()
            pil.save(out, format="PNG", optimize=True)
            return out.getvalue(), "image/png"
        pil = pil.convert("RGB")
        out = io.BytesIO()
        if prefer_jpeg:
            pil.save(out, format="JPEG", quality=jpeg_quality, optimize=True)
            return out.getvalue(), "image/jpeg"
        pil.save(out, format="PNG", optimize=True)
        return out.getvalue(), "image/png"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Byte scrub for external API failed: %s", exc)
        return image_bytes, "image/png"


def _pil_from_bgr(img_bgr: ImageArray) -> "Image.Image":
    from PIL import Image

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _pil_from_rgba(img_rgba: ImageArray) -> "Image.Image":
    from PIL import Image

    return Image.fromarray(img_rgba, mode="RGBA")


def encode_for_external_api(
    img: ImageArray,
    *,
    fmt: Literal["jpeg", "png"] = "jpeg",
    jpeg_quality: int = 90,
) -> Tuple[bytes, str]:
    """Encode a numpy crop as metadata-free JPEG or PNG."""
    if img is None or img.size == 0:
        raise ValueError("empty image")
    out = io.BytesIO()
    if img.ndim == 3 and img.shape[2] == 4:
        pil = _pil_from_rgba(img)
        if fmt == "jpeg":
            pil = pil.convert("RGB")
            pil.save(out, format="JPEG", quality=jpeg_quality, optimize=True)
            return out.getvalue(), "image/jpeg"
        pil.save(out, format="PNG", optimize=True)
        return out.getvalue(), "image/png"

    pil = _pil_from_bgr(img)
    if fmt == "jpeg":
        pil.save(out, format="JPEG", quality=jpeg_quality, optimize=True)
        return out.getvalue(), "image/jpeg"
    pil.save(out, format="PNG", optimize=True)
    return out.getvalue(), "image/png"


def inline_data_for_gemini(
    img: ImageArray,
    *,
    fmt: Literal["jpeg", "png"] = "jpeg",
    jpeg_quality: int = 90,
) -> dict:
    """Gemini REST ``parts[]`` entry with no embedded file metadata."""
    payload, mime = encode_for_external_api(img, fmt=fmt, jpeg_quality=jpeg_quality)
    return {
        "inlineData": {
            "mimeType": mime,
            "data": base64.b64encode(payload).decode("ascii"),
        }
    }


def inline_data_from_bytes_for_gemini(
    image_bytes: bytes,
    *,
    prefer_jpeg: bool = True,
    jpeg_quality: int = 92,
) -> dict:
    """Scrub raw file bytes then return a Gemini ``parts[]`` image entry."""
    payload, mime = scrub_bytes_for_external_api(
        image_bytes,
        prefer_jpeg=prefer_jpeg,
        jpeg_quality=jpeg_quality,
    )
    return {
        "inlineData": {
            "mimeType": mime,
            "data": base64.b64encode(payload).decode("ascii"),
        }
    }
