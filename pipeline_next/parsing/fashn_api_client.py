"""FASHN cloud API client (background-remove and related /v1/run endpoints)."""

from __future__ import annotations

import base64
import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

import cv2
import numpy as np

from pipeline_next.config import settings

logger = logging.getLogger("VestirAI.FashnAPI")

_FASHN_RUN_URL = "https://api.fashn.ai/v1/run"
_FASHN_STATUS_URL = "https://api.fashn.ai/v1/status"


def _image_to_data_uri(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Failed to encode image for FASHN API")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _request_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    method: str = "GET",
    timeout: int = 60,
) -> Dict[str, Any]:
    if not settings.fashion_api_key:
        raise RuntimeError("FASHION_API_KEY is not configured")
    headers = {
        "Authorization": f"Bearer {settings.fashion_api_key}",
        "Content-Type": "application/json",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("FASHN API returned non-object JSON")
        return parsed


def _decode_output_image(raw: str) -> tuple[Optional[np.ndarray], int]:
    payload = raw
    if payload.startswith("data:image"):
        payload = payload.split(",", 1)[1]
    png_bytes = base64.b64decode(payload)
    rgba = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if rgba is None:
        return None, len(png_bytes)
    if rgba.ndim == 2:
        rgba = cv2.cvtColor(rgba, cv2.COLOR_GRAY2BGRA)
    elif rgba.shape[2] == 3:
        from pipeline_next.parsing.garment_cleanup import strip_dark_matte_background

        return strip_dark_matte_background(rgba), len(png_bytes)
    from pipeline_next.parsing.garment_cleanup import strip_dark_matte_background

    return strip_dark_matte_background(rgba), len(png_bytes)


def background_remove_rgba(
    img_bgr: np.ndarray,
    *,
    timeout_sec: float = 45.0,
    garment_name: str = "",
) -> Optional[np.ndarray]:
    """Remove background via FASHN API; return RGBA or None on failure."""
    if not settings.fashion_api_key:
        return None
    try:
        pred = _request_json(
            _FASHN_RUN_URL,
            {
                "model_name": "background-remove",
                "inputs": {
                    "image": _image_to_data_uri(img_bgr),
                    "return_base64": True,
                },
            },
            method="POST",
            timeout=30,
        )
        pred_id = pred.get("id")
        if not pred_id:
            logger.warning("FASHN background-remove missing prediction id: %s", pred)
            return None

        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            status = _request_json(f"{_FASHN_STATUS_URL}/{pred_id}", timeout=15)
            state = str(status.get("status", "")).lower()
            if state == "completed":
                output = status.get("output") or []
                if not output:
                    logger.warning(
                        "FASHN response for %s: status=completed but empty output",
                        garment_name or "garment",
                    )
                    return None
                rgba, byte_len = _decode_output_image(str(output[0]))
                shape = rgba.shape if rgba is not None else None
                logger.info(
                    "FASHN response for %s: status=completed prediction_id=%s "
                    "decoded_shape=%s payload_bytes=%d",
                    garment_name or "garment",
                    pred_id,
                    shape,
                    byte_len,
                )
                return rgba
            if state in {"failed", "error", "canceled", "cancelled"}:
                logger.warning("FASHN background-remove failed: %s", status.get("error"))
                return None
            time.sleep(1.0)
        logger.warning("FASHN background-remove timed out for prediction %s", pred_id)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as exc:
        logger.warning("FASHN API background-remove failed: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("FASHN API background-remove unexpected error: %s", exc)
    return None
