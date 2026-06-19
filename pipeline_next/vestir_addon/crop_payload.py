"""Embed garment crop bytes in addon staging so confirm survives Render restarts."""
from __future__ import annotations

import base64
import logging
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline_next.config import settings

logger = logging.getLogger("VestirAI.AddonCropPayload")

CROP_B64_KEY = "rgba_crop_b64"


def _storage_suffix(relative: str) -> Optional[str]:
    rel = relative.replace("\\", "/").lstrip("/")
    marker = "data/storage/"
    if marker in rel:
        return rel.split(marker, 1)[1]
    if rel.startswith(marker):
        return rel[len(marker) :]
    return None


def _crop_read_candidates(relative: str) -> List:
    rel = relative.replace("\\", "/").lstrip("/")
    candidates = []
    suffix = _storage_suffix(rel)
    if suffix:
        candidates.append(settings.storage_dir / suffix)
        if settings._local_storage_dir != settings.storage_dir:
            candidates.append(settings._local_storage_dir / suffix)
        render_storage = settings.data_dir if settings.data_dir != settings.base_dir else None
        if render_storage is not None:
            alt = render_storage / "data" / "storage" / suffix
            if alt not in candidates:
                candidates.append(alt)
        canonical = settings.base_dir.parent / "data" / "storage" / suffix
        if canonical not in candidates:
            candidates.append(canonical)
    else:
        candidates.append(settings.resolve_data_path(rel))
    return candidates


def embed_crop_payloads(parts: List[Dict[str, Any]]) -> None:
    """Attach base64 PNG bytes to each part before persisting staging to SQLite."""
    for part in parts:
        if part.get(CROP_B64_KEY):
            continue
        rgba_rel = part.get("rgba_crop_path")
        if not rgba_rel:
            continue
        for path in _crop_read_candidates(str(rgba_rel)):
            if not path.exists():
                continue
            try:
                part[CROP_B64_KEY] = base64.b64encode(path.read_bytes()).decode("ascii")
                break
            except OSError as exc:
                logger.warning("Failed to read crop for staging %s: %s", path, exc)
        if not part.get(CROP_B64_KEY):
            logger.warning("Crop missing when persisting staging: %s", rgba_rel)


def load_part_crop_rgba(part: Dict[str, Any]) -> Optional[np.ndarray]:
    """Load a garment crop from embedded staging bytes or on-disk path."""
    b64 = part.get(CROP_B64_KEY)
    if b64:
        try:
            buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
            bgra = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if bgra is not None:
                if bgra.ndim == 3 and bgra.shape[2] == 4:
                    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
                if bgra.ndim == 3:
                    return cv2.cvtColor(bgra, cv2.COLOR_BGR2RGBA)
        except Exception as exc:
            logger.warning("Failed to decode embedded crop: %s", exc)

    rgba_rel = part.get("rgba_crop_path")
    if not rgba_rel:
        return None

    for path in _crop_read_candidates(str(rgba_rel)):
        bgra = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if bgra is not None:
            if bgra.ndim == 3 and bgra.shape[2] == 4:
                return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
            if bgra.ndim == 3:
                return cv2.cvtColor(bgra, cv2.COLOR_BGR2RGBA)

    tried = [str(p) for p in _crop_read_candidates(str(rgba_rel))]
    logger.warning(
        "Crop file missing at ingest for %s (tried: %s, embedded=%s)",
        rgba_rel,
        tried,
        bool(b64),
    )
    return None
