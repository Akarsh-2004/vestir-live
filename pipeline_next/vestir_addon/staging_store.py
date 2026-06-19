"""Persistent addon job staging — survives Render restarts and multi-instance routing."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from pipeline_next.database.storage import get_job, update_job
from pipeline_next.services.cache import upload_cache
from pipeline_next.vestir_addon.crop_payload import embed_crop_payloads

logger = logging.getLogger("VestirAI.AddonStaging")

ADDON_CACHE_PREFIX = "addon_job_"


def cache_key(job_id: str) -> str:
    return f"{ADDON_CACHE_PREFIX}{job_id}"


def _serialize_cache(job_cache: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in job_cache.items():
        if isinstance(val, Path):
            out[key] = str(val)
        else:
            out[key] = val
    return out


def _deserialize_cache(data: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(data)
    for key in ("img_path", "display_path"):
        if key in out and out[key]:
            out[key] = Path(str(out[key]))
    return out


def _read_staging_from_db(job_id: str) -> Optional[Dict[str, Any]]:
    job = get_job(job_id)
    if not job:
        return None
    result = job.get("result")
    if not isinstance(result, list):
        return None
    for entry in result:
        if isinstance(entry, dict) and entry.get("addon_staging"):
            staging = entry["addon_staging"]
            if isinstance(staging, dict):
                return _deserialize_cache(staging)
    return None


def _embed_parse_crop_payloads(job_cache: Dict[str, Any]) -> None:
    parse_result = job_cache.get("parse_result")
    if not isinstance(parse_result, dict):
        return
    parts = parse_result.get("parts")
    if isinstance(parts, list):
        embed_crop_payloads(parts)


def _write_staging_to_db(job_id: str, job_cache: Dict[str, Any]) -> None:
    job = get_job(job_id)
    if not job:
        return
    status = job.get("status") or "queued"
    payload = _serialize_cache(job_cache)
    try:
        json.dumps(payload)
    except TypeError as exc:
        logger.warning("Addon staging not JSON-serializable for %s: %s", job_id, exc)
        return
    update_job(
        job_id=job_id,
        status=status,
        result=[{"addon_staging": payload}],
    )


def get_addon_job_cache(job_id: str) -> Optional[Dict[str, Any]]:
    """Memory cache first, then SQLite staging fallback."""
    cached = upload_cache.get(cache_key(job_id))
    if cached:
        return cached
    restored = _read_staging_from_db(job_id)
    if restored:
        upload_cache.set(cache_key(job_id), restored)
        logger.info("Restored addon staging from DB for job %s", job_id)
    return restored


def set_addon_job_cache(job_id: str, job_cache: Dict[str, Any]) -> None:
    if job_cache.get("parse_result"):
        _embed_parse_crop_payloads(job_cache)
    upload_cache.set(cache_key(job_id), job_cache)
    if job_cache.get("parse_result"):
        _write_staging_to_db(job_id, job_cache)


def touch_addon_job_cache(job_id: str, job_cache: Dict[str, Any]) -> None:
    """Update in-memory cache; persist analyze + parse + live_scan staging to SQLite."""
    if job_cache.get("parse_result"):
        _embed_parse_crop_payloads(job_cache)
    upload_cache.set(cache_key(job_id), job_cache)
    should_persist = (
        job_cache.get("parse_result")
        or job_cache.get("captures")
        or job_cache.get("upload_mode") == "live_scan"
        or job_cache.get("cached_people")  # non-empty list only
    )
    if should_persist:
        _write_staging_to_db(job_id, job_cache)


def clear_addon_job_cache(job_id: str) -> None:
    upload_cache.delete(cache_key(job_id))
