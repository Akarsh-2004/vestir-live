"""Supabase-backed user profiles (measurements, wardrobes, profile photo path)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from pipeline_next.services.supabase_client import (
    get_supabase_admin,
    public_storage_url,
    upload_bytes_to_storage,
)

logger = logging.getLogger("VestirAI.UserProfile")

DEFAULT_WARDROBES: list[dict[str, Any]] = [
    {"id": "main", "name": "Main closet", "sort_order": 0},
]

DEFAULT_MEASUREMENTS: list[dict[str, str]] = [
    {"label": "Chest", "value": "", "unit": "cm"},
    {"label": "Waist", "value": "", "unit": "cm"},
    {"label": "Hips", "value": "", "unit": "cm"},
    {"label": "Inseam", "value": "", "unit": "cm"},
    {"label": "Shoulder", "value": "", "unit": "cm"},
    {"label": "Sleeve", "value": "", "unit": "cm"},
    {"label": "Neck", "value": "", "unit": "cm"},
    {"label": "Height", "value": "", "unit": "cm"},
]


def _default_profile(user_id: str) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "display_name": "",
        "height": "",
        "weight": "",
        "photo_path": "",
        "photo_url": "",
        "theme": "warm",
        "measurements": DEFAULT_MEASUREMENTS,
        "wardrobes": DEFAULT_WARDROBES,
    }


def _hydrate(row: dict[str, Any]) -> dict[str, Any]:
    photo_path = row.get("photo_path") or ""
    return {
        "user_id": row.get("user_id"),
        "display_name": row.get("display_name") or "",
        "height": row.get("height") or "",
        "weight": row.get("weight") or "",
        "photo_path": photo_path,
        "photo_url": public_storage_url(photo_path) if photo_path else "",
        "theme": row.get("theme") or "warm",
        "measurements": row.get("measurements") or DEFAULT_MEASUREMENTS,
        "wardrobes": row.get("wardrobes") or DEFAULT_WARDROBES,
        "updated_at": row.get("updated_at"),
    }


def get_profile(user_id: str) -> dict[str, Any]:
    client = get_supabase_admin()
    if not client:
        return _default_profile(user_id)
    try:
        res = client.table("profiles").select("*").eq("user_id", user_id).maybe_single().execute()
        row = res.data
        if not row:
            return _default_profile(user_id)
        return _hydrate(row)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Profile fetch failed for %s: %s", user_id, exc)
        return _default_profile(user_id)


def upsert_profile(user_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    client = get_supabase_admin()
    if not client:
        merged = _default_profile(user_id)
        merged.update({k: v for k, v in patch.items() if v is not None})
        return merged

    allowed = {
        "display_name",
        "height",
        "weight",
        "photo_path",
        "theme",
        "measurements",
        "wardrobes",
    }
    payload = {"user_id": user_id, "updated_at": datetime.now(timezone.utc).isoformat()}
    for key in allowed:
        if key in patch and patch[key] is not None:
            payload[key] = patch[key]

    try:
        client.table("profiles").upsert(payload, on_conflict="user_id").execute()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Profile upsert failed for %s: %s", user_id, exc)
        raise

    return get_profile(user_id)


def upload_profile_photo(user_id: str, data: bytes, content_type: str = "image/jpeg") -> dict[str, Any]:
    ext = "jpg"
    if "png" in content_type:
        ext = "png"
    elif "webp" in content_type:
        ext = "webp"
    storage_path = f"users/{user_id}/profile.{ext}"
    url = upload_bytes_to_storage(storage_path, data, content_type)
    if not url:
        raise RuntimeError("Profile photo upload failed")
    return upsert_profile(user_id, {"photo_path": storage_path})


def measurements_summary(profile: dict[str, Any]) -> dict[str, str]:
    """Flatten measurements list into a simple label → value map."""
    out: dict[str, str] = {}
    for row in profile.get("measurements") or []:
        label = (row.get("label") or "").strip()
        value = (row.get("value") or "").strip()
        if label and value:
            out[label] = value
    if profile.get("height"):
        out.setdefault("Height", str(profile["height"]))
    if profile.get("weight"):
        out["Weight"] = str(profile["weight"])
    return out
