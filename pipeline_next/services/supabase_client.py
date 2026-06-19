"""Supabase helpers — JWT verification and optional Storage uploads."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Optional

import jwt

from pipeline_next.config import settings

logger = logging.getLogger("VestirAI.Supabase")


@lru_cache(maxsize=1)
def get_supabase_admin():
    """Lazy Supabase client (service role). Returns None when not configured."""
    if not settings.supabase_configured:
        return None
    try:
        from supabase import create_client

        return create_client(settings.supabase_url, settings.supabase_service_role_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Supabase client init failed: %s", exc)
        return None


def _claims_from_user(user: Any) -> Optional[dict[str, Any]]:
    if not user:
        return None
    uid = getattr(user, "id", None)
    if uid is None and isinstance(user, dict):
        uid = user.get("id")
    if not uid:
        return None
    email = getattr(user, "email", None)
    if email is None and isinstance(user, dict):
        email = user.get("email")
    return {"sub": str(uid), "email": email}


def _verify_via_supabase_api(token: str) -> Optional[dict[str, Any]]:
    """Validate JWT through Supabase Auth (no local JWT secret required)."""
    client = get_supabase_admin()
    if not client:
        return None
    try:
        resp = client.auth.get_user(token)
        user = getattr(resp, "user", None)
        return _claims_from_user(user)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Supabase get_user fallback failed: %s", exc)
        return None


def verify_supabase_jwt(token: str) -> Optional[dict[str, Any]]:
    """Validate a Supabase access token. Returns claims or None."""
    if not token:
        return None

    secret = settings.supabase_jwt_secret
    if secret:
        try:
            return jwt.decode(
                token,
                secret,
                algorithms=["HS256"],
                audience="authenticated",
            )
        except jwt.PyJWTError as exc:
            logger.debug("JWT local verify failed: %s", exc)

    return _verify_via_supabase_api(token)


def public_storage_url(relative_path: str) -> Optional[str]:
    """Public URL for a file in Supabase Storage (when bucket is public)."""
    if not settings.supabase_url or not relative_path:
        return None
    path = relative_path.replace("\\", "/").lstrip("/")
    if path.startswith("data/storage/"):
        path = path[len("data/storage/") :]
    bucket = settings.supabase_storage_bucket
    return f"{settings.supabase_url}/storage/v1/object/public/{bucket}/{path}"


def upload_bytes_to_storage(path: str, data: bytes, content_type: str = "image/png") -> Optional[str]:
    """Upload bytes to Supabase Storage. Returns public URL or None on failure."""
    client = get_supabase_admin()
    if not client:
        return None
    key = path.replace("\\", "/").lstrip("/")
    if key.startswith("data/storage/"):
        key = key[len("data/storage/") :]
    try:
        client.storage.from_(settings.supabase_storage_bucket).upload(
            key,
            data,
            {"content-type": content_type, "upsert": "true"},
        )
        return public_storage_url(key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Supabase upload failed for %s: %s", key, exc)
        return None
