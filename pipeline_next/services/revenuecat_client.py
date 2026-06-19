"""RevenueCat server-side subscriber checks (Supabase user id = app_user_id)."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from pipeline_next.config import settings

logger = logging.getLogger("VestirAI.RevenueCat")

_CACHE_TTL_SEC = 60.0
_entitlement_cache: dict[str, tuple[float, bool]] = {}


def _parse_entitlement_active(payload: dict[str, Any]) -> bool:
    ent_id = settings.revenuecat_entitlement_id
    subscriber = payload.get("subscriber") or {}
    entitlements = subscriber.get("entitlements") or {}
    ent = entitlements.get(ent_id)
    if not ent:
        return False
    expires = ent.get("expires_date")
    if not expires:
        return True
    try:
        from datetime import datetime, timezone

        exp = datetime.fromisoformat(expires.replace("Z", "+00:00"))
        return exp > datetime.now(timezone.utc)
    except Exception:  # noqa: BLE001
        return False


def has_active_entitlement(app_user_id: str) -> bool:
    """Return True when RevenueCat shows an active entitlement for this user."""
    if not app_user_id or not settings.revenuecat_secret_api_key:
        return False

    now = time.monotonic()
    cached = _entitlement_cache.get(app_user_id)
    if cached and now - cached[0] < _CACHE_TTL_SEC:
        return cached[1]

    url = (
        "https://api.revenuecat.com/v1/subscribers/"
        f"{urllib.parse.quote(app_user_id, safe='')}"
    )
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {settings.revenuecat_secret_api_key}",
            "Content-Type": "application/json",
        },
        method="GET",
    )
    active = False
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            active = _parse_entitlement_active(payload)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            active = False
        else:
            logger.warning("RevenueCat subscriber lookup failed: %s", exc.code)
            active = False
    except Exception as exc:  # noqa: BLE001
        logger.warning("RevenueCat subscriber lookup error: %s", exc)
        active = False

    _entitlement_cache[app_user_id] = (now, active)
    return active
