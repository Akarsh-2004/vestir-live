"""Supabase JWT auth + optional RevenueCat subscription gate.

When ``SUPABASE_AUTH_REQUIRED=1``, protected API routes need
``Authorization: Bearer <supabase_access_token>``.

When ``REVENUECAT_SUBSCRIPTION_REQUIRED=1``, authenticated routes also
require an active RevenueCat entitlement linked to the Supabase user id.
"""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from pipeline_next.config import settings
from pipeline_next.services.revenuecat_client import has_active_entitlement
from pipeline_next.services.supabase_client import verify_supabase_jwt

_NO_AUTH_PREFIXES = (
    "/health",
    "/data/storage/",
    "/api/billing/config",
    "/api/billing/revenuecat/",
)

_NO_SUBSCRIPTION_PREFIXES = _NO_AUTH_PREFIXES + (
    "/api/billing/subscription",
    "/api/profile",
)


class SupabaseAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        # Browsers send OPTIONS before cross-origin POST/JSON with Authorization.
        if request.method == "OPTIONS":
            return await call_next(request)

        if not settings.supabase_auth_required:
            return await call_next(request)

        if any(path.startswith(p) for p in _NO_AUTH_PREFIXES):
            return await call_next(request)

        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return JSONResponse(status_code=401, content={"detail": "Authentication required"})

        token = auth[7:].strip()
        claims = verify_supabase_jwt(token)
        if not claims:
            return JSONResponse(status_code=401, content={"detail": "Invalid or expired token"})

        user_id = claims.get("sub")
        request.state.user_id = user_id
        request.state.user_email = claims.get("email")

        if settings.revenuecat_subscription_required:
            if any(path.startswith(p) for p in _NO_SUBSCRIPTION_PREFIXES):
                return await call_next(request)
            if not settings.revenuecat_secret_api_key:
                return JSONResponse(
                    status_code=503,
                    content={"detail": "Subscription verification is not configured"},
                )
            if not user_id or not has_active_entitlement(str(user_id)):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Active subscription required"},
                )

        return await call_next(request)
