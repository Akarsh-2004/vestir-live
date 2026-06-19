import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from pipeline_next.config import settings
from pipeline_next.services.revenuecat_client import has_active_entitlement

logger = logging.getLogger("VestirAI.Billing")

router = APIRouter(prefix="/api/billing", tags=["Billing"])


def _stripe_request(method: str, path: str, data: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    if not settings.stripe_secret_key:
        raise HTTPException(status_code=503, detail="Stripe is not configured on this server.")
    url = f"https://api.stripe.com/v1{path}"
    body = urllib.parse.urlencode(data or {}).encode("utf-8") if data else None
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {settings.stripe_secret_key}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        logger.warning("Stripe API error %s: %s", exc.code, err_body[:400])
        raise HTTPException(status_code=502, detail="Payment provider error") from exc


@router.get("/config")
def billing_config():
    price_usd = settings.paywall_price_cents / 100
    billing_type = settings.paywall_billing_type
    if billing_type == "subscription":
        price_label = f"${price_usd:.2f}/mo"
    else:
        price_label = f"${price_usd:.2f}"
    return {
        "enabled": settings.paywall_enabled,
        "price_usd": price_usd,
        "price_label": price_label,
        "billing_type": billing_type,
        "stripe_configured": bool(settings.stripe_secret_key),
        "dev_unlock_available": settings.debug and not settings.stripe_secret_key,
        "revenuecat_entitlement_id": settings.revenuecat_entitlement_id,
        "revenuecat_configured": bool(settings.revenuecat_secret_api_key),
        "revenuecat_webhook_configured": bool(settings.revenuecat_webhook_secret),
        "subscription_required": settings.revenuecat_subscription_required,
        "auth_required": settings.supabase_auth_required,
    }


@router.get("/subscription")
def subscription_status(request: Request):
    """Check RevenueCat entitlement for the signed-in Supabase user."""
    user_id = getattr(request.state, "user_id", None)
    if not user_id:
        raise HTTPException(status_code=401, detail="Authentication required")
    if not settings.revenuecat_secret_api_key:
        return {
            "active": False,
            "configured": False,
            "entitlement_id": settings.revenuecat_entitlement_id,
            "user_id": user_id,
        }
    active = has_active_entitlement(str(user_id))
    return {
        "active": active,
        "configured": True,
        "entitlement_id": settings.revenuecat_entitlement_id,
        "user_id": user_id,
    }


@router.post("/checkout")
def create_checkout_session():
    if not settings.paywall_enabled:
        return {"url": None, "skipped": True}

    if not settings.stripe_secret_key:
        if settings.debug:
            return {"url": None, "dev_unlock": True}
        raise HTTPException(status_code=503, detail="Payments are not configured.")

    success = (
        f"{settings.frontend_url.rstrip('/')}/?billing=success"
        "&session_id={CHECKOUT_SESSION_ID}"
    )
    cancel = f"{settings.frontend_url.rstrip('/')}/?billing=cancel"

    payload = {
        "mode": "payment",
        "success_url": success,
        "cancel_url": cancel,
        "line_items[0][quantity]": "1",
        "line_items[0][price_data][currency]": "usd",
        "line_items[0][price_data][unit_amount]": str(settings.paywall_price_cents),
        "line_items[0][price_data][product_data][name]": "Vestir Pro",
        "line_items[0][price_data][product_data][description]": (
            "Monthly access: unlimited garment capture, AI tagging, and Finish My Fit"
        ),
    }

    session = _stripe_request("POST", "/checkout/sessions", payload)
    url = session.get("url")
    if not url:
        raise HTTPException(status_code=502, detail="Could not create checkout session")
    return {"url": url, "session_id": session.get("id")}


@router.get("/verify")
def verify_checkout_session(session_id: str = Query(..., min_length=8)):
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id required")

    if not settings.stripe_secret_key:
        if settings.debug and session_id.startswith("dev_"):
            return {"unlocked": True, "session_id": session_id, "source": "dev"}
        raise HTTPException(status_code=503, detail="Stripe is not configured.")

    session = _stripe_request("GET", f"/checkout/sessions/{urllib.parse.quote(session_id)}")
    paid = session.get("payment_status") == "paid"
    return {
        "unlocked": paid,
        "session_id": session_id if paid else None,
        "source": "stripe",
    }


@router.post("/dev-unlock")
def dev_unlock():
    """Local-only unlock when Stripe keys are absent (DEBUG=true)."""
    if not settings.debug or settings.stripe_secret_key:
        raise HTTPException(status_code=403, detail="Dev unlock is not available.")
    import uuid

    session_id = f"dev_{uuid.uuid4().hex[:12]}"
    return {"unlocked": True, "session_id": session_id, "source": "dev"}
