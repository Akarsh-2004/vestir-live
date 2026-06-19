"""FastAPI dependencies for authenticated user context."""

from __future__ import annotations

from typing import Optional

from fastapi import HTTPException, Request


def optional_user_id(request: Request) -> Optional[str]:
    uid = getattr(request.state, "user_id", None)
    return str(uid) if uid else None


def require_user_id(request: Request) -> str:
    uid = optional_user_id(request)
    if not uid:
        raise HTTPException(status_code=401, detail="Authentication required")
    return uid


def assert_item_owner(item: dict, user_id: Optional[str]) -> None:
    if not user_id:
        return
    owner = item.get("user_id")
    if owner and owner != user_id:
        raise HTTPException(status_code=403, detail="Not allowed to access this item")
