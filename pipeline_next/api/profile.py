from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from pipeline_next.api.deps import require_user_id
from pipeline_next.services.user_profile import get_profile, upsert_profile, upload_profile_photo

router = APIRouter(prefix="/api/profile", tags=["Profile"])


class ProfileUpdate(BaseModel):
    display_name: Optional[str] = None
    height: Optional[str] = None
    weight: Optional[str] = None
    theme: Optional[str] = None
    measurements: Optional[list[dict[str, Any]]] = None
    wardrobes: Optional[list[dict[str, Any]]] = None


class WardrobesUpdate(BaseModel):
    wardrobes: list[dict[str, Any]] = Field(default_factory=list)


@router.get("")
def read_profile(request: Request):
    user_id = require_user_id(request)
    return get_profile(user_id)


@router.put("")
def write_profile(request: Request, body: ProfileUpdate):
    user_id = require_user_id(request)
    patch = body.model_dump(exclude_none=True)
    if not patch:
        return get_profile(user_id)
    try:
        return upsert_profile(user_id, patch)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Could not save profile") from exc


@router.put("/wardrobes")
def write_wardrobes(request: Request, body: WardrobesUpdate):
    user_id = require_user_id(request)
    try:
        return upsert_profile(user_id, {"wardrobes": body.wardrobes})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Could not save wardrobes") from exc


@router.post("/photo")
async def upload_photo(request: Request, file: UploadFile = File(...)):
    user_id = require_user_id(request)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload")
    content_type = file.content_type or "image/jpeg"
    try:
        return upload_profile_photo(user_id, data, content_type)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Profile photo upload failed") from exc
