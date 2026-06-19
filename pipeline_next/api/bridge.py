"""Bridge API – cross-origin import of garment images into the Vestir composer.

Mirrors ``finish_my_fit_final/.../pipeline/api/bridge.py`` but uses the
``pipeline_next.*`` namespace so it runs inside the main Vestir backend.

Endpoints
---------
POST /api/bridge/import-item
    Download a garment image by URL, insert it as a wardrobe item, and run
    canvas alignment.  Idempotent (same URL → same gem_ ID).

POST /api/bridge/seed-from-vestir
    Bulk-import PNGs from a local directory (e.g. gemini_cache) as seed items.
"""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from pipeline_next.composer.alignment import (
    resolve_composer_category,
)
from pipeline_next.config import settings
from pipeline_next.database.storage import (
    get_wardrobe_item,
    insert_wardrobe_item,
)

router = APIRouter(prefix="/api/bridge", tags=["Bridge"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gem_id_from_source(source: str) -> str:
    digest = hashlib.sha256(source.encode()).hexdigest()[:8]
    return f"gem_{digest}"


def _crops_dir() -> Path:
    d = settings.storage_dir / "crops"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _crops_relative(item_id: str) -> str:
    abs_path = _crops_dir() / f"{item_id}.png"
    try:
        return str(abs_path.relative_to(settings.base_dir)).replace("\\", "/")
    except ValueError:
        return str(abs_path).replace("\\", "/")


def _download_image(url: str, dest: Path) -> None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Vestir-Bridge/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dest.write_bytes(resp.read())
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not fetch image: {exc}",
        )


def _import_png(src: Path, item_id: str, item_data: Dict[str, Any]) -> Dict[str, Any]:
    dest = _crops_dir() / f"{item_id}.png"
    if not dest.exists():
        shutil.copy2(src, dest)
    item_data["image_path"] = _crops_relative(item_id)
    insert_wardrobe_item(item_id, item_data)
    saved = get_wardrobe_item(item_id)
    return {
        "fmf_item_id": item_id,
        "aligned_url": saved.get("aligned_image_path") if saved else None,
        "category": saved.get("composer_category") if saved else item_data.get("composer_category"),
    }


# ---------------------------------------------------------------------------
# /import-item
# ---------------------------------------------------------------------------

class ImportItemRequest(BaseModel):
    vestir_image_url: str
    garment_type: Optional[str] = None
    composer_category: Optional[str] = None
    subtype: Optional[str] = None
    brand: Optional[str] = None
    material: Optional[str] = None
    style: Optional[str] = None
    pattern: Optional[str] = None
    fit: Optional[str] = None
    occasion: Optional[str] = None
    season: Optional[str] = None
    colors: Optional[List[Dict[str, Any]]] = None
    tags: Optional[List[str]] = None


@router.post("/import-item")
def import_item(req: ImportItemRequest) -> Dict[str, Any]:
    item_id = _gem_id_from_source(req.vestir_image_url)
    existing = get_wardrobe_item(item_id)
    if existing and existing.get("image_path"):
        return {
            "fmf_item_id": item_id,
            "already_existed": True,
            "aligned_url": existing.get("aligned_image_path"),
            "category": existing.get("composer_category"),
        }

    dest = _crops_dir() / f"{item_id}.png"
    if not dest.exists():
        _download_image(req.vestir_image_url, dest)

    garment_type = req.garment_type or "top"
    category = (
        req.composer_category
        or resolve_composer_category(garment_type, req.subtype)
        or "top"
    )

    item_data: Dict[str, Any] = {
        "garment_type": garment_type,
        "composer_category": category,
        "subtype": req.subtype,
        "brand": req.brand,
        "material": req.material,
        "style": req.style,
        "pattern": req.pattern,
        "fit": req.fit,
        "occasion": req.occasion,
        "season": req.season,
        "colors": req.colors or [],
        "tags": req.tags or [],
        "scene_type": "bridge_import",
    }

    result = _import_png(dest, item_id, item_data)
    result["already_existed"] = False
    return result


# ---------------------------------------------------------------------------
# /seed-from-vestir
# ---------------------------------------------------------------------------

class SeedFromVestirRequest(BaseModel):
    directory_path: str
    default_garment_type: Optional[str] = "top"
    limit: Optional[int] = 50


class SeedGeminiCacheRequest(BaseModel):
    directory_path: Optional[str] = None
    limit: Optional[int] = 200


@router.post("/seed-from-vestir")
def seed_from_vestir(req: SeedFromVestirRequest) -> Dict[str, Any]:
    src_dir = Path(req.directory_path)
    if not src_dir.is_absolute():
        src_dir = Path.cwd() / req.directory_path
    if not src_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {req.directory_path!r}")

    limit = max(1, min(req.limit or 50, 200))
    png_files = sorted(src_dir.glob("*.png"))[:limit]
    if not png_files:
        return {"seeded": [], "count": 0, "message": "No PNG files found."}

    garment_type = req.default_garment_type or "top"
    category = resolve_composer_category(garment_type, None) or "top"
    seeded: List[Dict[str, Any]] = []

    for png in png_files:
        item_id = _gem_id_from_source(str(png.resolve()))
        existing = get_wardrobe_item(item_id)
        if existing and existing.get("image_path"):
            seeded.append({"fmf_item_id": item_id, "file": png.name, "status": "already_existed"})
            continue
        item_data: Dict[str, Any] = {
            "garment_type": garment_type,
            "composer_category": category,
            "colors": [],
            "tags": [png.stem],
            "scene_type": "seed",
        }
        try:
            result = _import_png(png, item_id, item_data)
            seeded.append({"fmf_item_id": item_id, "file": png.name, "status": "imported", **result})
        except Exception as exc:
            seeded.append({"fmf_item_id": item_id, "file": png.name, "status": f"error: {exc}"})

    imported_count = sum(1 for s in seeded if s["status"] == "imported")
    return {"seeded": seeded, "count": imported_count}


@router.post("/seed-gemini-cache")
def seed_gemini_cache(req: SeedGeminiCacheRequest | None = None) -> Dict[str, Any]:
    from pipeline_next.services.gemini_cache_closet import gemini_cache_dir, import_gemini_cache_closet

    req = req or SeedGeminiCacheRequest()
    cache_dir = Path(req.directory_path) if req.directory_path else gemini_cache_dir()
    if req.directory_path and not cache_dir.is_absolute():
        cache_dir = Path.cwd() / req.directory_path
    return import_gemini_cache_closet(cache_dir=cache_dir, limit=req.limit or 200)
