"""Import existing gemini_cache PNGs into the wardrobe — no image generation."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any, Dict, List

from pipeline.config import settings
from pipeline.database.storage import get_wardrobe_item, insert_wardrobe_item

_SUBTYPE_BY_SLOT = {
    "top": "top",
    "bottom": "trousers",
    "shoes": "sneakers",
    "hat": "cap",
}


def gemini_cache_dirs() -> List[Path]:
    """Prefer sandbox-local cache, then shared monorepo storage."""
    local = settings._local_storage_dir / "gemini_cache"
    shared = settings.storage_dir / "gemini_cache"
    dirs: List[Path] = []
    if local.is_dir():
        dirs.append(local)
    if shared.is_dir() and shared not in dirs:
        dirs.append(shared)
    return dirs or [settings.storage_dir / "gemini_cache"]


def gemini_cache_dir() -> Path:
    dirs = gemini_cache_dirs()
    return dirs[0]


def _item_id_for_png(png: Path) -> str:
    digest = hashlib.sha256(str(png.resolve()).encode()).hexdigest()[:8]
    return f"gem_{digest}"


def served_storage_dir() -> Path:
    """HTTP ``/data/storage`` mount — must match where runtime writes (``settings.storage_dir``)."""
    return settings.storage_dir


def _crops_dir() -> Path:
    d = served_storage_dir() / "crops"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _crops_relative(item_id: str) -> str:
    """Web-safe path served at /data/storage/crops/{id}.png (never absolute)."""
    return f"data/storage/crops/{item_id}.png"


def infer_slot_from_png(png_path: Path) -> str:
    """Guess composer slot from cutout silhouette (replaces round-robin assignment)."""
    try:
        import cv2
        import numpy as np

        buf = png_path.read_bytes()
        arr = np.frombuffer(buf, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is None:
            return "top"
        if img.ndim == 3 and img.shape[2] == 4:
            mask = img[:, :, 3] > 16
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            mask = gray < 250
        ys, xs = np.where(mask)
        if len(xs) < 40:
            return "top"
        h_img, w_img = img.shape[:2]
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bh = max(1, y1 - y0 + 1)
        bw = max(1, x1 - x0 + 1)
        aspect = bw / bh
        cy = ((y0 + y1) / 2) / max(h_img, 1)
        rel_h = bh / max(h_img, 1)

        if cy > 0.56 and aspect > 1.02 and rel_h < 0.48:
            return "shoes"
        if cy < 0.36 and rel_h < 0.26:
            return "hat"
        if rel_h > 0.38 and 0.34 < cy < 0.82 and aspect < 0.98:
            return "bottom"
        return "top"
    except Exception:
        return "top"


def reclassify_gemini_cache_slots() -> int:
    """Fix gemini_cache rows that were assigned the wrong slot (e.g. shoes labeled as hat)."""
    from pipeline.database.storage import (
        get_all_wardrobe_items,
        update_wardrobe_item_category,
    )

    fixed = 0
    for item in get_all_wardrobe_items():
        if item.get("scene_type") != "gemini_cache":
            continue
        item_id = str(item.get("id") or "")
        if not item_id:
            continue
        path = settings.resolve_data_path(item.get("image_path") or "")
        if not path.exists():
            continue
        slot = infer_slot_from_png(path)
        prev = (item.get("composer_category") or item.get("garment_type") or "").lower()
        if prev == slot:
            continue
        update_wardrobe_item_category(
            item_id,
            slot,
            slot,
            _SUBTYPE_BY_SLOT.get(slot, slot),
        )
        fixed += 1
    return fixed


def sync_gem_images_to_served_storage() -> int:
    """Copy gem_* crops from shared storage into the tree the HTTP static mount uses."""
    synced = 0
    local_crops = served_storage_dir() / "crops"
    local_crops.mkdir(parents=True, exist_ok=True)
    search_roots = [settings.storage_dir / "crops", settings._local_storage_dir / "crops"]
    seen: set[str] = set()
    for root in search_roots:
        if not root.is_dir():
            continue
        for png in root.glob("gem_*.png"):
            if png.name in seen:
                continue
            seen.add(png.name)
            dest = local_crops / png.name
            if dest.exists() and dest.stat().st_size == png.stat().st_size:
                continue
            shutil.copy2(png, dest)
            synced += 1
    return synced


def repair_wardrobe_image_paths() -> int:
    """Fix DB rows that stored absolute filesystem paths (breaks the frontend)."""
    from pipeline.database.storage import get_all_wardrobe_items, update_wardrobe_item_image_path

    fixed = 0
    for item in get_all_wardrobe_items():
        raw = item.get("image_path")
        if not isinstance(raw, str) or not raw.strip():
            continue
        if not Path(raw).is_absolute():
            continue
        name = Path(raw.replace("\\", "/")).name
        if not name.endswith(".png"):
            continue
        item_id = str(item.get("id") or Path(name).stem)
        canonical = _crops_relative(item_id)
        crop_file = _crops_dir() / f"{item_id}.png"
        if not crop_file.exists():
            resolved = settings.resolve_data_path(raw)
            if resolved.exists():
                shutil.copy2(resolved, crop_file)
            else:
                src = Path(raw)
                if src.exists():
                    shutil.copy2(src, crop_file)
        update_wardrobe_item_image_path(item_id, canonical)
        fixed += 1
    return fixed


def import_gemini_cache_closet(
    *,
    cache_dir: Path | None = None,
    limit: int = 200,
) -> Dict[str, Any]:
    """Copy gemini_cache PNGs into crops/ and register as wardrobe items."""
    if cache_dir is not None:
        search_dirs = [cache_dir]
    else:
        search_dirs = gemini_cache_dirs()

    png_files: List[Path] = []
    seen: set[str] = set()
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for png in sorted(directory.glob("*.png")):
            key = png.name.lower()
            if key in seen:
                continue
            seen.add(key)
            png_files.append(png)
            if len(png_files) >= max(1, min(limit, 200)):
                break
        if len(png_files) >= max(1, min(limit, 200)):
            break

    src_dir = cache_dir or (search_dirs[0] if search_dirs else settings.storage_dir / "gemini_cache")
    if not png_files:
        return {
            "imported": 0,
            "skipped": 0,
            "total_files": 0,
            "cache_dir": str(src_dir),
            "searched": [str(d) for d in search_dirs],
            "message": "No PNG files in gemini_cache",
        }

    imported = 0
    skipped = 0
    entries: List[Dict[str, Any]] = []

    for png in png_files:
        item_id = _item_id_for_png(png)
        slot = infer_slot_from_png(png)
        subtype = _SUBTYPE_BY_SLOT.get(slot, slot)

        existing = get_wardrobe_item(item_id)
        if existing and existing.get("image_path"):
            path = settings.resolve_data_path(existing.get("image_path") or "")
            src = path if path.exists() else png
            new_slot = infer_slot_from_png(src)
            if new_slot != (existing.get("composer_category") or existing.get("garment_type")):
                from pipeline.database.storage import update_wardrobe_item_category

                update_wardrobe_item_category(
                    item_id, new_slot, new_slot, _SUBTYPE_BY_SLOT.get(new_slot, new_slot)
                )
            skipped += 1
            entries.append({"item_id": item_id, "file": png.name, "slot": new_slot, "status": "exists"})
            continue

        dest = _crops_dir() / f"{item_id}.png"
        if not dest.exists():
            shutil.copy2(png, dest)

        stem = png.stem.replace("gen_", "")[:8]
        item_data: Dict[str, Any] = {
            "garment_type": slot,
            "composer_category": slot,
            "subtype": subtype,
            "brand": "Vestir",
            "style": "casual",
            "material": "cotton",
            "pattern": "solid",
            "colors": [],
            "tags": ["gemini_cache", stem, slot],
            "scene_type": "gemini_cache",
            "image_path": _crops_relative(item_id),
        }
        insert_wardrobe_item(item_id, item_data)
        imported += 1
        entries.append({"item_id": item_id, "file": png.name, "slot": slot, "status": "imported"})

    return {
        "imported": imported,
        "skipped": skipped,
        "total_files": len(png_files),
        "cache_dir": str(src_dir),
        "entries": entries,
    }
