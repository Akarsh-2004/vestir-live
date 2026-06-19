from __future__ import annotations
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import Response

from pipeline.config import settings
from pipeline.database.storage import (
    get_all_wardrobe_items,
    insert_wardrobe_item,
    delete_items_by_scene_type,
)
from pipeline.services.seed_data import SEED_ITEMS, SEED_OUTFITS
from pipeline.services.placeholder_generator import generate_placeholder
from pipeline.composer.gemini_image import generate_apparel, GeminiImageError

router = APIRouter(prefix="/api/seed", tags=["Seed Data"])

_SEED_COLORS: dict[str, str] = {
    "grey": "b4b4b4", "charcoal": "32323c", "light_blue": "dce6f0",
    "terracotta": "b47864", "striped": "f0f0f0", "dark_blue": "283250",
    "olive": "505546", "navy": "326482", "white": "f0f0f0",
    "black": "1e1e1e", "brown": "503228", "red": "b43c3c",
    "teal": "3c6478",
}

def _ensure_seed_image(item: dict) -> str:
    """Make sure the seed item's image exists on disk.
    
    If the static file is missing, generate one via Gemini (text-to-image).
    Falls back to a colored placeholder if Gemini is unavailable.
    """
    rel = item.get("image_path", "")
    if not rel:
        return rel
    
    full = settings.storage_dir / rel
    if not full.parent.exists():
        full.parent.mkdir(parents=True, exist_ok=True)
    
    if full.exists():
        return rel
    
    subtype = item.get("subtype", "garment")
    gtype = item.get("garment_type", "clothing")
    brand = item.get("brand", "")
    style = item.get("style", "casual")
    material = item.get("material", "cotton")
    pattern = item.get("pattern", "solid")
    colors = item.get("colors", [{"rgb": [180, 180, 180]}])
    primary_rgb = colors[0]["rgb"] if colors else [180, 180, 180]
    
    prompt = (
        f"A single {subtype} ({gtype}), {style} style, made of {material}, "
        f"with a {pattern} pattern. Brand: {brand}. "
        f"Dominant color RGB: ({primary_rgb[0]}, {primary_rgb[1]}, {primary_rgb[2]}). "
        f"Isolated fashion product on pure white background, front-facing, "
        f"well-lit studio lighting, no mannequin, no human, 1024x1024."
    )
    
    try:
        result = generate_apparel(prompt, cache_key_suffix=rel)
        full.write_bytes(result.png_bytes)
        print(f"[seed] Gemini generated {rel}")
        return rel
    except GeminiImageError:
        color_key = Path(rel).stem.split("_")[-1]
        hex_color = _SEED_COLORS.get(color_key, "cccccc")
        png = generate_placeholder(hex_color, size=512)
        full.write_bytes(png)
        print(f"[seed] Placeholder generated for {rel}")
        return rel


@router.post("/install")
async def install_seed_data(wipe: bool = False):
    if wipe:
        delete_items_by_scene_type("seed")
    created = 0
    existing = get_all_wardrobe_items()
    existing_ids = {item.get("id") for item in existing}
    for item in SEED_ITEMS:
        item_id = item["id"]
        if item_id not in existing_ids:
            _ensure_seed_image(item)
            insert_wardrobe_item(item_id, item)
            created += 1
    return {"status": "ok", "created": created, "total": len(SEED_ITEMS), "outfits": len(SEED_OUTFITS)}


@router.post("/uninstall")
async def uninstall_seed():
    deleted = delete_items_by_scene_type("seed")
    return {"status": "ok", "deleted": deleted}


@router.get("/outfits")
async def get_seed_outfits():
    return {"outfits": SEED_OUTFITS}


@router.get("/placeholder")
async def get_placeholder(color: str = "cccccc", size: int = 512):
    png = generate_placeholder(color, size=size)
    return Response(content=png, media_type="image/png")
