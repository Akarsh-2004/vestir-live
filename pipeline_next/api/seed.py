from __future__ import annotations
import os
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import Response

from pipeline_next.config import settings
from pipeline_next.database.storage import (
    get_all_wardrobe_items,
    insert_wardrobe_item,
    delete_items_by_scene_type,
)
from pipeline_next.services.seed_data import SEED_ITEMS, SEED_OUTFITS
from pipeline_next.services.placeholder_generator import generate_placeholder
from pipeline_next.composer.gemini_image import generate_apparel, key_out_background, ensure_garment_cutout, GeminiImageError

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
    
    # Resolve relative to storage dir, then base_dir
    full = settings.storage_dir / rel
    if not full.parent.exists():
        full.parent.mkdir(parents=True, exist_ok=True)
    
    if full.exists():
        return rel
    
    # Try Gemini generate_apparel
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


@router.post("/generate-test-garments")
async def generate_test_garments():
    """Generate a set of random test garments (hat, top, bottom) via Gemini text-to-image.
    
    Creates 2 tops, 2 bottoms, 1 hat, 1 pair of shoes with varied styles/colors.
    Each garment is saved to the wardrobe with aligned cutouts for the composer.
    """
    from pipeline_next.database.storage import get_all_wardrobe_items, insert_wardrobe_item, update_wardrobe_item_alignment
    from pipeline_next.composer.alignment import align_item
    from pipeline_next.services.vector_store import vector_store
    from pipeline_next.analysis.siglip_tagger import siglip_tagger
    from pipeline_next.analysis.oklch_scorer import extract_dominant_colors
    import io
    from PIL import Image
    import numpy as np

    TEST_GARMENTS = [
        {"id": "test_hat_01", "garment_type": "accessory", "subtype": "cap", "brand": "Sport", "style": "streetwear",
         "material": "cotton", "pattern": "solid", "colors": [{"rgb": [30, 40, 80], "weight": 1.0}],
         "prompt": "A navy blue baseball cap, front-facing, centered on white background, 1024x1024."},
        {"id": "test_top_01", "garment_type": "top", "subtype": "hoodie", "brand": "Urban", "style": "streetwear",
         "material": "fleece", "pattern": "solid", "colors": [{"rgb": [80, 80, 80], "weight": 1.0}],
         "prompt": "A charcoal grey hoodie, front-facing, centered on white background, full torso from hood to hem, 1024x1024."},
        {"id": "test_top_02", "garment_type": "top", "subtype": "t-shirt", "brand": "Basic", "style": "casual",
         "material": "cotton", "pattern": "solid", "colors": [{"rgb": [220, 220, 220], "weight": 1.0}],
         "prompt": "A white t-shirt, front-facing, centered on white background, crew neck to hem, 1024x1024."},
        {"id": "test_bottom_01", "garment_type": "bottom", "subtype": "jeans", "brand": "Denim Co", "style": "casual",
         "material": "denim", "pattern": "solid", "colors": [{"rgb": [40, 60, 120], "weight": 1.0}],
         "prompt": "Blue denim jeans, front-facing, centered on white background, waistband to cuffs, 1024x1024."},
        {"id": "test_bottom_02", "garment_type": "bottom", "subtype": "shorts", "brand": "Summer", "style": "casual",
         "material": "cotton", "pattern": "solid", "colors": [{"rgb": [50, 80, 60], "weight": 1.0}],
         "prompt": "Olive green cargo shorts, front-facing, centered on white background, waistband to hem, 1024x1024."},
        {"id": "test_shoes_01", "garment_type": "shoes", "subtype": "sneakers", "brand": "Active", "style": "casual",
         "material": "leather", "pattern": "solid", "colors": [{"rgb": [255, 255, 255], "weight": 0.7}, {"rgb": [0, 0, 0], "weight": 0.3}],
         "prompt": "White sneakers with black accents, side-by-side pair, centered on white background, 1024x1024."},
    ]

    results = []
    existing = get_all_wardrobe_items()
    existing_ids = {item.get("id") for item in existing}

    crops_dir = settings.storage_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    for garment in TEST_GARMENTS:
        gid = garment["id"]
        if gid in existing_ids:
            results.append({"id": gid, "status": "skipped (already exists)"})
            continue

        try:
            result = generate_apparel(garment["prompt"], cache_key_suffix=gid)
            rgba = key_out_background(result.png_bytes)
            ensure_garment_cutout(rgba)

            # Save as crop
            crop_path = crops_dir / f"{gid}.png"
            crop_path.write_bytes(rgba)

            # Load as numpy for analysis
            pil_img = Image.open(io.BytesIO(rgba)).convert("RGBA")
            rgba_np = np.array(pil_img)

            colors = extract_dominant_colors(rgba_np, num_colors=3)
            tags, embedding = siglip_tagger.extract_visual_features(rgba_np)

            item_data = {
                "id": gid,
                "colors": colors or garment["colors"],
                "tags": list(set(tags + [garment["subtype"], garment["material"]])),
                "image_path": str(crop_path.relative_to(settings.base_dir)).replace("\\", "/"),
                "scene_type": "seed",
                "garment_type": garment["garment_type"],
                "fit": "regular",
                "material": garment["material"],
                "construction": "woven",
                "pattern": garment["pattern"],
                "subtype": garment["subtype"],
                "brand": garment["brand"],
                "style": garment["style"],
                "occasion": "daily",
                "season": "all-season",
                "archetype": "minimalist",
                "layering_role": "standalone",
                "pairing_suggestions": ["Pair with neutral basics", "Great for daily wear"],
            }

            insert_wardrobe_item(gid, item_data)
            vector_store.add_item(gid, embedding)

            # Run alignment for composer
            try:
                align_result = align_item(item_data)
                if align_result:
                    aligned_abs, composer_cat = align_result
                    rel_path = str(aligned_abs.relative_to(settings.base_dir)).replace("\\", "/")
                    update_wardrobe_item_alignment(gid, rel_path, composer_cat)
            except Exception as align_err:
                print(f"[seed] Alignment skipped for {gid}: {align_err}")

            results.append({"id": gid, "status": "created"})

        except GeminiImageError as e:
            results.append({"id": gid, "status": f"Gemini generation failed: {e}"})
        except Exception as e:
            results.append({"id": gid, "status": f"Error: {e}"})

    return {"results": results, "total": len(results), "created": sum(1 for r in results if r["status"] == "created")}


@router.get("/placeholder")
async def get_placeholder(color: str = "cccccc", size: int = 512):
    png = generate_placeholder(color, size=size)
    return Response(content=png, media_type="image/png")
