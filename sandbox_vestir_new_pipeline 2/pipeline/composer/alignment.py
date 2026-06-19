"""Canvas alignment for the Outfit Composer.

Every wardrobe item with an RGBA cutout is normalized onto a fixed
1024x1024 transparent canvas so the frontend can stack four PNGs of
identical size without any per-item geometry.

Each slot specifies which axis to anchor against (``height`` or ``width``)
plus a target px and a hard cap on the perpendicular axis. The mix is
deliberate:

* **Hat / top / bottom / shoes** anchor by *height* so each body section
  lands in a predictable vertical band.
* **Bottoms** also get a minimum visual width so trousers don't render as
  skinny slivers when Gemini returns a tall/narrow pants bbox.

Adjacent slots overlap by ~40-120px so the shirt hem covers the pant
waistband and the pant cuff covers the shoe tongue - matching a real
layered outfit silhouette.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from pipeline.config import settings

CANVAS_SIZE: int = 1024
ALPHA_THRESHOLD: int = 8
# Rows/cols must exceed this opaque fraction to count as garment (strips halo padding).
DENSITY_THRESHOLD: float = 0.07

# ---------------------------------------------------------------------------
# Top/shirt is the 1.0 reference — every other slot scales from it.
# ---------------------------------------------------------------------------

TOP_REF: Dict[str, int] = {
    "y": 155,
    "height": 285,
    "width_cap": 440,
}

# Height & width ratios relative to the top slot.
_SLOT_RATIOS: Dict[str, Dict[str, float]] = {
    "hat": {
        "height": 0.32,       # smaller headwear vs shirt
        "width_cap": 0.62,
    },
    "bottom": {
        "height": 2.05,       # max ~616px on canvas (waist y=408 → sole zone)
        "width_cap": 1.0,     # match top width cap — avoid squat/wide pants on canvas
        "min_width": 0.68,    # widen narrow pant crops (chefic min_width ~300px @ 440 top cap)
    },
    "shoes": {
        "height": 0.34,         # slightly smaller than before
        "width_cap": 0.72,
    },
}

# Vertical overlap (px) where adjacent slots meet the top anchor.
_WAIST_OVERLAP = 32   # top hem over pant waistband
_HAT_OVERLAP = 22     # hat brim into neckline
_CUFF_OVERLAP = 28    # pant cuff over shoe upper
_CANVAS_BOTTOM = 900  # sole line on the 1024 canvas


def _build_category_layout() -> Dict[str, Dict[str, Any]]:
    top_y = TOP_REF["y"]
    top_h = TOP_REF["height"]
    top_w_cap = TOP_REF["width_cap"]
    top_bottom = top_y + top_h

    hat_h = max(1, int(round(top_h * _SLOT_RATIOS["hat"]["height"])))
    hat_y = max(28, top_y + _HAT_OVERLAP - hat_h)

    bottom_h = max(1, int(round(top_h * _SLOT_RATIOS["bottom"]["height"])))
    bottom_y = top_bottom - _WAIST_OVERLAP
    # Never target taller than the canvas allows (shoes need the lower band).
    max_bottom_h = CANVAS_SIZE - bottom_y - 48
    bottom_h = min(bottom_h, max_bottom_h)
    bottom_bottom = bottom_y + bottom_h

    shoes_h = max(1, int(round(top_h * _SLOT_RATIOS["shoes"]["height"])))
    shoes_y_bottom = min(CANVAS_SIZE - 20, max(bottom_bottom - _CUFF_OVERLAP + shoes_h, _CANVAS_BOTTOM))

    return {
        "top": {
            "y": top_y,
            "y_mode": "top",
            "anchor": "height",
            "size": top_h,
            "cap": top_w_cap,
        },
        "hat": {
            "y": hat_y,
            "y_mode": "top",
            "anchor": "height",
            "size": hat_h,
            "cap": max(1, int(round(top_w_cap * _SLOT_RATIOS["hat"]["width_cap"]))),
        },
        "bottom": {
            "y": bottom_y,
            "y_mode": "top",
            "anchor": "height",
            "size": bottom_h,
            "cap": max(1, int(round(top_w_cap * _SLOT_RATIOS["bottom"]["width_cap"]))),
            "min_width": max(1, int(round(top_w_cap * _SLOT_RATIOS["bottom"]["min_width"]))),
            "height_priority": True,
        },
        "shoes": {
            "y_bottom": shoes_y_bottom,
            "y_mode": "bottom",
            "anchor": "height",
            "size": shoes_h,
            "cap": max(1, int(round(top_w_cap * _SLOT_RATIOS["shoes"]["width_cap"]))),
        },
    }


CATEGORY_LAYOUT: Dict[str, Dict[str, Any]] = _build_category_layout()

# Subtype hints used to promote 'accessory' items into the hat slot.
HAT_SUBTYPE_KEYWORDS = ("cap", "hat", "beanie", "headwear", "bucket")


def _aligned_dir() -> Path:
    target = settings.storage_dir / "aligned"
    target.mkdir(parents=True, exist_ok=True)
    return target


def aligned_path_for(item_id: str) -> Path:
    """Absolute filesystem path for an item's aligned PNG."""
    return _aligned_dir() / f"{item_id}.png"


def aligned_relative_path(item_id: str) -> str:
    """Web path served by ``/data/storage`` static mount (always under storage_dir)."""
    return f"data/storage/aligned/{item_id}.png"


def resolve_composer_category(garment_type: Optional[str], subtype: Optional[str]) -> Optional[str]:
    """Map a wardrobe item's taxonomy to one of the 4 composer categories.

    Returns None if the item does not belong in any composer slider
    (e.g. bags, wrist accessories).
    """
    gt = (garment_type or "").lower().strip()
    st = (subtype or "").lower().strip()

    if gt == "top":
        return "top"
    if gt == "outerwear":
        # Outerwear shares the top slot so it still surfaces in the composer.
        return "top"
    if gt == "bottom":
        return "bottom"
    if gt == "shoes":
        return "shoes"
    if gt in ("hat", "headwear"):
        return "hat"
    if gt == "accessory" and any(k in st for k in HAT_SUBTYPE_KEYWORDS):
        return "hat"
    return None


def _alpha_bbox(rgba: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Tight bounding box of non-transparent pixels. (left, top, right, bottom)."""
    if rgba.ndim != 3 or rgba.shape[2] < 4:
        return None
    alpha = rgba[:, :, 3]
    mask = alpha > ALPHA_THRESHOLD
    if not mask.any():
        return None
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def _bridge_bottom_legs(mask: np.ndarray) -> np.ndarray:
    """Merge left/right leg islands and fill the crotch gap on pant cutouts."""
    if not np.any(mask > 0):
        return mask
    bridged = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 21)),
    )
    h, w = bridged.shape
    hole_pad = np.zeros((h + 2, w + 2), np.uint8)
    hole_pad[1:-1, 1:-1] = bridged
    flood = hole_pad.copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    enclosed = (flood[1:-1, 1:-1] == 0) & (bridged == 0)
    return (bridged | enclosed.astype(np.uint8)).astype(np.uint8)


def _trim_alpha_components(rgba: np.ndarray, category: str) -> np.ndarray:
    """Drop stray alpha islands before bbox-based composer scaling."""
    if rgba.ndim != 3 or rgba.shape[2] < 4:
        return rgba

    alpha = rgba[:, :, 3]
    mask = (alpha > ALPHA_THRESHOLD).astype(np.uint8)
    if not np.any(mask > 0):
        return rgba

    if category == "bottom":
        mask = _bridge_bottom_legs(mask)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 2:
        trimmed = rgba.copy()
        trimmed[:, :, 3] = np.where(mask > 0, alpha, 0).astype(np.uint8)
        return trimmed

    total_area = int(np.sum(mask > 0))
    min_area = max(20, int(total_area * 0.025))
    # Bottoms: keep every significant blob (both legs); do not keep only the largest island.
    if category == "bottom":
        keep_mask = np.zeros_like(mask)
        for label_idx in range(1, num_labels):
            if int(stats[label_idx, cv2.CC_STAT_AREA]) >= min_area:
                keep_mask[labels == label_idx] = 1
        keep_mask = _bridge_bottom_legs(keep_mask)
    else:
        max_components = 2 if category == "shoes" else 1
        components = []
        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area >= min_area:
                components.append((area, label_idx))
        if not components:
            return rgba
        components.sort(reverse=True)
        keep = components[:max_components]
        keep_mask = np.zeros_like(mask)
        for _, label_idx in keep:
            keep_mask[labels == label_idx] = 1

    trimmed = rgba.copy()
    trimmed[:, :, 3] = np.where(keep_mask > 0, alpha, 0).astype(np.uint8)
    return trimmed


def _alpha_fill_ratio(rgba: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    left, top, right, bottom = bbox
    alpha = rgba[top:bottom, left:right, 3] > ALPHA_THRESHOLD
    area = max(1, (right - left) * (bottom - top))
    return float(np.sum(alpha) / area)


def _density_content_bbox(
    rgba: np.ndarray,
    bbox: Tuple[int, int, int, int],
    *,
    density: float = DENSITY_THRESHOLD,
) -> Tuple[int, int, int, int]:
    """Tighter crop than alpha bbox — removes sparse transparent halo rows/cols.

    Gemini cutouts often include faint alpha fringes or vertically-centred
    garments with empty neck / sole padding inside the tight bbox. Density
    trimming keeps only rows/cols that actually carry fabric pixels.
    """
    left, top, right, bottom = bbox
    patch = rgba[top:bottom, left:right, 3]
    mask = patch > ALPHA_THRESHOLD
    if not mask.any():
        return bbox

    row_density = mask.mean(axis=1)
    col_density = mask.mean(axis=0)
    rows = np.where(row_density >= density)[0]
    cols = np.where(col_density >= density)[0]
    if rows.size == 0 or cols.size == 0:
        return bbox

    return (
        left + int(cols[0]),
        top + int(rows[0]),
        left + int(cols[-1]) + 1,
        top + int(rows[-1]) + 1,
    )


def _solve_scale(src_w: int, src_h: int, anchor: str, size: int, cap: int) -> float:
    """Compute the uniform scale that puts the source bbox in its slot.

    Scales the source so the anchored axis hits ``size`` px, then clamps if
    the perpendicular axis would exceed ``cap`` px.
    """
    if src_w <= 0 or src_h <= 0:
        return 1.0
    if anchor == "width":
        scale = size / float(src_w)
        if src_h * scale > cap:
            scale = cap / float(src_h)
    else:  # default: anchor by height
        scale = size / float(src_h)
        if src_w * scale > cap:
            scale = cap / float(src_w)
    return scale


def _scale_bottom_garment(
    cropped: Image.Image,
    *,
    target_size: int,
    width_cap: int,
    min_width: int,
    source_aspect: float,
    source_fill_ratio: float,
) -> Image.Image:
    """Scale pants by leg height only — never shrink height because the crop is narrow."""
    src_w, src_h = cropped.size
    if src_h <= 0 or src_w <= 0:
        return cropped

    scale = target_size / float(src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    # Wide pants: clamp width only; never reduce height (narrow crops need full leg length).
    if new_w > width_cap:
        new_w = width_cap

    if (
        min_width
        and new_w < min_width
        and source_aspect >= 0.18
        and source_fill_ratio >= 0.12
    ):
        bump = min(min_width / float(new_w), 1.08)
        new_w = max(1, int(round(new_w * bump)))
        new_h = max(1, int(round(new_h * bump)))

    return cropped.resize((new_w, new_h), Image.LANCZOS)


def _paste_bottom_waist_anchored(canvas: Image.Image, resized: Image.Image, *, slot_y: int) -> None:
    """Anchor the pant waistband to the composer slot; extend hem toward shoes when legs are tall."""
    new_w, new_h = resized.size
    arr_r = np.array(resized)
    opaque = _alpha_bbox(arr_r)
    if opaque is None:
        opaque_top, opaque_bottom = 0, new_h
    else:
        opaque_top, opaque_bottom = opaque[1], opaque[3]

    opaque_h = max(1, opaque_bottom - opaque_top)
    leg_ratio = opaque_h / float(new_h)

    # Waist sits under the shirt hem (slot_y is precomputed in CATEGORY_LAYOUT).
    paste_y = int(slot_y) - opaque_top

    # Pull hem toward shoes for most full-length pants (not only very tall leg ratios).
    if leg_ratio >= 0.28:
        shoes = CATEGORY_LAYOUT["shoes"]
        shoes_top = int(shoes["y_bottom"]) - int(shoes["size"])
        hem_y = shoes_top + _CUFF_OVERLAP
        hem_paste_y = hem_y - opaque_bottom
        paste_y = max(paste_y, hem_paste_y)

    paste_y = max(0, min(paste_y, CANVAS_SIZE - new_h))
    paste_x = max(0, (CANVAS_SIZE - new_w) // 2)
    canvas.alpha_composite(resized, (paste_x, paste_y))


def align_to_canvas(rgba_source: Path, category: str, item_id: str) -> Path:
    """Crop the source RGBA cutout to its alpha bbox, resize it according to
    the category's anchor axis, and paste it centered on a 1024x1024
    transparent canvas at the category Y anchor.

    Returns the absolute path to the saved aligned PNG.
    """
    if category not in CATEGORY_LAYOUT:
        raise ValueError(f"Unknown composer category: {category!r}")

    layout = CATEGORY_LAYOUT[category]
    anchor = str(layout["anchor"])
    target_size = int(layout["size"])
    cap = int(layout["cap"])
    min_width = int(layout.get("min_width", 0))

    rgba_source = Path(rgba_source)
    if not rgba_source.exists():
        raise FileNotFoundError(rgba_source)

    src = Image.open(rgba_source).convert("RGBA")
    arr = _trim_alpha_components(np.array(src), category)
    src = Image.fromarray(arr, mode="RGBA")
    bbox = _alpha_bbox(arr)
    if bbox is None:
        # Nothing visible; fall back to the whole image bounds.
        bbox = (0, 0, src.width, src.height)

    # Density trim removes sparse leg rows on jeans (gap between legs) → waistband-only strip.
    if category != "bottom":
        density = float(layout.get("density", DENSITY_THRESHOLD))
        if category == "shoes":
            density = max(density, 0.10)
        bbox = _density_content_bbox(arr, bbox, density=density)

    left, top, right, bottom = bbox
    cropped = src.crop((left, top, right, bottom))

    src_w, src_h = cropped.size
    source_fill_ratio = _alpha_fill_ratio(arr, bbox)
    source_aspect = src_w / float(src_h) if src_h else 1.0

    canvas = Image.new("RGBA", (CANVAS_SIZE, CANVAS_SIZE), (0, 0, 0, 0))

    if category == "bottom":
        resized = _scale_bottom_garment(
            cropped,
            target_size=target_size,
            width_cap=cap,
            min_width=min_width,
            source_aspect=source_aspect,
            source_fill_ratio=source_fill_ratio,
        )
        _paste_bottom_waist_anchored(canvas, resized, slot_y=int(layout.get("y", 0)))
    else:
        scale = _solve_scale(src_w, src_h, anchor, target_size, cap)

        if layout.get("height_priority") and anchor == "height":
            height_scale = target_size / float(src_h) if src_h else 1.0
            if height_scale >= scale:
                scale = height_scale

        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))

        if min_width and new_w < min_width and source_aspect >= 0.18 and source_fill_ratio >= 0.12:
            bump = min(min_width / float(new_w), 1.08)
            new_w = max(1, int(round(new_w * bump)))
            new_h = max(1, int(round(new_h * bump)))

        resized = cropped.resize((new_w, new_h), Image.LANCZOS)
        paste_x = (CANVAS_SIZE - new_w) // 2
        y_mode = str(layout.get("y_mode", "top"))
        if y_mode == "bottom":
            target_bottom = int(layout.get("y_bottom", CANVAS_SIZE - 35))
            paste_y = max(0, min(CANVAS_SIZE - new_h, target_bottom - new_h))
        else:
            paste_y = int(layout.get("y", 0))
        canvas.alpha_composite(resized, (paste_x, paste_y))

    out_path = aligned_path_for(item_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def align_item(item: Dict[str, object]) -> Optional[Tuple[Path, str]]:
    """Convenience helper that pulls source path + category out of a wardrobe
    item record and runs alignment. Returns (aligned_abs_path, category) or
    None if the item is not composable.
    """
    item_id = str(item.get("id") or "")
    if not item_id:
        return None

    category = resolve_composer_category(
        item.get("garment_type") if isinstance(item.get("garment_type"), str) else None,
        item.get("subtype") if isinstance(item.get("subtype"), str) else None,
    )
    if category is None:
        return None

    image_rel = item.get("image_path")
    if not isinstance(image_rel, str) or not image_rel:
        return None

    src_path = settings.resolve_data_path(image_rel)
    if not src_path.exists():
        return None

    aligned_abs = align_to_canvas(src_path, category, item_id)
    return aligned_abs, category


def realign_all() -> Dict[str, object]:
    """Regenerate aligned PNGs for every composable item in the DB.

    Returns a summary dict with counts and any per-item errors.
    Lazy-imported storage helpers avoid a circular import at module load.
    """
    from pipeline.database.storage import (
        get_all_wardrobe_items,
        update_wardrobe_item_alignment,
    )

    items = get_all_wardrobe_items()
    aligned = 0
    skipped = 0
    errors: List[Dict[str, str]] = []

    for item in items:
        try:
            result = align_item(item)
            if result is None:
                skipped += 1
                continue
            aligned_abs, category = result
            rel = aligned_relative_path(str(item["id"]))
            update_wardrobe_item_alignment(str(item["id"]), rel, category)
            aligned += 1
        except Exception as exc:  # noqa: BLE001 - report and continue
            errors.append({"id": str(item.get("id", "?")), "error": str(exc)})

    return {
        "total": len(items),
        "aligned": aligned,
        "skipped_not_composable": skipped,
        "errors": errors,
    }
