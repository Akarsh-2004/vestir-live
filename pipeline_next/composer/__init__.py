"""Outfit Composer subsystem: normalizes RGBA wardrobe cutouts onto a fixed
1024x1024 canvas with category Y-anchors so they can be stacked client-side
without per-item geometry tweaks.
"""
from pipeline_next.composer.alignment import (
    CATEGORY_LAYOUT,
    align_to_canvas,
    align_item,
    realign_all,
    resolve_composer_category,
)

__all__ = [
    "CATEGORY_LAYOUT",
    "align_to_canvas",
    "align_item",
    "realign_all",
    "resolve_composer_category",
]
