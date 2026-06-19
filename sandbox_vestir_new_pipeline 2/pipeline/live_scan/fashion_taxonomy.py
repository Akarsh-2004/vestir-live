"""Map Roboflow garment-classifier YOLO labels → Vestir taxonomy."""

from __future__ import annotations

import re
from typing import Tuple

# Base garment type (before _color/style suffix) → Vestir wardrobe category
_BASE_TO_CATEGORY: dict[str, str] = {
    "blouse": "top",
    "cardigan": "outerwear",
    "denim-pants": "bottom",
    "hoodie": "outerwear",
    "long-skirt": "bottom",
    "long-sleeves": "top",
    "midi-skirts": "bottom",
    "mini-skirts": "bottom",
    "one-piece": "dress",
    "pk-shirts": "top",
    "shirts": "top",
    "shirts-pastel": "top",
    "short-skirt": "bottom",
    "short-sleeves": "top",
    "shorts": "bottom",
    "slacks": "bottom",
    "sleeveless": "top",
    "slim-pants": "bottom",
    "straight-pants": "bottom",
    "sweatpants": "bottom",
    "sweatshirt": "top",
    "t-shirts": "top",
    "training-pants": "bottom",
}

# Friendly display names for UI / Gemini context
_BASE_DISPLAY: dict[str, str] = {
    "blouse": "blouse",
    "cardigan": "cardigan",
    "denim-pants": "jeans",
    "hoodie": "hoodie",
    "long-skirt": "long skirt",
    "long-sleeves": "long sleeve top",
    "midi-skirts": "midi skirt",
    "mini-skirts": "mini skirt",
    "one-piece": "dress",
    "pk-shirts": "polo shirt",
    "shirts": "shirt",
    "shirts-pastel": "shirt",
    "short-skirt": "short skirt",
    "short-sleeves": "short sleeve top",
    "shorts": "shorts",
    "slacks": "trousers",
    "sleeveless": "sleeveless top",
    "slim-pants": "slim pants",
    "straight-pants": "straight pants",
    "sweatpants": "sweatpants",
    "sweatshirt": "sweatshirt",
    "t-shirts": "t-shirt",
    "training-pants": "joggers",
}


def parse_roboflow_label(raw: str) -> Tuple[str, str, str]:
    """
    Parse Roboflow label like ``Hoodie_deep`` or ``T-shirts_black-white``.

    Returns (base_type, display_name, vestir_category).
    """
    name = (raw or "garment").strip()
    if not name or name == "-":
        return "garment", "garment", "top"

    lower = name.lower()
    # Strip color/style suffix: Type_color or Type_color-variant
    base_key = re.sub(
        r"_(?:black-white|deep|pastel|pastern|pattern|vivid)$",
        "",
        lower,
        flags=re.IGNORECASE,
    )
    base_key = base_key.replace("_", "-")

    category = _BASE_TO_CATEGORY.get(base_key, "top")
    display = _BASE_DISPLAY.get(base_key, base_key.replace("-", " "))
    return base_key, display, category
