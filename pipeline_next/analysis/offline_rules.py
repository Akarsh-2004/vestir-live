from __future__ import annotations

from typing import Any, Dict, List, Optional


class OfflineRuleEngine:
    """Minimal fallback used only when Gemini is unavailable."""

    @staticmethod
    def analyze_garment(
        *,
        layer_hint: Optional[str] = None,
        label_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        hint = (label_type or layer_hint or "").lower()

        garment_type = "top"
        subtype = "shirt"
        if hint in {"lower", "bottom", "bottom_garment"}:
            garment_type = "bottom"
            subtype = "pants"
        elif hint in {"shoes", "footwear", "left_shoe", "right_shoe"}:
            garment_type = "shoes"
            subtype = "shoes"
        elif hint in {"hat", "cap"}:
            garment_type = "accessory"
            subtype = "hat"
        elif hint in {"dress"}:
            garment_type = "dress"
            subtype = "dress"
        elif hint in {"outerwear", "jacket", "vest"}:
            garment_type = "outerwear"
            subtype = "jacket"

        return {
            "garment_type": garment_type,
            "fit": "regular",
            "material": "cotton",
            "pattern": "solid",
            "brand": None,
            "style": "casual",
            "season": "all-season",
            "occasion": "everyday",
            "colors": [],
            "color_harmony": "neutral",
            "tags": [subtype, garment_type, "offline-fallback"],
            "embedding_keywords": [garment_type, subtype, "casual", "wardrobe", "basic"],
            "construction": "woven",
            "subtype": subtype,
            "archetype": "minimalist",
            "layering_role": "standalone",
            "pairing_suggestions": [],
            "metadata_source": "offline",
        }


offline_rule_engine = OfflineRuleEngine()
