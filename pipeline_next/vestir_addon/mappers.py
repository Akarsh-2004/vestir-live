from typing import Any, Dict, List, Optional

from pipeline_next.config import settings
from pipeline_next.vestir_addon.schemas import GarmentCard, PersonPolygon
from pipeline_next.vestir_addon.taxonomy import (
    INGEST_SKIP_LABELS,
    vestir_type_for_label,
)


def part_id_for(label: str, index: int) -> str:
    """Stable id per parse index — label may change after geometry/council."""
    _ = label
    return f"part_{index}"


def map_people_for_ui(people: List[Dict[str, Any]]) -> List[PersonPolygon]:
    return [
        PersonPolygon(
            id=i,
            confidence=float(p.get("confidence", 0.0)),
            box=list(p.get("box", [])),
            polygon=list(p.get("polygon", [])),
        )
        for i, p in enumerate(people)
    ]


def map_part_to_garment_card(part: Dict[str, Any], index: int) -> Optional[GarmentCard]:
    if not part.get("ingest", True):
        return None
    label = str(part.get("label", "garment"))
    if label in INGEST_SKIP_LABELS:
        return None
    rgba_path = part.get("rgba_crop_path")
    if not rgba_path:
        return None
    vestir_type = part.get("vestir_category") or vestir_type_for_label(label)
    # UI shows `garment_type` as the card title — use enriched display when available
    display_title = part.get("display_label") or vestir_type.replace("_", " ").title()
    preview_meta = part.get("preview_meta") or {}
    internal_conf = float(part.get("confidence", 0.5))
    confidence_label = str(preview_meta.get("confidence_label", "")).strip().lower() or None
    is_uncertain = bool(preview_meta.get("is_uncertain"))
    reasons = [str(r) for r in (preview_meta.get("reasons") or []) if r]
    selected_default = bool(part.get("selected", True))
    if is_uncertain or confidence_label == "low" or internal_conf < 0.45:
        selected_default = False
    return GarmentCard(
        part_id=part_id_for(label, index),
        label=label,
        garment_type=display_title,
        display_name=display_title,
        category=vestir_type,
        preview_url=rgba_path,
        internal_confidence=internal_conf,
        confidence_label=confidence_label,
        classification_reasons=reasons,
        selected=selected_default,
        pixel_area=part.get("pixel_area"),
    )


def map_parts_to_garment_cards(parts: List[Dict[str, Any]]) -> List[GarmentCard]:
    cards: List[GarmentCard] = []
    for idx, part in enumerate(parts):
        card = map_part_to_garment_card(part, idx)
        if card is not None:
            cards.append(card)
    return cards


def build_advanced_tags(fashion_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Gemini-derived tags stored separately from Vestir heuristic tags."""
    style = fashion_meta.get("style")
    archetype = fashion_meta.get("archetype")
    aesthetic: List[str] = []
    for val in (style, archetype):
        if val and str(val) not in aesthetic:
            aesthetic.append(str(val))
    occasion = fashion_meta.get("occasion")
    season = fashion_meta.get("season")
    return {
        "aesthetic_tags": aesthetic,
        "occasion_tags": [occasion] if occasion else [],
        "seasonality": season,
        "formality": fashion_meta.get("layering_role"),
        "silhouette": fashion_meta.get("fit"),
        "pairing_suggestions": fashion_meta.get("pairing_suggestions", []),
        "vibe_tags": aesthetic[:3],
        "confidence_score": 0.85 if fashion_meta.get("brand") else 0.6,
        "gemini_model": settings.gemini_text_model,
        "subtype": fashion_meta.get("subtype"),
        "material": fashion_meta.get("material"),
        "construction": fashion_meta.get("construction"),
        "pattern": fashion_meta.get("pattern"),
    }
