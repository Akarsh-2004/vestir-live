"""Focused checks for vestir-addon preview taxonomy behavior."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_next.vestir_addon.taxonomy import (
    _classify_preview,
    _council_confidence_label,
    _resolve_council_classification,
    _resolve_display_color,
    _subtype_council,
    correct_label_from_crop_geometry,
    reconcile_ingest_subtype,
    resolve_ingest_label,
)


def _assert(name: str, cond: bool) -> None:
    if not cond:
        raise AssertionError(name)


def run() -> None:
    # Wide navy lower-body should strongly prefer jeans over skirt.
    navy_bottom = _classify_preview(
        "bottom_garment",
        tags=["navy", "solid", "regular-fit"],
        aspect_ratio=0.66,
        parse_confidence=0.72,
        pixel_area=12000,
        parser_evidence=None,
    )
    _assert("navy_bottom subtype", navy_bottom.get("subtype") == "jeans")
    _assert("navy_bottom confidence capped", navy_bottom.get("confidence_label") == "medium")
    _assert("navy_bottom certainty", not navy_bottom.get("is_uncertain"))

    # Strong segformer evidence should control subtype decision.
    skirt_evidence = _classify_preview(
        "bottom_garment",
        tags=["black", "solid"],
        aspect_ratio=0.74,
        parse_confidence=0.86,
        pixel_area=13500,
        parser_evidence={"top_label": "skirt", "top_share": 0.79},
    )
    _assert("skirt evidence subtype", skirt_evidence.get("subtype") == "skirt")
    _assert("skirt evidence confidence capped", skirt_evidence.get("confidence_label") == "medium")

    # Patterned button-down must not become sweater at high confidence.
    patterned_top = _classify_preview(
        "top_garment",
        tags=["navy", "textured", "patterned", "regular-fit", "classic"],
        aspect_ratio=1.2,
        parse_confidence=0.88,
        pixel_area=16000,
    )
    _assert("patterned top is shirt", patterned_top.get("subtype") == "shirt")
    _assert("patterned top not high alone", patterned_top.get("confidence_label") != "high")

    # Low-confidence ambiguous lower-body should remain uncertain.
    uncertain_bottom = _classify_preview(
        "bottom_garment",
        tags=["grey", "solid"],
        aspect_ratio=0.88,
        parse_confidence=0.41,
        pixel_area=5000,
        parser_evidence=None,
    )
    _assert("uncertain bottom flagged", bool(uncertain_bottom.get("is_uncertain")))

    # Geometric fallback should not over-confidently label tall upper crops as sweaters.
    geometric_top = _classify_preview(
        "top_garment",
        tags=["grey", "textured", "tall", "slim-fit"],
        aspect_ratio=1.35,
        parse_confidence=1.0,
        pixel_area=20000,
        parser_used="geometric_fallback",
    )
    _assert("geometric top uncertain", bool(geometric_top.get("is_uncertain")))
    _assert("geometric top subtype", geometric_top.get("subtype") == "shirt")
    _assert("geometric top confidence low", geometric_top.get("confidence_label") == "low")

    # Jeans should not display as grey when navy/blue tags are present.
    _assert(
        "jeans color prefers navy",
        _resolve_display_color("grey", ["grey", "navy", "solid"], "bottom_garment", "jeans") == "navy",
    )
    _assert(
        "black stays black",
        _resolve_display_color("black", ["navy", "solid"], "top_garment", "sweater") == "black",
    )

    from pipeline_next.analysis.siglip_tagger import ColorNames

    _assert(
        "dark neutral reads black not navy",
        ColorNames.get_closest_name([38, 42, 48], oklch=(0.22, 0.03, 250.0)) == "black",
    )

    # Tall jeans mis-slotted in top_garment should correct to bottom/jeans.
    jeans_top_slot = _classify_preview(
        "top_garment",
        tags=["blue", "solid", "regular-fit"],
        aspect_ratio=1.55,
        parse_confidence=0.7,
        pixel_area=18000,
    )
    _assert("jeans top slot category", jeans_top_slot.get("council_category") == "bottom")
    _assert("jeans top slot subtype", jeans_top_slot.get("subtype") == "jeans")

    # Very wide crops (pants-like) may still relabel; wide sweaters must not.
    _assert(
        "very wide crop relabeled to bottom",
        correct_label_from_crop_geometry("top_garment", 0.5, parser_used="geometric_fallback")
        == "bottom_garment",
    )
    _assert(
        "wide sweater crop stays top",
        correct_label_from_crop_geometry("top_garment", 0.82, parser_used="geometric_fallback")
        == "top_garment",
    )

    sweater_part = {
        "label": "top_garment",
        "parser_used": "ce2p",
        "preview_meta": {
            "primary_color": "black",
            "subtype": "sweater",
            "is_uncertain": False,
            "confidence_label": "medium",
            "aspect_ratio": 0.82,
        },
    }
    _assert(
        "confident sweater review label kept at ingest",
        resolve_ingest_label(sweater_part, 0.82) == "top_garment",
    )
    sweater_meta = {"subtype": "black jeans", "garment_type": "bottom"}
    reconcile_ingest_subtype("top_garment", sweater_part, sweater_meta)
    _assert("sweater ingest subtype", sweater_meta.get("subtype") == "black sweater")

    # Preview sweater must not override a bottom ingest.
    bottom_part = {
        "label": "bottom_garment",
        "preview_meta": {
            "primary_color": "black",
            "subtype": "sweater",
            "is_uncertain": False,
            "confidence_label": "high",
        },
    }
    bottom_meta = {"subtype": "navy sweater", "garment_type": "top", "metadata_source": "offline"}
    reconcile_ingest_subtype("bottom_garment", bottom_part, bottom_meta)
    _assert("bottom ingest not sweater", bottom_meta.get("subtype") == "black jeans")

    # Gemini/offline must not save bottom crops as shirts.
    part = {
        "label": "bottom_garment",
        "preview_meta": {
            "primary_color": "black",
            "subtype": "jeans",
            "is_uncertain": False,
            "confidence_label": "high",
        },
    }
    fashion_meta = {"subtype": "black shirt", "garment_type": "top", "metadata_source": "gemini"}
    reconcile_ingest_subtype("bottom_garment", part, fashion_meta)
    _assert("bottom ingest subtype", fashion_meta.get("subtype") == "black jeans")
    _assert("bottom ingest garment type untouched here", fashion_meta.get("garment_type") == "top")

    # Gemini sweater at 98% must beat parser+heuristic shirt vote-count.
    gem_sweater_votes = [
        {"voter": "segformer", "category": "top", "subtype": "shirt", "confidence": 0.7},
        {"voter": "heuristic", "category": "top", "subtype": "shirt", "confidence": 0.68},
        {"voter": "gemini", "category": "top", "subtype": "sweater", "confidence": 0.98},
    ]
    sub, verify = _subtype_council(gem_sweater_votes)
    _assert("gemini sweater subtype wins", sub == "sweater")
    _assert("gemini sweater no verify at 98%", not verify)
    conf = _council_confidence_label(
        gem_sweater_votes[0],
        gem_sweater_votes[2],
        needs_review=False,
        subtype_verify=verify,
        heuristic_only=False,
        resolved_subtype=sub,
    )
    _assert("gemini sweater high confidence", conf == "high")

    import numpy as np

    rgba = np.zeros((120, 100, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    council = _resolve_council_classification(
        "top_garment",
        {"subtype": "shirt", "score": 0.68, "reasons": ["Top silhouette — default shirt."]},
        {"top_label": "upper-clothes", "top_share": 0.62},
        0.7,
        rgba,
    )
    # Offline path: no gemini vote in council when API unavailable in test env.
    if council.get("council_votes", {}).get("gemini"):
        gem = council["council_votes"]["gemini"]
        if float(gem.get("confidence", 0) or 0) >= 0.65 and gem.get("subtype"):
            _assert(
                "council uses gemini subtype",
                council.get("subtype") == "sweater" or council.get("subtype") == gem.get("subtype"),
            )

    print("verify_addon_taxonomy: OK")


if __name__ == "__main__":
    run()
