"""
Garment classification and preview metadata for vestir-addon parse output.
Keeps UI stable: review cards read `garment_type` (display string) and `internal_confidence`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pipeline_next.analysis.oklch_scorer import extract_dominant_colors
from pipeline_next.analysis.siglip_tagger import siglip_tagger
from pipeline_next.config import settings

logger = logging.getLogger("VestirAI.AddonTaxonomy")

# Parse labels (SCHP / SegFormer granular) → wardrobe garment_type
LABEL_TO_VESTIR_TYPE: Dict[str, str] = {
    "top_garment": "top",
    "outerwear": "outerwear",
    "bottom_garment": "bottom",
    "footwear": "shoes",
    "left_shoe": "shoes",
    "right_shoe": "shoes",
    "hat": "accessory",
    "dress": "dress",
    "bag": "accessory",
    "accessory": "accessory",
    "wrist_accessory": "accessory",
}

# Human-readable titles for review cards (shown as garment_type in UI)
DISPLAY_TITLES: Dict[str, str] = {
    "top_garment": "Top",
    "outerwear": "Outerwear",
    "bottom_garment": "Bottom",
    "footwear": "Shoes",
    "left_shoe": "Shoes",
    "right_shoe": "Shoes",
    "hat": "Hat",
    "dress": "Dress",
    "bag": "Bag",
    "accessory": "Accessory",
    "wrist_accessory": "Wristwear",
}

INGEST_SKIP_LABELS = frozenset({"bag", "accessory", "left_arm", "right_arm"})

# Prefer a single footwear part when parser emitted split shoes + union
FOOTWEAR_LABELS = frozenset({"footwear", "left_shoe", "right_shoe"})

_TOP_SUBTYPE_TOKENS = ("shirt", "sweater", "tee", "t-shirt", "blouse", "hoodie", "top", "polo")
_BOTTOM_SUBTYPE_TOKENS = ("jean", "trouser", "pant", "short", "skirt", "chino", "denim", "legging")
_KNIT_CUES = ("knit", "wool", "ribbed", "cable", "fleece")
_HEURISTIC_SCORE_CAP = 0.74
# Subtype: Gemini wins over parser/heuristic vote-count when at or above this confidence.
_GEMINI_SUBTYPE_WIN_CONF = 0.65
_GEMINI_SUBTYPE_HIGH_CONF = 0.75

PARSE_LABEL_TO_CATEGORY: Dict[str, str] = {
    "top_garment": "top",
    "outerwear": "outerwear",
    "bottom_garment": "bottom",
    "footwear": "shoes",
    "left_shoe": "shoes",
    "right_shoe": "shoes",
    "hat": "hat",
    "dress": "dress",
    "bag": "accessory",
    "accessory": "accessory",
}

CATEGORY_TO_PARSE_LABEL: Dict[str, str] = {
    "top": "top_garment",
    "outerwear": "outerwear",
    "bottom": "bottom_garment",
    "shoes": "footwear",
    "hat": "hat",
    "dress": "dress",
    "accessory": "accessory",
}

_SEGFORMER_BOTTOM_EVIDENCE = {
    "jeans": "jeans",
    "pants": "trousers",
    "trousers": "trousers",
    "shorts": "shorts",
    "skirt": "skirt",
}


def vestir_type_for_label(label: str) -> str:
    return LABEL_TO_VESTIR_TYPE.get(label, label.replace("_", " "))


def _primary_color_from_fashion_meta(fashion_meta: Optional[Dict[str, Any]]) -> Optional[str]:
    """Prefer Gemini-assigned color names over k-means heuristics."""
    if not fashion_meta:
        return None
    colors = fashion_meta.get("colors") or fashion_meta.get("dominant_colors") or []
    if not isinstance(colors, list) or not colors:
        return None
    first = colors[0]
    if not isinstance(first, dict):
        return None
    name = str(first.get("name") or "").strip().lower()
    return name or None


def display_title_for_label(label: str, preview_meta: Optional[Dict[str, Any]] = None) -> str:
    base = DISPLAY_TITLES.get(label, label.replace("_", " ").title())
    if not preview_meta:
        return base
    color = preview_meta.get("primary_color")
    subtype = preview_meta.get("subtype") or preview_meta.get("cut")
    category_uncertain = bool(preview_meta.get("category_uncertain"))
    subtype_verify = bool(preview_meta.get("subtype_verify"))
    is_uncertain = bool(preview_meta.get("is_uncertain"))

    if category_uncertain or (is_uncertain and not subtype):
        return f"{base} (verify type)"

    if subtype_verify and color and subtype:
        return f"{base} · {color.title()} {subtype} (verify type)"
    if subtype_verify and subtype:
        return f"{base} · {subtype} (verify type)"

    if is_uncertain:
        if color:
            return f"{base} · {color.title()} (Needs review)"
        return f"{base} (Needs review)"
    if color and subtype:
        return f"{base} · {color.title()} {subtype}"
    if color:
        return f"{base} · {color.title()}"
    return base


def _cap_heuristic_score(score: float) -> float:
    """Heuristics alone must never emit High confidence."""
    return min(_HEURISTIC_SCORE_CAP, max(0.0, score))


def _heuristic_only_cap(score: float) -> float:
    return _cap_heuristic_score(score)


def _has_knit_cues(tag_blob: str) -> bool:
    return any(cue in tag_blob for cue in _KNIT_CUES)


def _classify_top_subtype(
    tag_blob: str,
    aspect_ratio: float,
    parse_confidence: float,
    *,
    segformer_top_share: float = 0.0,
) -> Dict[str, Any]:
    has_knit = _has_knit_cues(tag_blob)
    subtype = "sweater" if (has_knit and aspect_ratio > 1.35) else "shirt"
    score = 0.61 + (0.08 if subtype == "sweater" else 0.03) + (parse_confidence - 0.5) * 0.22
    reasons = ["Top silhouette + knit cues." if subtype == "sweater" else "Top silhouette — default shirt."]

    if segformer_top_share > 0.0 and segformer_top_share < 0.35:
        score -= 0.08
        reasons.append("Weak SegFormer upper-body evidence.")

    score = _heuristic_only_cap(score)
    return {
        "subtype": subtype,
        "score": score,
        "confidence_label": _confidence_label(score),
        "reasons": reasons,
    }


def _confidence_label(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.55:
        return "medium"
    return "low"


def _resolve_display_color(
    primary_color: str,
    tags: List[str],
    label: str,
    subtype: Optional[str],
) -> str:
    """Prefer tag colors that match garment family over noisy dominant-color reads."""
    if primary_color == "black":
        return "black"

    tag_set = {str(t).lower() for t in tags}
    denim_colors = ("navy", "blue")
    if label == "bottom_garment" or subtype == "jeans":
        if primary_color in denim_colors:
            return primary_color
        if primary_color in {"grey", "neutral"}:
            for color in denim_colors:
                if color in tag_set:
                    return color
    return primary_color or "neutral"


def _classify_preview(
    label: str,
    tags: List[str],
    aspect_ratio: float,
    parse_confidence: float,
    pixel_area: int,
    parser_evidence: Optional[Dict[str, Any]] = None,
    parser_used: Optional[str] = None,
    label_correction_reason: Optional[str] = None,
) -> Dict[str, Any]:
    tag_blob = " ".join(tags).lower()
    geometric = parser_used == "geometric_fallback"
    if label == "dress":
        score = _cap_heuristic_score(max(0.55, parse_confidence))
        return {
            "subtype": "dress",
            "score": score,
            "confidence_label": _confidence_label(score),
            "is_uncertain": parse_confidence < 0.55,
            "reasons": ["Dress parser label."],
        }
    if label == "outerwear":
        subtype = "jacket" if "textured" in tag_blob else "layer"
        score = _cap_heuristic_score(min(0.9, (0.66 if subtype == "jacket" else 0.6) + (parse_confidence - 0.5) * 0.2))
        return {
            "subtype": subtype,
            "score": score,
            "confidence_label": _confidence_label(score),
            "is_uncertain": score < 0.55,
            "reasons": ["Outerwear parser label."],
        }
    if label in FOOTWEAR_LABELS:
        subtype = "sneakers" if aspect_ratio < 0.85 else "boots"
        score = _cap_heuristic_score(0.62 + (parse_confidence - 0.5) * 0.25)
        return {
            "subtype": subtype,
            "score": score,
            "confidence_label": _confidence_label(score),
            "is_uncertain": score < 0.55,
            "reasons": ["Footwear silhouette estimate."],
        }
    if label == "hat":
        return {
            "subtype": "cap",
            "confidence_label": "medium",
            "is_uncertain": False,
            "reasons": ["Hat parser label."],
        }
    if label == "top_garment":
        if label_correction_reason:
            return {
                "subtype": None,
                "confidence_label": "low",
                "is_uncertain": True,
                "reasons": [label_correction_reason, "Needs review"],
            }
        # h/w > ~1.67 ↔ w/h < 0.6 — tall crop unlikely to be a top
        if aspect_ratio > 1.67:
            return {
                "subtype": None,
                "confidence_label": "low",
                "is_uncertain": True,
                "reasons": ["Tall crop silhouette — verify garment type."],
            }
        if geometric:
            return {
                "subtype": "shirt",
                "confidence_label": "low",
                "is_uncertain": True,
                "reasons": ["Geometric body split — verify top type."],
            }
        jeans_mis_slot = (
            aspect_ratio >= 1.4
            or (
                aspect_ratio >= 1.3
                and any(tok in tag_blob for tok in ("denim", "blue", "navy", "jean"))
            )
            or (aspect_ratio >= 1.15 and "denim" in tag_blob)
        )
        if jeans_mis_slot:
            score = _cap_heuristic_score(0.68)
            return {
                "subtype": "jeans",
                "council_category": "bottom",
                "council_parse_label": "bottom_garment",
                "score": score,
                "confidence_label": "medium",
                "is_uncertain": False,
                "reasons": ["Tall crop in top slot — correcting to bottom/jeans."],
            }
        result = _classify_top_subtype(
            tag_blob,
            aspect_ratio,
            parse_confidence,
            segformer_top_share=float((parser_evidence or {}).get("top_share", 0.0) or 0.0),
        )
        subtype = result["subtype"]
        score = result["score"]
        confidence_label = result["confidence_label"]
        reasons = result["reasons"]
        return {
            "subtype": subtype,
            "score": score,
            "confidence_label": confidence_label,
            "is_uncertain": score < 0.55,
            "reasons": reasons,
        }
    if label == "bottom_garment":
        reasons: List[str] = []
        subtype: Optional[str] = None
        score = 0.45
        ev_top = str((parser_evidence or {}).get("top_label", "")).lower().strip()
        ev_share = float((parser_evidence or {}).get("top_share", 0.0) or 0.0)
        evidence_map = {
            "jeans": "jeans",
            "pants": "trousers",
            "trousers": "trousers",
            "shorts": "shorts",
            "skirt": "skirt",
        }
        ev_subtype = evidence_map.get(ev_top)
        top_evidence_labels = {
            "upper-clothes", "upper-clothing", "shirt", "t-shirt", "top", "blouse", "polo",
        }

        if ev_top in top_evidence_labels and ev_share >= 0.5:
            return {
                "subtype": None,
                "score": 0.35,
                "confidence_label": "low",
                "is_uncertain": True,
                "reasons": [
                    f"SegFormer evidence suggests top ({ev_top}, {ev_share:.2f}) — verify garment type.",
                ],
            }

        if ev_subtype and ev_share >= 0.5:
            subtype = ev_subtype
            score = 0.82 if ev_subtype in {"jeans", "trousers"} else 0.72
            reasons.append(f"SegFormer label evidence: {ev_top} ({ev_share:.2f}).")

        denim_hint = any(tok in tag_blob for tok in ("blue", "navy", "denim"))
        very_wide = aspect_ratio < 0.72
        wide = aspect_ratio < 0.9
        tall = aspect_ratio >= 1.0

        if subtype is None and denim_hint:
            subtype = "jeans"
            score = 0.68 if geometric else (0.76 if tall else 0.78)
            reasons.append("Denim/navy color cue.")
            if geometric:
                reasons.append("Geometric body split — verify bottom type.")
        elif subtype is None and tall:
            subtype = "trousers"
            score = 0.7
            reasons.append("Tall lower-body silhouette.")
        elif subtype is None and very_wide and parse_confidence >= 0.75 and pixel_area >= 9000:
            subtype = "skirt"
            score = 0.6
            reasons.append("Wide contiguous lower-body shape.")
        elif subtype is None and wide and parse_confidence >= 0.68:
            subtype = "shorts"
            score = 0.58
            reasons.append("Compact lower-body silhouette.")
        elif subtype is None:
            reasons.append("Insufficient subtype evidence.")

        if parse_confidence < 0.5:
            score -= 0.18
            reasons.append("Low parse confidence.")

        if geometric:
            score = min(score, 0.62)
        score = _cap_heuristic_score(max(0.2, min(0.92, score)))
        is_uncertain = score < 0.58 or subtype is None or geometric
        return {
            "subtype": subtype,
            "score": score,
            "confidence_label": _confidence_label(score),
            "is_uncertain": is_uncertain,
            "reasons": reasons,
        }
    score = _cap_heuristic_score(max(0.45, parse_confidence * 0.8))
    return {
        "subtype": "garment",
        "score": score,
        "confidence_label": _confidence_label(score),
        "is_uncertain": parse_confidence < 0.55,
        "reasons": ["Fallback subtype."],
    }


def _infer_cut(label: str, tags: List[str], aspect_ratio: float) -> str:
    """Legacy compatibility shim retained for older callers."""
    classified = _classify_preview(label, tags, aspect_ratio, parse_confidence=0.6, pixel_area=0)
    subtype = classified.get("subtype")
    if subtype:
        return str(subtype)
    return "garment"


def _parse_label_to_category(label: str) -> str:
    return PARSE_LABEL_TO_CATEGORY.get(label, label.replace("_garment", "").replace("_", " "))


def _normalize_subtype_token(subtype: Optional[str]) -> Optional[str]:
    if not subtype:
        return None
    text = str(subtype).lower().strip()
    if not text:
        return None
    if "button" in text or text in {"shirt", "blouse", "polo", "oxford"}:
        return "shirt"
    if "tee" in text or "t-shirt" in text or text == "tshirt":
        return "tee"
    if "hoodie" in text or "sweatshirt" in text:
        return "hoodie"
    if "sweater" in text or "jumper" in text or "cardigan" in text:
        return "sweater"
    if "jean" in text or "denim" in text:
        return "jeans"
    if "trouser" in text or "pant" in text or "chino" in text:
        return "trousers"
    if "short" in text:
        return "shorts"
    if "skirt" in text:
        return "skirt"
    if "sneaker" in text:
        return "sneakers"
    if "boot" in text:
        return "boots"
    if "jacket" in text or "coat" in text:
        return "jacket"
    return text


def _display_subtype(subtype: Optional[str]) -> Optional[str]:
    """Human-readable subtype for review cards."""
    norm = _normalize_subtype_token(subtype)
    if not norm:
        return None
    if norm == "shirt":
        raw = str(subtype or "").lower()
        if "button" in raw:
            return "button-down shirt"
        return "shirt"
    return norm


def _segformer_vote(
    parse_label: str,
    parser_evidence: Optional[Dict[str, Any]],
    parse_confidence: float,
) -> Dict[str, Any]:
    category = _parse_label_to_category(parse_label)
    evidence = parser_evidence or {}
    ev_top = str(evidence.get("top_label", "")).lower().strip()
    ev_share = float(evidence.get("top_share", 0.0) or 0.0)
    subtype = _SEGFORMER_BOTTOM_EVIDENCE.get(ev_top) if parse_label == "bottom_garment" else None
    if parse_label == "top_garment" and ev_top in {"shirt", "top", "upper-clothes"} and ev_share >= 0.5:
        subtype = "shirt"
    confidence = ev_share if ev_share >= 0.5 else float(parse_confidence)
    reasons = [f"Body region: {parse_label}."]
    if ev_top and ev_share >= 0.5:
        reasons.append(f"Parse evidence: {ev_top} ({ev_share:.2f}).")
    return {
        "voter": "segformer",
        "category": category,
        "parse_label": parse_label,
        "subtype": subtype,
        "confidence": confidence,
        "reasons": reasons,
    }


def _heuristic_vote(parse_label: str, classified: Dict[str, Any]) -> Dict[str, Any]:
    category = str(classified.get("council_category") or _parse_label_to_category(parse_label))
    council_label = str(
        classified.get("council_parse_label")
        or CATEGORY_TO_PARSE_LABEL.get(category, parse_label)
    )
    return {
        "voter": "heuristic",
        "category": category,
        "parse_label": council_label,
        "subtype": classified.get("subtype"),
        "confidence": float(classified.get("score", 0.5)),
        "reasons": list(classified.get("reasons") or []),
    }


def _gemini_vote_from_crop(
    rgba: np.ndarray,
    parse_label: str,
) -> Optional[Dict[str, Any]]:
    try:
        import io

        from PIL import Image

        from pipeline_next.analysis.gemini_client import gemini_client

        pil = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        raw = gemini_client.classify_garment_crop_for_review(buf.getvalue(), parse_label=parse_label)
        if not raw:
            return None
        category = str(raw.get("category") or "").lower().strip()
        if category not in CATEGORY_TO_PARSE_LABEL and category not in PARSE_LABEL_TO_CATEGORY.values():
            mapped = CATEGORY_TO_PARSE_LABEL.get(category)
            if mapped:
                category = _parse_label_to_category(mapped)
        subtype = _display_subtype(raw.get("subtype"))
        confidence = float(raw.get("confidence", 0.65) or 0.65)
        reasons = [str(r) for r in (raw.get("reasons") or []) if r]
        if not reasons:
            reasons = ["Gemini vision classification."]
        return {
            "voter": "gemini",
            "category": category,
            "parse_label": CATEGORY_TO_PARSE_LABEL.get(category, parse_label),
            "subtype": subtype,
            "confidence": min(1.0, max(0.0, confidence)),
            "reasons": reasons,
        }
    except Exception as exc:
        logger.info("Gemini review vote skipped: %s", exc)
        return None


def _category_majority(votes: List[Dict[str, Any]]) -> Tuple[str, bool, str]:
    """Return winning category, needs_review flag, and winning parse_label."""
    gem_vote = next((v for v in votes if v.get("voter") == "gemini"), None)
    seg_vote = next((v for v in votes if v.get("voter") == "segformer"), None)
    heur_vote = next((v for v in votes if v.get("voter") == "heuristic"), None)

    if gem_vote:
        gem_cat = str(gem_vote.get("category") or "")
        gem_conf = float(gem_vote.get("confidence", 0.0) or 0.0)
        seg_cat = str(seg_vote.get("category") or "") if seg_vote else ""
        if gem_cat and gem_conf >= 0.6 and seg_cat and gem_cat != seg_cat:
            parse_label = str(
                gem_vote.get("parse_label")
                or CATEGORY_TO_PARSE_LABEL.get(gem_cat, "top_garment")
            )
            return gem_cat, False, parse_label

    categories = [v["category"] for v in votes if v.get("category")]
    if not categories:
        return "top", True, "top_garment"

    # Weighted consensus: SegFormer + Gemini + heuristics by confidence, not plain majority.
    voter_weight = {"gemini": 1.15, "segformer": 1.05, "heuristic": 0.75, "fashn": 0.9}
    scores: Dict[str, float] = {}
    for vote in votes:
        cat = str(vote.get("category") or "")
        if not cat:
            continue
        w = voter_weight.get(str(vote.get("voter") or ""), 0.6)
        scores[cat] = scores.get(cat, 0.0) + w * float(vote.get("confidence", 0.5) or 0.5)

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    winner, top_score = ranked[0]
    top_count = int(round(top_score))
    needs_review = False

    gemini_cat = str(gem_vote.get("category") or "") if gem_vote else None
    others = [v["category"] for v in votes if v.get("voter") != "gemini"]
    if gemini_cat and others and all(gemini_cat != o for o in others):
        needs_review = True

    if heur_vote and str(heur_vote.get("category") or "") != winner:
        heur_cat = str(heur_vote.get("category") or "")
        if heur_cat and scores.get(heur_cat, 0.0) >= top_score * 0.92:
            winner = heur_cat
            needs_review = False

    if len(ranked) > 1 and abs(ranked[1][1] - top_score) < 0.12:
        seg_cat = str(seg_vote.get("category") or "") if seg_vote else None
        winner = seg_cat or winner
        needs_review = True

    parse_label = CATEGORY_TO_PARSE_LABEL.get(winner, "top_garment")
    if heur_vote and str(heur_vote.get("category") or "") == winner:
        parse_label = str(heur_vote.get("parse_label") or parse_label)
    return winner, needs_review, parse_label


def _subtype_council(
    votes: List[Dict[str, Any]],
) -> Tuple[Optional[str], bool]:
    """Return display subtype and whether UI should show (verify type).

    SegFormer contributes slot/category only — not subtype. When Gemini is
    online, its subtype wins over heuristic vote-count at >=65% confidence.
    """
    gemini_vote = next((v for v in votes if v.get("voter") == "gemini" and v.get("subtype")), None)
    if gemini_vote:
        gem_conf = float(gemini_vote.get("confidence", 0.0) or 0.0)
        gem_subtype = gemini_vote.get("subtype")
        if gem_subtype and gem_conf >= _GEMINI_SUBTYPE_WIN_CONF:
            verify = gem_conf < _GEMINI_SUBTYPE_HIGH_CONF
            return _display_subtype(gem_subtype), verify
        if gem_subtype and gem_conf >= 0.50:
            others = [
                v for v in votes
                if v.get("voter") != "gemini" and _normalize_subtype_token(v.get("subtype"))
            ]
            gem_norm = _normalize_subtype_token(gem_subtype)
            if gem_norm and any(
                _normalize_subtype_token(v.get("subtype")) != gem_norm for v in others
            ):
                return _display_subtype(gem_subtype), True

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for vote in votes:
        if vote.get("voter") == "segformer":
            continue
        norm = _normalize_subtype_token(vote.get("subtype"))
        if not norm:
            continue
        buckets.setdefault(norm, []).append(vote)

    if not buckets:
        if gemini_vote and gemini_vote.get("subtype"):
            return _display_subtype(gemini_vote.get("subtype")), True
        return None, False

    ranked = sorted(buckets.items(), key=lambda item: (-len(item[1]), item[0]))
    winner_norm, winner_votes = ranked[0]

    if len(ranked) > 1 and len(ranked[1][1]) == len(winner_votes):
        if gemini_vote and gemini_vote.get("subtype"):
            return _display_subtype(gemini_vote.get("subtype")), True
        return _display_subtype(winner_norm), True

    if len(winner_votes) >= 2:
        return _display_subtype(winner_votes[0].get("subtype")), False

    if len(winner_votes) == 1:
        return _display_subtype(winner_votes[0].get("subtype")), False

    return None, False


def _council_confidence_label(
    seg_vote: Dict[str, Any],
    gem_vote: Optional[Dict[str, Any]],
    *,
    needs_review: bool,
    subtype_verify: bool,
    heuristic_only: bool,
    resolved_subtype: Optional[str] = None,
) -> str:
    if needs_review:
        return "low"
    if heuristic_only:
        return "medium"
    if subtype_verify:
        return "medium"
    if not gem_vote:
        return "medium"
    seg_conf = float(seg_vote.get("confidence", 0.0) or 0.0)
    gem_conf = float(gem_vote.get("confidence", 0.0) or 0.0)
    gem_norm = _normalize_subtype_token(gem_vote.get("subtype"))
    res_norm = _normalize_subtype_token(resolved_subtype)
    if gem_norm and res_norm and gem_norm != res_norm:
        return "medium"
    if (
        gem_vote.get("category") == seg_vote.get("category")
        and gem_conf >= _GEMINI_SUBTYPE_HIGH_CONF
        and res_norm == gem_norm
    ):
        return "high"
    if gem_conf >= _GEMINI_SUBTYPE_WIN_CONF and res_norm == gem_norm:
        return "medium"
    if gem_conf >= 0.55 or seg_conf >= 0.5:
        return "medium"
    return "low"


def _resolve_council_classification(
    parse_label: str,
    classified: Dict[str, Any],
    parser_evidence: Optional[Dict[str, Any]],
    parse_confidence: float,
    rgba: np.ndarray,
) -> Dict[str, Any]:
    seg_vote = _segformer_vote(parse_label, parser_evidence, parse_confidence)
    heur_vote = _heuristic_vote(parse_label, classified)
    gem_vote = _gemini_vote_from_crop(rgba, parse_label)

    votes = [seg_vote, heur_vote]
    if gem_vote:
        votes.append(gem_vote)

    category, needs_review, council_parse_label = _category_majority(votes)
    subtype, subtype_verify = _subtype_council(votes)
    heuristic_only = gem_vote is None

    confidence_label = _council_confidence_label(
        seg_vote,
        gem_vote,
        needs_review=needs_review,
        subtype_verify=subtype_verify,
        heuristic_only=heuristic_only,
        resolved_subtype=subtype,
    )

    reasons: List[str] = []
    for vote in votes:
        reasons.extend(vote.get("reasons") or [])
    if gem_vote:
        reasons.append(
            f"Gemini review: {gem_vote.get('category')} / {gem_vote.get('subtype') or '—'} "
            f"({float(gem_vote.get('confidence', 0.0) or 0.0):.0%})."
        )
    else:
        reasons.append("Gemini review offline — parser + heuristics only.")
    if needs_review:
        reasons.append("Council: category disagreement — verify type.")
    if subtype_verify:
        reasons.append("Council: subtype disagreement — verify type.")

    is_uncertain = confidence_label == "low" or needs_review or subtype_verify

    return {
        "parse_label": council_parse_label,
        "category": category,
        "subtype": subtype,
        "confidence_label": confidence_label,
        "is_uncertain": is_uncertain,
        "category_uncertain": needs_review,
        "subtype_verify": subtype_verify,
        "reasons": reasons,
        "council_votes": {
            "segformer": seg_vote,
            "heuristic": heur_vote,
            "gemini": gem_vote,
        },
    }


def _preview_meta_from_crop(
    rgba: np.ndarray,
    label: str,
    parse_confidence: float,
    pixel_area: int,
    parser_evidence: Optional[Dict[str, Any]] = None,
    parser_used: Optional[str] = None,
    label_correction_reason: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    dominant_colors = extract_dominant_colors(rgba, num_colors=2)
    tags, _ = siglip_tagger.extract_visual_features(rgba)
    h, w = rgba.shape[:2]
    aspect_ratio = h / w if w > 0 else 1.0

    primary_rgb = dominant_colors[0]["rgb"] if dominant_colors else [128, 128, 128]
    from pipeline_next.analysis.siglip_tagger import ColorNames

    primary_color = ColorNames.get_closest_name(primary_rgb)
    classified = _classify_preview(
        label,
        tags,
        aspect_ratio,
        parse_confidence,
        pixel_area,
        parser_evidence=parser_evidence,
        parser_used=parser_used,
        label_correction_reason=label_correction_reason,
    )
    council = _resolve_council_classification(
        label,
        classified,
        parser_evidence,
        parse_confidence,
        rgba,
    )
    council_label = str(council.get("parse_label") or label)
    subtype = council.get("subtype")
    is_uncertain = bool(council.get("is_uncertain"))
    confidence_label = str(council.get("confidence_label", "low"))
    display_color = _resolve_display_color(primary_color, tags, council_label, subtype)

    meta = {
        "primary_color": display_color,
        "subtype": subtype,
        "cut": subtype if not is_uncertain else None,
        "aspect_ratio": round(aspect_ratio, 3),
        "dominant_colors": dominant_colors,
        "visual_tags": tags[:8],
        "confidence_label": confidence_label,
        "is_uncertain": is_uncertain,
        "category_uncertain": bool(council.get("category_uncertain")),
        "subtype_verify": bool(council.get("subtype_verify")),
        "reasons": council.get("reasons", []),
        "parser_evidence": parser_evidence or {},
        "label_correction_reason": label_correction_reason,
        "council_votes": council.get("council_votes"),
        "council_parse_label": council_label,
    }
    return meta, tags


def enrich_part(part: Dict[str, Any]) -> Dict[str, Any]:
    """Attach classification + preview metadata to a parsed part dict."""
    label = str(part.get("label", "garment"))

    if str(part.get("parser_used") or "") == "gemini":
        preview_meta = dict(part.get("preview_meta") or {})
        gemini_color = _primary_color_from_fashion_meta(part.get("fashion_meta"))
        if gemini_color:
            preview_meta["primary_color"] = gemini_color
            preview_meta["color_source"] = "gemini"
        council_label = str(preview_meta.get("council_parse_label") or label)
        part["label"] = council_label
        part["vestir_category"] = vestir_type_for_label(council_label)
        part["parse_label"] = council_label
        part["preview_meta"] = preview_meta
        part["preview_tags"] = list(part.get("preview_tags") or [])
        part["display_label"] = display_title_for_label(council_label, preview_meta)
        return part

    preview_meta: Dict[str, Any] = {}
    preview_tags: List[str] = []

    rgba_rel = part.get("rgba_crop_path")
    if rgba_rel:
        rgba_abs = settings.resolve_data_path(rgba_rel)
        if rgba_abs.exists():
            try:
                bgra = cv2.imread(str(rgba_abs), cv2.IMREAD_UNCHANGED)
                if bgra is not None and bgra.shape[2] >= 4:
                    rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
                    parse_confidence = float(part.get("confidence", 0.5))
                    pixel_area = int(part.get("pixel_area", 0) or 0)
                    parser_evidence = part.get("label_evidence")
                    preview_meta, preview_tags = _preview_meta_from_crop(
                        rgba,
                        label,
                        parse_confidence=parse_confidence,
                        pixel_area=pixel_area,
                        parser_evidence=parser_evidence if isinstance(parser_evidence, dict) else None,
                        parser_used=str(part.get("parser_used") or "") or None,
                        label_correction_reason=str(part.get("label_correction_reason") or "") or None,
                    )
            except Exception as exc:
                logger.debug("Preview meta skipped for %s: %s", label, exc)

    gemini_color = _primary_color_from_fashion_meta(part.get("fashion_meta"))
    if gemini_color and preview_meta.get("color_source") != "fabric_kmeans":
        preview_meta["primary_color"] = gemini_color
        preview_meta["color_source"] = "gemini"

    council_label = str(preview_meta.get("council_parse_label") or label)
    part["label"] = council_label
    part["vestir_category"] = vestir_type_for_label(council_label)
    part["parse_label"] = council_label
    part["preview_meta"] = preview_meta
    part["preview_tags"] = preview_tags
    part["display_label"] = display_title_for_label(council_label, preview_meta)
    return part


def _dedupe_footwear_parts(parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep one shoes entry: prefer merged `footwear`, else best-confidence single shoe."""
    footwear = [p for p in parts if p.get("label") in FOOTWEAR_LABELS]
    if len(footwear) <= 1:
        return parts

    merged = next((p for p in footwear if p.get("label") == "footwear"), None)
    if merged is None:
        footwear.sort(key=lambda p: float(p.get("confidence", 0)), reverse=True)
        merged = footwear[0]

    drop_labels = FOOTWEAR_LABELS - {merged.get("label")}
    return [p for p in parts if p.get("label") not in drop_labels or p is merged]


def enrich_parsed_parts(parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    parts = _dedupe_footwear_parts(parts)
    return [enrich_part(dict(p)) for p in parts]


def filter_reviewable_parts(
    parts: List[Dict[str, Any]],
    person_box: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """Keep ingestible garment parts for the addon review UI."""
    del person_box
    return [p for p in parts if p.get("ingest", True) and str(p.get("label", "")) not in {"bag", "accessory"}]


def _subtype_implies_family(subtype: str) -> Optional[str]:
    text = str(subtype or "").lower()
    if not text:
        return None
    if any(token in text for token in _BOTTOM_SUBTYPE_TOKENS):
        return "bottom"
    if any(token in text for token in _TOP_SUBTYPE_TOKENS):
        return "top"
    if any(token in text for token in ("sneaker", "boot", "shoe", "loafer")):
        return "shoes"
    if "jacket" in text or "coat" in text or "outerwear" in text:
        return "outerwear"
    if "dress" in text:
        return "dress"
    return None


def preview_label_trusted(part: Dict[str, Any]) -> bool:
    """Review council already settled category — do not re-flip at ingest."""
    preview = part.get("preview_meta") or {}
    if preview.get("is_uncertain"):
        return False
    return str(preview.get("confidence_label", "")).lower() in {"medium", "high"}


def maybe_correct_parse_label(part: Dict[str, Any]) -> str:
    """Fix obvious parse-label vs preview-subtype contradictions before ingest."""
    label = str(part.get("label", "garment"))
    preview = part.get("preview_meta") or {}
    preview_subtype = str(preview.get("subtype") or preview.get("cut") or "").lower().strip()

    if preview_subtype and not preview.get("is_uncertain"):
        if label == "top_garment" and preview_subtype in {"jeans", "trousers", "pants", "shorts", "skirt"}:
            return "bottom_garment"
        if label == "bottom_garment" and preview_subtype in {"shirt", "sweater", "tee", "t-shirt", "blouse", "hoodie"}:
            return "top_garment"

    return label


def correct_label_from_crop_geometry(
    label: str,
    aspect_ratio: float,
    *,
    parser_used: Optional[str] = None,
) -> str:
    """Use crop silhouette when body-split parsers assign the wrong layer label."""
    if aspect_ratio <= 0:
        return label
    # Only extremely wide top crops (pants-like), not sweaters with crossed arms.
    if label == "top_garment" and aspect_ratio < 0.55:
        return "bottom_garment"
    if parser_used == "geometric_fallback" and label == "top_garment" and aspect_ratio < 0.65:
        return "bottom_garment"
    if label == "bottom_garment" and aspect_ratio > 1.5:
        return "top_garment"
    return label


def resolve_ingest_label(part: Dict[str, Any], aspect_ratio: float) -> str:
    """Pick wardrobe category at ingest — trust review when confident."""
    label = str(part.get("label", "garment"))
    if preview_label_trusted(part):
        return label
    label = maybe_correct_parse_label(part)
    return correct_label_from_crop_geometry(
        label,
        aspect_ratio,
        parser_used=str(part.get("parser_used") or "") or None,
    )


def _compose_color_subtype(color: Optional[str], cut: Optional[str]) -> str:
    cut_text = str(cut or "").strip()
    if not cut_text:
        return ""
    color_text = str(color or "").strip().lower()
    if color_text and not cut_text.lower().startswith(color_text):
        return f"{color_text} {cut_text}".strip()
    return cut_text


def reconcile_ingest_subtype(
    label_type: str,
    part: Dict[str, Any],
    fashion_meta: Dict[str, Any],
) -> None:
    """
    Parse label is the category source of truth. Gemini/offline subtype must not
    contradict it (e.g. bottom crop saved as 'black shirt').
    """
    preview = part.get("preview_meta") or {}
    color = preview.get("primary_color")
    preview_subtype = preview.get("subtype") or preview.get("cut")
    preview_uncertain = bool(preview.get("is_uncertain"))
    expected_family = vestir_type_for_label(label_type)

    current = str(fashion_meta.get("subtype") or "").strip()
    current_family = _subtype_implies_family(current)
    if current_family and current_family != expected_family:
        current = ""

    if preview_subtype and not preview_uncertain:
        preview_family = _subtype_implies_family(str(preview_subtype))
        if preview_family is None or preview_family == expected_family:
            fashion_meta["subtype"] = _compose_color_subtype(color, str(preview_subtype))
            return

    if current:
        current_family = _subtype_implies_family(current)
        if current_family is None or current_family == expected_family:
            fashion_meta["subtype"] = current
            return

    if preview_subtype:
        preview_family = _subtype_implies_family(str(preview_subtype))
        if preview_family is None or preview_family == expected_family:
            fashion_meta["subtype"] = _compose_color_subtype(color, str(preview_subtype))
            return

    if label_type == "bottom_garment":
        default_cut = "jeans" if str(color or "").lower() in {"blue", "navy", "black", "grey"} else "trousers"
        fashion_meta["subtype"] = _compose_color_subtype(color, default_cut) or default_cut
    elif label_type == "top_garment":
        fashion_meta["subtype"] = _compose_color_subtype(color, "shirt") or "shirt"
    elif label_type in FOOTWEAR_LABELS:
        fashion_meta["subtype"] = _compose_color_subtype(color, "sneakers") or "sneakers"


def build_wardrobe_tags(
    part: Dict[str, Any],
    fashion_meta: Dict[str, Any],
    base_tags: List[str],
) -> List[str]:
    """Merge heuristic, parse, and fashion metadata into stable wardrobe tags."""
    label = str(part.get("label", ""))
    preview = part.get("preview_meta") or {}
    merged = list(base_tags)
    merged.extend(part.get("preview_tags") or [])
    merged.append(f"parse:{label}")
    merged.append(f"layer-{label}")
    merged.append(f"category:{vestir_type_for_label(label)}")

    for key in ("subtype", "material", "pattern", "style", "garment_type"):
        val = fashion_meta.get(key)
        if val:
            merged.append(str(val))

    color = preview.get("primary_color")
    subtype = preview.get("subtype") or preview.get("cut")
    confidence_label = str(preview.get("confidence_label", "")).strip().lower()
    is_uncertain = bool(preview.get("is_uncertain"))
    if color:
        merged.append(color)
        merged.append(f"color:{color}")
    if confidence_label:
        merged.append(f"preview_confidence:{confidence_label}")
    if subtype and confidence_label in {"medium", "high"} and not is_uncertain:
        merged.append(str(subtype))
        merged.append(f"preview_subtype:{subtype}")

    parser_used = part.get("parser_used")
    if parser_used:
        merged.append(f"source:{parser_used}")

    source = fashion_meta.get("metadata_source", "offline")
    merged.append(f"meta:{source}")

    seen = set()
    out: List[str] = []
    for t in merged:
        if not t:
            continue
        key = str(t).strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(str(t).strip())
    return out
