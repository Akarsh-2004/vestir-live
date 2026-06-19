"""Ensemble-aware outfit compatibility (ported from Vestir FinishMyFit Swift logic).

Scores blend anchor↔candidate harmony with how well the candidate fits pieces
already on the mannequin (60% anchor / 40% ensemble average).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from pipeline_next.analysis.oklch_scorer import rgb_to_oklch

# Guidance tiers (match iOS EnsembleCompatibilityService thresholds).
_GUIDANCE_STRONG = 82
_GUIDANCE_WORKS = 62


def _primary_oklch(colors: List[Dict[str, Any]]) -> Tuple[float, float, float]:
    if not colors:
        return 0.55, 0.12, 20.0
    top = colors[0]
    oklch = top.get("oklch")
    if isinstance(oklch, (list, tuple)) and len(oklch) >= 3:
        return float(oklch[0]), float(oklch[1]), float(oklch[2])
    rgb = top.get("rgb") or [128, 128, 128]
    return rgb_to_oklch((int(rgb[0]), int(rgb[1]), int(rgb[2])))


def _hue_delta(a: float, b: float) -> float:
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def oklch_match_metrics(anchor_colors: List[Dict[str, Any]], candidate_colors: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute OKLCH-aware color compatibility details used by FMF ranking."""
    l1, c1, h1 = _primary_oklch(anchor_colors)
    l2, c2, h2 = _primary_oklch(candidate_colors)
    hue_diff = _hue_delta(h1, h2)
    lightness_gap = abs(l1 - l2)
    chroma_gap = abs(c1 - c2)
    # Lightweight CIE-like distance in OKLCH axes (hue normalized to 180deg arc).
    distance = math.sqrt((lightness_gap * 1.7) ** 2 + (chroma_gap * 2.2) ** 2 + (hue_diff / 180.0) ** 2)
    score = max(0.0, min(1.0, 1.0 - distance / 1.8))

    relation = "balanced"
    if hue_diff < 18:
        relation = "monochromatic"
    elif 22 <= hue_diff <= 65:
        relation = "analogous"
    elif 104 <= hue_diff <= 136:
        relation = "triadic"
    elif 164 <= hue_diff <= 196:
        relation = "complementary"

    # Neutral-toned pieces are broadly compatible despite hue.
    if c1 < 0.05 or c2 < 0.05:
        score = max(score, 0.9)
        relation = "neutral-friendly"

    return {
        "score": score,
        "distance": distance,
        "hue_delta": hue_diff,
        "lightness_gap": lightness_gap,
        "chroma_gap": chroma_gap,
        "relation": relation,
    }


def color_harmony_points(anchor_colors: List[Dict[str, Any]], candidate_colors: List[Dict[str, Any]]) -> int:
    """Hue-based harmony score (0–40), enriched with OKLCH distance confidence."""
    l1, c1, h1 = _primary_oklch(anchor_colors)
    l2, c2, h2 = _primary_oklch(candidate_colors)
    diff = _hue_delta(h1, h2)

    legacy = 20
    if c1 < 0.15 or c2 < 0.15:
        legacy = 38
    elif diff < 15:
        legacy = 32
    elif 165 <= diff <= 195:
        legacy = 40
    elif diff <= 40:
        legacy = 35
    elif 110 <= diff <= 130:
        legacy = 30
    elif 60 <= diff <= 160 and c1 > 0.45 and c2 > 0.45:
        legacy = 5

    oklch_bonus = int(round(oklch_match_metrics(anchor_colors, candidate_colors)["score"] * 6))
    return max(0, min(40, legacy + oklch_bonus - 3))


def _formality_level(item: Dict[str, Any]) -> int:
    text = " ".join(
        str(item.get(k) or "")
        for k in ("style", "occasion", "archetype", "subtype")
    ).lower()
    if any(k in text for k in ("formal", "evening", "black tie", "gala")):
        return 5
    if any(k in text for k in ("smart", "business", "office", "work")):
        return 4
    if any(k in text for k in ("street", "urban", "sport")):
        return 2
    return 3


def formality_points(anchor: Dict[str, Any], candidate: Dict[str, Any]) -> int:
    gap = abs(_formality_level(anchor) - _formality_level(candidate))
    if gap == 0:
        return 30
    if gap == 1:
        return 25
    if gap == 2:
        return 15
    return 0


def _season_tokens(item: Dict[str, Any]) -> set[str]:
    raw = item.get("season") or ""
    if isinstance(raw, list):
        return {str(s).lower().strip() for s in raw if s}
    text = str(raw).lower()
    found = {s for s in ("spring", "summer", "autumn", "fall", "winter") if s in text}
    if "fall" in found:
        found.add("autumn")
    return found or {"spring", "summer", "autumn"}


def season_points(anchor: Dict[str, Any], candidate: Dict[str, Any]) -> int:
    left = _season_tokens(anchor)
    right = _season_tokens(candidate)
    if left & right:
        return 20
    adjacent = (
        {"spring", "summer"},
        {"summer", "autumn"},
        {"autumn", "winter"},
        {"winter", "spring"},
    )
    for pair in adjacent:
        if (left & pair) and (right & pair):
            return 15
    for a in left:
        for b in right:
            if {a, b} in adjacent or {a, b.replace("fall", "autumn")} in adjacent:
                return 15
    return 5


def anchor_compatibility(anchor: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    color_pts = color_harmony_points(anchor.get("colors", []), candidate.get("colors", []))
    form_pts = formality_points(anchor, candidate)
    season_pts = season_points(anchor, candidate)
    oklch = oklch_match_metrics(anchor.get("colors", []), candidate.get("colors", []))
    total = color_pts + form_pts + season_pts
    return {
        "points": total,
        "color_points": color_pts,
        "formality_points": form_pts,
        "season_points": season_pts,
        "oklch_score": round(float(oklch["score"]), 3),
        "oklch_distance": round(float(oklch["distance"]), 3),
        "oklch_relation": str(oklch["relation"]),
    }


def dynamic_compatibility(
    anchor: Dict[str, Any],
    candidate: Dict[str, Any],
    ensemble: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Blend anchor score with ensemble-aware re-ranking."""
    base = anchor_compatibility(anchor, candidate)
    others = [
        e
        for e in ensemble
        if str(e.get("id")) not in (str(anchor.get("id")), str(candidate.get("id")))
    ]
    if not others:
        pts = base["points"]
    else:
        ens_scores = [anchor_compatibility(e, candidate)["points"] for e in others]
        ens_avg = sum(ens_scores) / max(len(ens_scores), 1)
        pts = int(base["points"] * 0.6 + ens_avg * 0.4)

    label, tier = guidance_for(pts)
    return {
        **base,
        "points": pts,
        "guidance_label": label,
        "guidance_tier": tier,
    }


def guidance_for(points: int) -> Tuple[str, str]:
    if points >= _GUIDANCE_STRONG:
        return "Strong match", "strong"
    if points >= _GUIDANCE_WORKS:
        return "Works", "works"
    return "Needs care", "care"


def guidance_color(tier: str) -> str:
    if tier == "strong":
        return "#22c55e"
    if tier == "works":
        return "#f97316"
    return "#ef4444"
