from __future__ import annotations

import json
import urllib.request
import base64
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pipeline_next.config import settings
from pipeline_next.analysis.oklch_scorer import score_color_harmony
from pipeline_next.services.vector_store import vector_store
from pipeline_next.database.storage import get_all_wardrobe_items, get_wardrobe_item
from pipeline_next.services.ensemble_matching import dynamic_compatibility, guidance_color, oklch_match_metrics
from pipeline_next.composer.alignment import resolve_composer_category

CATEGORY_COMPLEMENTS = {
    "top": ["bottom", "shoes", "hat"],
    "bottom": ["top", "shoes", "hat"],
    "shoes": ["top", "bottom", "hat"],
    "outerwear": ["bottom", "shoes", "hat"],
    "accessory": ["top", "bottom", "shoes"],
    "hat": ["top", "bottom", "shoes"],
}

GARMENT_TYPE_ORDER = ["hat", "top", "outerwear", "bottom", "shoes", "accessory"]

GEMINI_API_HOST = "https://generativelanguage.googleapis.com"


def _gemini_api_key() -> str:
    return settings.gemini_api_key or ""


def _category_of(item: Dict[str, Any]) -> str:
    return (item.get("garment_type") or "").lower()


def _subtype_of(item: Dict[str, Any]) -> str:
    return (item.get("subtype") or "").lower()


def _item_name(item: Dict[str, Any]) -> str:
    brand = item.get("brand") or "Brand"
    subtype = item.get("subtype") or _category_of(item) or "item"
    return f"{brand} {subtype}"


def _category_compatible(a_cat: str, b_cat: str) -> bool:
    if a_cat == b_cat:
        return False
    complements = CATEGORY_COMPLEMENTS.get(a_cat, [])
    return b_cat in complements


def _call_gemini_embed_text(text: str) -> Optional[List[float]]:
    key = _gemini_api_key()
    if not key:
        return None
    url = f"{GEMINI_API_HOST}/v1beta/models/text-embedding-004:embedContent?key={key}"
    payload = {"model": "models/text-embedding-004", "content": {"parts": [{"text": text}]}}
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            return data.get("embedding", {}).get("values")
    except Exception:
        return None


def search_by_text(query: str, top_k: int = 8) -> List[Dict[str, Any]]:
    items = get_all_wardrobe_items()
    if not items:
        return []

    query_lower = query.lower()
    query_terms = set(query_lower.split())

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for item in items:
        score = 0.0
        haystack = " ".join(str(v).lower() for v in [
            item.get("subtype", ""),
            item.get("brand", ""),
            item.get("style", ""),
            item.get("material", ""),
            item.get("occasion", ""),
            item.get("archetype", ""),
            " ".join(item.get("tags", [])),
        ])
        if query_lower in haystack:
            score += 0.6
        term_matches = sum(1 for t in query_terms if t in haystack)
        if term_matches:
            score += min(0.3, term_matches * 0.1)
        color_names = [str(c.get("rgb")) for c in item.get("colors", [])]
        if any(q in " ".join(color_names).lower() for q in query_terms):
            score += 0.1
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"item": item, "score": round(s, 3), "match_type": "text"} for s, item in scored[:top_k]]


def search_by_similarity(item_id: str, top_k: int = 8) -> List[Dict[str, Any]]:
    items = get_all_wardrobe_items()
    target = get_wardrobe_item(item_id)
    if not target or not items:
        return []

    target_cat = _category_of(target)
    target_emb = vector_store.embeddings.get(item_id)
    target_colors = target.get("colors", [])

    scored: List[Tuple[float, Dict[str, Any], str]] = []
    for item in items:
        if item["id"] == item_id:
            continue
        combined = 0.0
        reasons: List[str] = []

        vec_score = 0.0
        if target_emb:
            emb = vector_store.embeddings.get(item["id"])
            if emb:
                q = np.array(target_emb, dtype=np.float32)
                c = np.array(emb, dtype=np.float32)
                nq, nc = np.linalg.norm(q), np.linalg.norm(c)
                if nq > 0 and nc > 0:
                    vec_score = float(np.dot(q, c) / (nq * nc))
        combined += vec_score * 0.35
        if vec_score > 0.3:
            reasons.append(f"vector={vec_score:.2f}")

        cat_score = 1.0 if _category_compatible(target_cat, _category_of(item)) else 0.0
        combined += cat_score * 0.25

        color_score = score_color_harmony(target_colors, item.get("colors", []))
        combined += color_score * 0.25
        if color_score > 0.8:
            reasons.append(f"color={color_score:.2f}")

        combined += 0.15
        scored.append((combined, item, "; ".join(reasons)))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {"item": item, "score": round(s, 3), "match_type": "hybrid", "reasons": r}
        for s, item, r in scored[:top_k]
    ]


def _enrich_suggestion(
    anchor: Dict[str, Any],
    item: Dict[str, Any],
    ensemble: List[Dict[str, Any]],
    combined: float,
    *,
    color_score: float,
    style_match: bool,
) -> Dict[str, Any]:
    compat = dynamic_compatibility(anchor, item, ensemble)
    return {
        "item": item,
        "score": round(combined, 3),
        "color_harmony": round(color_score, 3),
        "style_match": style_match,
        "points": compat["points"],
        "color_points": compat["color_points"],
        "formality_points": compat["formality_points"],
        "season_points": compat["season_points"],
        "guidance_label": compat["guidance_label"],
        "guidance_tier": compat["guidance_tier"],
        "guidance_color": guidance_color(compat["guidance_tier"]),
        "oklch_score": compat.get("oklch_score"),
        "oklch_distance": compat.get("oklch_distance"),
        "oklch_relation": compat.get("oklch_relation"),
    }


def rank_finish_fit_candidates(
    locked_item_id: str,
    *,
    selected_ids: Optional[List[str]] = None,
    category: Optional[str] = None,
    top_k: int = 64,
) -> Dict[str, Any]:
    """Dynamic drawer ranking: re-scores all closet items for the bottom sheet."""
    anchor = get_wardrobe_item(locked_item_id)
    if not anchor:
        return {"error": "Item not found", "candidates": []}

    selected_ids = selected_ids or []
    ensemble: List[Dict[str, Any]] = [anchor]
    for sid in selected_ids:
        if sid == locked_item_id:
            continue
        row = get_wardrobe_item(sid)
        if row:
            ensemble.append(row)

    occupied_slot_by_id: Dict[str, str] = {}
    for row in ensemble:
        rid = str(row.get("id") or "")
        if not rid:
            continue
        slot = resolve_composer_category(
            row.get("garment_type") if isinstance(row.get("garment_type"), str) else None,
            row.get("subtype") if isinstance(row.get("subtype"), str) else None,
        )
        if slot:
            occupied_slot_by_id[rid] = slot

    pool: List[Tuple[str, Dict[str, Any]]] = []
    for item in get_all_wardrobe_items():
        item_id = str(item.get("id") or "")
        if not item_id:
            continue
        slot = resolve_composer_category(
            item.get("garment_type") if isinstance(item.get("garment_type"), str) else None,
            item.get("subtype") if isinstance(item.get("subtype"), str) else None,
        )
        if slot is None:
            continue
        if category and slot != category.lower().strip():
            continue
        used_slot = occupied_slot_by_id.get(item_id)
        if used_slot is not None and used_slot != slot:
            continue
        pool.append((slot, item))

    target_emb = vector_store.embeddings.get(locked_item_id)
    ranked: List[Dict[str, Any]] = []
    for slot, item in pool:
        vec_score = 0.0
        if target_emb:
            emb = vector_store.embeddings.get(item["id"])
            if emb:
                q = np.array(target_emb, dtype=np.float32)
                c = np.array(emb, dtype=np.float32)
                nq, nc = np.linalg.norm(q), np.linalg.norm(c)
                if nq > 0 and nc > 0:
                    vec_score = float(np.dot(q, c) / (nq * nc))
        color_score = score_color_harmony(anchor.get("colors", []), item.get("colors", []))
        oklch = oklch_match_metrics(anchor.get("colors", []), item.get("colors", []))
        style_match = (item.get("style") == anchor.get("style")) and bool(anchor.get("style"))
        combined = (
            vec_score * 0.25
            + color_score * 0.30
            + float(oklch.get("score", 0.5)) * 0.25
            + (0.15 if style_match else 0.0)
            + 0.05
        )
        row = _enrich_suggestion(
            anchor,
            item,
            ensemble,
            combined,
            color_score=color_score,
            style_match=style_match,
        )
        row["slot"] = slot
        ranked.append(row)

    ranked.sort(key=lambda x: (x["points"], x["score"]), reverse=True)
    cap = top_k if top_k > 0 else len(ranked)
    return {
        "locked_item_id": locked_item_id,
        "category": category,
        "ensemble_ids": [e["id"] for e in ensemble],
        "total_pool": len(pool),
        "candidates": ranked[:cap],
    }


def finish_fit(
    locked_item_id: str,
    top_k: int = 4,
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
    measurements: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    target = get_wardrobe_item(locked_item_id)
    if not target:
        return {"error": "Item not found", "suggestions": []}

    target_cat = _category_of(target)
    complements = CATEGORY_COMPLEMENTS.get(target_cat, [])
    all_items = get_all_wardrobe_items(user_id=user_id, wardrobe_id=wardrobe_id)
    suggestions: Dict[str, List[Dict[str, Any]]] = {}

    items_by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for item in all_items:
        if item["id"] == locked_item_id:
            continue
        cat = _category_of(item)
        items_by_cat.setdefault(cat, []).append(item)

    target_emb = vector_store.embeddings.get(locked_item_id)

    for comp_cat in complements:
        pool = items_by_cat.get(comp_cat, [])
        cat_suggestions = []
        for item in pool:
            combined = 0.0

            vec_score = 0.0
            if target_emb:
                emb = vector_store.embeddings.get(item["id"])
                if emb:
                    q = np.array(target_emb, dtype=np.float32)
                    c = np.array(emb, dtype=np.float32)
                    nq, nc = np.linalg.norm(q), np.linalg.norm(c)
                    if nq > 0 and nc > 0:
                        vec_score = float(np.dot(q, c) / (nq * nc))
            combined += vec_score * 0.3

            color_score = score_color_harmony(target.get("colors", []), item.get("colors", []))
            oklch = oklch_match_metrics(target.get("colors", []), item.get("colors", []))
            combined += color_score * 0.30
            combined += float(oklch.get("score", 0.5)) * 0.25

            style_match = 1.0 if (item.get("style") == target.get("style")) else 0.0
            combined += style_match * 0.15

            combined += 0.05

            cat_suggestions.append(
                _enrich_suggestion(
                    target,
                    item,
                    [target],
                    combined,
                    color_score=color_score,
                    style_match=style_match > 0.5,
                )
            )

        cat_suggestions.sort(key=lambda x: (x["points"], x["score"]), reverse=True)
        suggestions[comp_cat] = cat_suggestions[:top_k]

    style_name = None
    explanation = None
    key = _gemini_api_key()
    if key and target.get("style"):
        try:
            _, gemini_result = _call_gemini_style_name(target, suggestions, measurements=measurements)
            if gemini_result:
                style_name = gemini_result.get("style_name")
                explanation = gemini_result.get("explanation")
        except Exception:
            pass

    if not style_name:
        style_name = f"Coordinate with {_item_name(target)}"
        explanation = (
            f"Items ranked by OKLCH color harmony, vector similarity, and style compatibility "
            f"with your {_item_name(target)}. Connect a Gemini API key for AI styling suggestions."
        )

    payload: Dict[str, Any] = {
        "locked_item": target,
        "style_name": style_name,
        "explanation": explanation,
        "suggestions": suggestions,
    }
    if measurements:
        payload["measurements_used"] = measurements
    return payload


def _call_gemini_style_name(
    target: Dict[str, Any],
    suggestions: Dict[str, List[Dict[str, Any]]],
    measurements: Optional[Dict[str, str]] = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    key = _gemini_api_key()
    if not key:
        return False, None
    summary: Dict[str, List[str]] = {}
    for cat, items in suggestions.items():
        summary[cat] = [
            f"{_item_name(s['item'])} ({s['item'].get('style', 'casual')}, {s['item'].get('material', 'cotton')})"
            for s in items[:2]
        ]
    fit_note = ""
    if measurements:
        fit_note = f" User body measurements (cm): {json.dumps(measurements)}. Factor fit and proportion into the styling advice."
    prompt = f"""
    The user has locked a {_item_name(target)} ({target.get('style', 'casual')}, {target.get('material', 'cotton')})
    and needs to complete their outfit. Available complementary items: {json.dumps(summary)}.{fit_note}
    Suggest a style name and explain why these pieces work together.
    Return JSON: {{"style_name": "...", "explanation": "..."}}
    Do NOT use markdown code blocks. Return ONLY the JSON object.
    """
    url = settings.gemini_generate_content_url(key)
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read())
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text.startswith("```"):
                lines = text.split("\n")
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].strip() == "```":
                    lines = lines[:-1]
                text = "\n".join(lines).strip()
            return True, json.loads(text)
    except Exception:
        return False, None


def style_outfit(style_prompt: str, top_k: int = 3) -> Dict[str, Any]:
    items = get_all_wardrobe_items()
    if not items:
        return {"error": "Wardrobe is empty", "outfit": {}}

    items_by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        cat = _category_of(item)
        if cat in CATEGORY_COMPLEMENTS:
            items_by_cat.setdefault(cat, []).append(item)

    target_cats = ["top", "bottom", "shoes"]
    chosen: Dict[str, Dict[str, Any]] = {}
    text_results = search_by_text(style_prompt, top_k=top_k * 2) if style_prompt else []

    for cat in target_cats:
        pool = items_by_cat.get(cat, [])
        if not pool:
            continue
        best = None
        best_score = -1
        for item in pool:
            score = 0.0
            for tr in text_results:
                if tr["item"]["id"] == item["id"]:
                    score = tr["score"]
                    break
            score += 0.5
            if score > best_score:
                best_score = score
                best = item
        if best:
            chosen[cat] = best

    style_name = f"{style_prompt.title()} Style" if style_prompt else "Curated Outfit"
    explanation = (
        f"Selected {len(chosen)} items matching '{style_prompt or 'balanced'}'. "
        "Connect Gemini API key for enhanced styling."
    )

    return {
        "style_name": style_name,
        "explanation": explanation,
        "outfit": chosen,
    }
