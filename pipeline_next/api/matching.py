from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from pipeline_next.api.deps import assert_item_owner, optional_user_id
from pipeline_next.database.storage import get_all_wardrobe_items, get_wardrobe_item
from pipeline_next.services.user_profile import get_profile, measurements_summary
from pipeline_next.services.matching import (
    search_by_text,
    search_by_similarity,
    finish_fit,
    style_outfit,
)

router = APIRouter(prefix="/api/matching", tags=["Matching"])


class TextSearchRequest(BaseModel):
    query: str
    top_k: int = 8


class SimilaritySearchRequest(BaseModel):
    item_id: str
    top_k: int = 8


class StyleRequest(BaseModel):
    prompt: str = ""
    top_k: int = 3


@router.post("/search/text")
def matching_search_text(request: TextSearchRequest) -> Dict[str, Any]:
    results = search_by_text(request.query, top_k=request.top_k)
    return {"query": request.query, "count": len(results), "results": results}


@router.post("/search/similar")
def matching_search_similar(request: SimilaritySearchRequest) -> Dict[str, Any]:
    results = search_by_similarity(request.item_id, top_k=request.top_k)
    return {"target_item_id": request.item_id, "count": len(results), "results": results}


@router.get("/finish-fit/{item_id}")
def matching_finish_fit(
    item_id: str,
    request: Request,
    wardrobe_id: Optional[str] = Query(None),
) -> Dict[str, Any]:
    user_id = optional_user_id(request)
    item = get_wardrobe_item(item_id)
    if item:
        assert_item_owner(item, user_id)
    measurements = None
    if user_id:
        measurements = measurements_summary(get_profile(user_id))
    result = finish_fit(
        item_id,
        top_k=4,
        user_id=user_id,
        wardrobe_id=wardrobe_id or (item or {}).get("wardrobe_id"),
        measurements=measurements,
    )
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@router.post("/style-outfit")
def matching_style_outfit(request: StyleRequest) -> Dict[str, Any]:
    return style_outfit(request.prompt, top_k=request.top_k)


@router.get("/complements/{category}")
def matching_complements(
    category: str,
    request: Request,
    wardrobe_id: Optional[str] = Query(None),
) -> Dict[str, Any]:
    from pipeline_next.services.matching import CATEGORY_COMPLEMENTS

    cat = category.lower().strip()
    complements = CATEGORY_COMPLEMENTS.get(cat)
    if complements is None:
        raise HTTPException(status_code=400, detail=f"Unknown category '{cat}'. Use one of: {list(CATEGORY_COMPLEMENTS.keys())}")
    items = get_all_wardrobe_items(user_id=optional_user_id(request), wardrobe_id=wardrobe_id)
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        gt = (item.get("garment_type") or "").lower()
        by_cat.setdefault(gt, []).append(item)
    result: Dict[str, List[Dict[str, Any]]] = {}
    for comp in complements:
        result[comp] = by_cat.get(comp, [])
    return {"category": cat, "complements": result}
