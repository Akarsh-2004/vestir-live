from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from pipeline.database.storage import get_all_wardrobe_items, get_wardrobe_item
from pipeline.services.matching import (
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
def matching_finish_fit(item_id: str) -> Dict[str, Any]:
    result = finish_fit(item_id, top_k=4)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@router.post("/style-outfit")
def matching_style_outfit(request: StyleRequest) -> Dict[str, Any]:
    return style_outfit(request.prompt, top_k=request.top_k)


@router.get("/complements/{category}")
def matching_complements(category: str) -> Dict[str, Any]:
    from pipeline.services.matching import CATEGORY_COMPLEMENTS

    cat = category.lower().strip()
    complements = CATEGORY_COMPLEMENTS.get(cat)
    if complements is None:
        raise HTTPException(status_code=400, detail=f"Unknown category '{cat}'. Use one of: {list(CATEGORY_COMPLEMENTS.keys())}")
    items = get_all_wardrobe_items()
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        gt = (item.get("garment_type") or "").lower()
        by_cat.setdefault(gt, []).append(item)
    result: Dict[str, List[Dict[str, Any]]] = {}
    for comp in complements:
        result[comp] = by_cat.get(comp, [])
    return {"category": cat, "complements": result}
