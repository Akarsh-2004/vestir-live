from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from pipeline_next.database.storage import get_wardrobe_item
from pipeline_next.composer.alignment import (
    aligned_path_for,
    aligned_relative_path,
    resolve_composer_category,
)
from pipeline_next.database.storage import update_wardrobe_item_alignment
from pipeline_next.composer.alignment import align_item

router = APIRouter(prefix="/api/finish-fit", tags=["Finish My Fit"])


class FinishFitRankBody(BaseModel):
    lock_item_id: str
    selected_ids: List[str] = Field(default_factory=list)
    category: Optional[str] = None
    top_k: int = 64


@router.post("/rank")
def finish_fit_rank(body: FinishFitRankBody) -> Dict[str, Any]:
    """Re-rank wardrobe candidates for the bottom drawer (ensemble-aware)."""
    from pipeline_next.services.matching import rank_finish_fit_candidates

    result = rank_finish_fit_candidates(
        body.lock_item_id,
        selected_ids=body.selected_ids,
        category=body.category,
        top_k=body.top_k,
    )
    if "error" in result:
        return {"candidates": [], "error": result["error"], "category": body.category}
    return result


@router.get("/{locked_item_id}")
def finish_fit_suggestions(locked_item_id: str) -> Dict[str, Any]:
    target = get_wardrobe_item(locked_item_id)
    if not target:
        raise HTTPException(status_code=404, detail="Locked item not found")
    from pipeline_next.services.matching import finish_fit as ff
    result = ff(locked_item_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@router.post("/lock-and-suggest")
def finish_fit_lock_suggest(body: Dict[str, Any]) -> Dict[str, Any]:
    locked_item_id = body.get("lock_item_id", "")
    if not locked_item_id:
        raise HTTPException(status_code=400, detail="lock_item_id required")
    target = get_wardrobe_item(locked_item_id)
    if not target:
        raise HTTPException(status_code=404, detail="Locked item not found")
    from pipeline_next.services.matching import finish_fit as ff
    result = ff(locked_item_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@router.post("/compose")
def finish_fit_compose(body: Dict[str, Any]) -> Dict[str, Any]:
    locked_item_id = body.get("lock_item_id", "")
    selected_ids: list = body.get("selected_ids", [])
    if not locked_item_id:
        raise HTTPException(status_code=400, detail="lock_item_id required")
    all_ids = [locked_item_id] + selected_ids
    layers: Dict[str, Optional[Dict[str, Any]]] = {}
    for item_id in all_ids:
        item = get_wardrobe_item(item_id)
        if not item:
            continue
        cat = resolve_composer_category(item.get("garment_type"), item.get("subtype"))
        if not cat:
            continue
        aligned = aligned_path_for(item_id)
        if not aligned.exists():
            try:
                align_item(item)
            except Exception:
                continue
        layers[cat] = {
            "id": item_id,
            "aligned_url": aligned_relative_path(item_id),
            "category": cat,
            "name": f"{item.get('brand') or ''} {item.get('subtype') or cat}".strip(),
        }
    return {
        "locked_item_id": locked_item_id,
        "layers": layers,
        "all_selected_ids": all_ids,
        "message": "Outfit composed. Layers ready for rendering." if layers else "No composable layers found.",
    }
