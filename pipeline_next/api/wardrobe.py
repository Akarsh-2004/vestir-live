from fastapi import APIRouter, HTTPException, Query, Request
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from pipeline_next.api.deps import assert_item_owner, optional_user_id, require_user_id
from pipeline_next.database.storage import (
    get_all_wardrobe_items,
    get_wardrobe_item,
    delete_wardrobe_item,
    update_wardrobe_item_details,
)
from pipeline_next.analysis.oklch_scorer import score_color_harmony
from pipeline_next.services.vector_store import vector_store

router = APIRouter(prefix="/api/wardrobe", tags=["Wardrobe"])


class WardrobeItemUpdateBody(BaseModel):
    garment_type: Optional[str] = None
    subtype: Optional[str] = None
    brand: Optional[str] = None
    material: Optional[str] = None
    pattern: Optional[str] = None
    fit: Optional[str] = None
    style: Optional[str] = None
    occasion: Optional[str] = None
    season: Optional[str] = None
    composer_category: Optional[str] = None
    tags: Optional[List[str]] = Field(default=None)


@router.get("")
def browse_wardrobe(
    request: Request,
    category: Optional[str] = None,
    search: Optional[str] = None,
    wardrobe_id: Optional[str] = Query(None),
):
    """
    Returns ingested wardrobe items for the signed-in user and active closet folder.
    """
    user_id = optional_user_id(request)
    items = get_all_wardrobe_items(user_id=user_id, wardrobe_id=wardrobe_id)
    
    if category and category.lower() != "all":
        from pipeline_next.composer.alignment import resolve_composer_category

        cat = category.lower()
        if cat == "hat":
            items = [
                i for i in items
                if resolve_composer_category(
                    i.get("garment_type"), i.get("subtype")
                ) == "hat"
            ]
        else:
            items = [i for i in items if i.get("garment_type", "").lower() == cat]
        
    if search:
        query = search.lower()
        filtered = []
        for i in items:
            tags_match = any(query in t.lower() for t in i.get("tags", []))
            brand_match = query in i.get("brand", "").lower() if i.get("brand") else False
            subtype_match = query in i.get("subtype", "").lower() if i.get("subtype") else False
            style_match = query in i.get("style", "").lower() if i.get("style") else False
            
            if tags_match or brand_match or subtype_match or style_match:
                filtered.append(i)
        items = filtered
        
    return {"items": items, "wardrobe_id": wardrobe_id, "user_id": user_id}

@router.get("/{item_id}")
def get_item(item_id: str, request: Request):
    """Returns a single wardrobe item by ID."""
    item = get_wardrobe_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    assert_item_owner(item, optional_user_id(request))
    return {"item": item}


@router.patch("/{item_id}")
def update_item(item_id: str, body: WardrobeItemUpdateBody, request: Request):
    """Update editable wardrobe metadata after ingest."""
    user_id = optional_user_id(request)
    item = get_wardrobe_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    assert_item_owner(item, user_id)

    payload = body.model_dump(exclude_unset=True)
    if not payload:
        raise HTTPException(status_code=400, detail="No fields to update")

    update_wardrobe_item_details(item_id, payload)
    updated = get_wardrobe_item(item_id)
    return {"item": updated, "success": True}


@router.delete("/{item_id}")
def delete_item(item_id: str, request: Request):
    """Deletes an item from the database and vector storage."""
    user_id = optional_user_id(request)
    item = get_wardrobe_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    assert_item_owner(item, user_id)
        
    delete_wardrobe_item(item_id, user_id=user_id)
    vector_store.delete_item(item_id)
    
    try:
        from pipeline_next.config import settings
        full_path = settings.base_dir / item["image_path"]
        if full_path.exists():
            full_path.unlink()
    except Exception:
        pass
        
    return {"success": True, "message": "Item successfully deleted."}

@router.get("/{item_id}/harmony")
def calculate_item_harmony(item_id: str, request: Request):
    """Compares OKLCH color harmony against other items in the user's closet."""
    user_id = optional_user_id(request)
    target = get_wardrobe_item(item_id)
    if not target:
        raise HTTPException(status_code=404, detail="Item not found")
    assert_item_owner(target, user_id)
        
    all_items = get_all_wardrobe_items(user_id=user_id, wardrobe_id=target.get("wardrobe_id"))
    harmony_results = []
    
    for item in all_items:
        if item["id"] == item_id:
            continue
            
        score = score_color_harmony(target["colors"], item["colors"])
        
        harmony_results.append({
            "item": item,
            "harmony_score": score,
            "match_status": "highly_harmonious" if score >= 0.85 else ("compatible" if score >= 0.70 else "contrasting")
        })
        
    harmony_results.sort(key=lambda x: x["harmony_score"], reverse=True)
    
    return {
        "target_item": target,
        "matches": harmony_results
    }

@router.get("/{item_id}/similar")
def find_visually_similar_items(item_id: str, request: Request, limit: int = 6):
    """Vector search limited to the owner's wardrobe."""
    user_id = optional_user_id(request)
    target = get_wardrobe_item(item_id)
    if not target:
        raise HTTPException(status_code=404, detail="Item not found")
    assert_item_owner(target, user_id)
        
    emb = vector_store.embeddings.get(item_id)
    if not emb:
        return {"target_item": target, "matches": []}
        
    search_results = vector_store.search(emb, top_k=limit + 1)
    
    matches = []
    for match_id, score in search_results:
        if match_id == item_id:
            continue
            
        match_item = get_wardrobe_item(match_id)
        if not match_item:
            continue
        if user_id and match_item.get("user_id") and match_item.get("user_id") != user_id:
            continue
        matches.append({
            "item": match_item,
            "similarity_score": float(round(score, 3))
        })
            
    return {
        "target_item": target,
        "matches": matches[:limit]
    }

@router.post("/auto-style")
def auto_style_mannequin(request: Request, wardrobe_id: Optional[str] = Query(None)):
    """Gemini outfit suggestion for the user's closet."""
    from pipeline_next.analysis.gemini_client import gemini_client
    user_id = optional_user_id(request)
    items = get_all_wardrobe_items(user_id=user_id, wardrobe_id=wardrobe_id)
    result = gemini_client.generate_perfect_outfit(items)
    return result
