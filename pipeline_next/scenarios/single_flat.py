import uuid
from pathlib import Path
from typing import Dict, Any, Optional
from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.detectors.sam2_segmenter import sam2_segmenter
from pipeline_next.analysis.gemini_analyzer import gemini_analyzer
from pipeline_next.parsing.garment_cleanup import cleanup_rgba_crop
from pipeline_next.services.storage_service import storage_service
from pipeline_next.services.vector_store import vector_store
from pipeline_next.database.storage import insert_wardrobe_item

def process_single_flat_lay(
    img_path: Path,
    scene_type: str = "flat_single",
    user_id: Optional[str] = None,
    wardrobe_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    S1 Ingestion Pipeline:
    1. Load image
    2. Detect garment bounds (YOLO)
    3. Run GrabCut boundary refinement
    4. cleanup_rgba_crop → gemini_analyzer
    5. Save to vector index & SQL database
    """
    img = storage_service.load_image(img_path)
    h, w = img.shape[:2]

    garments = yolo_detector.detect_flat_lay_garments(img)

    if not garments:
        margin_x = int(w * 0.02)
        margin_y = int(h * 0.02)
        box = [float(margin_x), float(margin_y), float(w - margin_x), float(h - margin_y)]
        polygon = [
            [box[0], box[1]],
            [box[2], box[1]],
            [box[2], box[3]],
            [box[0], box[3]]
        ]
        garment = {"box": box, "polygon": polygon, "confidence": 1.0}
    else:
        garment = max(garments, key=lambda x: (x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]))

    box = garment["box"]
    polygon = garment["polygon"]

    mask = sam2_segmenter.refine_mask_from_polygon(img, polygon)
    cropped_rgba = sam2_segmenter.extract_transparent_crop(img, mask, box)
    cleaned_rgba = cleanup_rgba_crop(cropped_rgba, label="top_garment")

    item_id = f"item_{uuid.uuid4().hex[:8]}"
    crop_path = storage_service.save_crop_rgba(cleaned_rgba, item_id)
    fashion_meta = gemini_analyzer.analyze_garment(cleaned_rgba, layer_hint="upper")

    dominant_colors = fashion_meta.get("colors", [])
    tags = list(fashion_meta.get("tags", []))
    embedding_keywords = list(fashion_meta.get("embedding_keywords", []))

    item_data = {
        "id": item_id,
        "colors": dominant_colors,
        "tags": list(set(tags + [fashion_meta.get("subtype", "garment"), fashion_meta.get("material", "cotton")])),
        "image_path": storage_service.get_relative_path(crop_path),
        "scene_type": scene_type,
        "user_id": user_id,
        "wardrobe_id": wardrobe_id or "main",
        **fashion_meta
    }

    vector_store.add_item(item_id, ", ".join(embedding_keywords))
    insert_wardrobe_item(item_id, item_data)

    return item_data
