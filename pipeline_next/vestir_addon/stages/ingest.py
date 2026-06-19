import io
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from pipeline_next.analysis.gemini_analyzer import gemini_analyzer
from pipeline_next.parsing.garment_cleanup import finalize_rgba_for_wardrobe
from pipeline_next.database.storage import apply_job_scope, insert_wardrobe_item, update_job
from pipeline_next.services.storage_service import storage_service
from pipeline_next.services.vector_store import vector_store
from pipeline_next.vestir_addon.crop_payload import load_part_crop_rgba
from pipeline_next.vestir_addon.mappers import build_advanced_tags, part_id_for
from pipeline_next.vestir_addon.taxonomy import (
    build_wardrobe_tags,
    reconcile_ingest_subtype,
    resolve_ingest_label,
    vestir_type_for_label,
)
from pipeline_next.vestir_addon.schemas import AddonJobStatus

logger = logging.getLogger("VestirAI.AddonIngest")


def _layer_hint(label_type: str) -> Optional[str]:
    if label_type in ("top_garment", "outerwear"):
        return "upper" if label_type == "top_garment" else "outerwear"
    if label_type == "bottom_garment":
        return "lower"
    if label_type in ("footwear", "left_shoe", "right_shoe"):
        return "shoes"
    if label_type == "dress":
        return "dress"
    if label_type == "hat":
        return "hat"
    return None


def _normalize_fashion_meta(fashion_meta: Dict[str, Any], label_type: str, part: Optional[Dict[str, Any]] = None) -> None:
    expected = vestir_type_for_label(label_type)
    fashion_meta["garment_type"] = expected
    fashion_meta["parse_label"] = label_type

    if part is not None:
        reconcile_ingest_subtype(label_type, part, fashion_meta)

    if label_type == "dress":
        fashion_meta["garment_type"] = "dress"
        fashion_meta["layering_role"] = "standalone"
    elif label_type == "outerwear":
        fashion_meta["garment_type"] = "outerwear"
        if fashion_meta.get("layering_role") == "standalone":
            fashion_meta["layering_role"] = "outer"


def ingest_garment_part(
    part: Dict[str, Any],
    *,
    scene_type: str = "vestir_addon",
    source_job_id: Optional[str] = None,
    extra_tags: Optional[List[str]] = None,
    item_id_prefix: str = "addon",
    preset_fashion_meta: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Shared ingestion path for addon and legacy group_photo flows."""
    if not part.get("ingest", True):
        return None

    label_type = str(part.get("label", "garment"))
    if label_type in {"bag", "accessory"}:
        return None

    rgba_rel = part.get("rgba_crop_path")
    if not rgba_rel:
        return None

    cropped_rgba = load_part_crop_rgba(part)
    if cropped_rgba is None:
        return None
    cropped_rgba = finalize_rgba_for_wardrobe(
        cropped_rgba,
        label_type,
        already_cleaned=bool(part.get("cleanup_applied")),
    )

    crop_h, crop_w = cropped_rgba.shape[:2]
    aspect_ratio = crop_h / crop_w if crop_w > 0 else 1.0
    label_type = resolve_ingest_label(part, aspect_ratio)
    part["label"] = label_type
    layer_hint = _layer_hint(label_type)
    item_id = f"{item_id_prefix}_{uuid.uuid4().hex[:8]}"
    perm_crop_path = storage_service.save_crop_rgba(cropped_rgba, item_id)

    if preset_fashion_meta is not None:
        fashion_meta = preset_fashion_meta
    else:
        fashion_meta = gemini_analyzer.analyze_garment(
            cropped_rgba,
            layer_hint=layer_hint,
            label_type=label_type,
            parse_context={
                "parse_label": label_type,
                "detected_classes": part.get("parse_detected_classes") or [],
                "confidence": part.get("confidence"),
                "pixel_area": part.get("pixel_area"),
            },
        )
    dominant_colors = fashion_meta.get("colors", [])
    tags = list(fashion_meta.get("tags", []))
    embedding_keywords = list(fashion_meta.get("embedding_keywords", []))
    tags.extend([f"layer-{label_type}", "vestir-addon"])
    if extra_tags:
        tags.extend(extra_tags)

    _normalize_fashion_meta(fashion_meta, label_type, part)

    vestir_tags = build_wardrobe_tags(part, fashion_meta, tags)
    advanced_tags = build_advanced_tags(fashion_meta)

    item_data = {
        "id": item_id,
        "colors": dominant_colors,
        "tags": vestir_tags,
        "advanced_tags": advanced_tags,
        "source_job_id": source_job_id,
        "image_path": storage_service.get_relative_path(perm_crop_path),
        "scene_type": scene_type,
        **fashion_meta,
    }

    apply_job_scope(item_data, source_job_id)
    vector_store.add_item(item_id, ", ".join(embedding_keywords))
    insert_wardrobe_item(item_id, item_data)
    return item_id


def ingest_selected_parts(
    job_id: str,
    selected_part_ids: List[str],
    job_cache: Dict[str, Any],
) -> List[str]:
    parse_result = job_cache.get("parse_result", {})
    parts = parse_result.get("parts", [])
    part_index_map = dict(job_cache.get("part_index_map", {}))
    if not part_index_map and parts:
        for idx, part in enumerate(parts):
            label = str(part.get("label", "garment"))
            part_index_map[part_id_for(label, idx)] = idx

    ingested: List[str] = []
    for part_id in selected_part_ids:
        idx = part_index_map.get(part_id)
        if idx is None or idx >= len(parts):
            logger.warning(
                "Skipping unknown selected part %s (known: %s)",
                part_id,
                list(part_index_map.keys()),
            )
            continue
        item_id = ingest_garment_part(
            parts[idx],
            scene_type="vestir_addon",
            source_job_id=job_id,
            extra_tags=["addon-confirmed"],
        )
        if item_id:
            ingested.append(item_id)

    update_job(
        job_id=job_id,
        status=AddonJobStatus.COMPLETED.value,
        result=[{"ingested_items": ingested}],
    )
    return ingested
