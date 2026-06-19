import logging
from typing import Any, Dict, List

from pipeline_next.database.storage import update_job
from pipeline_next.vestir_addon.mappers import map_part_to_garment_card, part_id_for
from pipeline_next.vestir_addon.taxonomy import enrich_part
from pipeline_next.vestir_addon.schemas import AddonJobStatus
from pipeline_next.vestir_addon.staging_store import (
    clear_addon_job_cache,
    get_addon_job_cache,
    touch_addon_job_cache,
)
from pipeline_next.vestir_addon.stages.ingest import ingest_selected_parts

logger = logging.getLogger("VestirAI.AddonReview")


def confirm_garments(job_id: str, selected_part_ids: List[str]) -> Dict[str, Any]:
    """Stage 3: ingest only user-selected garment parts."""
    job_cache = get_addon_job_cache(job_id)
    if not job_cache:
        raise ValueError(
            f"Upload session expired for job {job_id}. Please upload the photo again."
        )

    if not job_cache.get("parse_result"):
        raise ValueError("Garment parse preview not available; run parse first")

    update_job(job_id=job_id, status=AddonJobStatus.ENRICHING.value)

    ingested_ids = ingest_selected_parts(job_id, selected_part_ids, job_cache)

    if not ingested_ids:
        raise ValueError(
            "No garments could be saved from your selection. "
            "Try selecting different items or upload the photo again."
        )

    clear_addon_job_cache(job_id)

    return {
        "job_id": job_id,
        "status": AddonJobStatus.COMPLETED,
        "ingested_item_ids": ingested_ids,
    }


def reparse_part(job_id: str, part_id: str) -> Dict[str, Any]:
    """Re-run preview classification council for one staged part."""
    job_cache = get_addon_job_cache(job_id)
    if not job_cache:
        raise ValueError(
            f"Upload session expired for job {job_id}. Please upload the photo again."
        )
    parse_result = job_cache.get("parse_result")
    if not isinstance(parse_result, dict):
        raise ValueError("Garment parse preview not available; run parse first")

    parts = parse_result.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("No parsed garments available for re-analysis")

    part_index_map = dict(job_cache.get("part_index_map", {}))
    if not part_index_map:
        for idx, part in enumerate(parts):
            label = str(part.get("label", "garment"))
            part_index_map[part_id_for(label, idx)] = idx

    idx = part_index_map.get(part_id)
    if idx is None and part_id.startswith("part_"):
        suffix = part_id.removeprefix("part_")
        if suffix.isdigit():
            idx = int(suffix)
        elif "_" in suffix:
            index_token = suffix.split("_", 1)[0]
            if index_token.isdigit():
                idx = int(index_token)
    if idx is None or idx < 0 or idx >= len(parts):
        raise ValueError(
            f"Unknown garment part id: {part_id}. "
            "The upload session may have expired — please upload the photo again."
        )

    refreshed_part = enrich_part(dict(parts[idx]))
    parts[idx] = refreshed_part
    parse_result["parts"] = parts
    job_cache["parse_result"] = parse_result
    part_index_map[part_id] = idx
    job_cache["part_index_map"] = part_index_map
    touch_addon_job_cache(job_id, job_cache)

    card = map_part_to_garment_card(refreshed_part, idx)
    if card is None:
        raise ValueError("Garment could not be re-analyzed")
    card.part_id = part_id

    return {
        "job_id": job_id,
        "status": AddonJobStatus.REQUIRES_GARMENT_REVIEW,
        "garment": card,
    }
