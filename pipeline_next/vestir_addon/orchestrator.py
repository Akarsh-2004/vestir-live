import logging
from pathlib import Path
from typing import Any, Dict, Optional  # noqa: F401 - Optional used in start_upload signature

from pipeline_next.database.storage import get_job
from pipeline_next.vestir_addon.staging_store import get_addon_job_cache
from pipeline_next.vestir_addon.schemas import AddonJobResponse, AddonJobStatus
from pipeline_next.vestir_addon.stages.analyze import (
    begin_upload,
    run_analyze_for_job,
    select_person,
)
from pipeline_next.vestir_addon.live_scan_service import LiveScanOrchestratorMixin
from pipeline_next.vestir_addon.stages.parse import parse_flat_lay_garments, parse_person_garments
from pipeline_next.vestir_addon.stages.review import confirm_garments, reparse_part

logger = logging.getLogger("VestirAI.AddonOrchestrator")


class VestirAddonOrchestrator(LiveScanOrchestratorMixin):
    def start_upload(
        self,
        img_path: Path,
        user_id: Optional[str] = None,
        wardrobe_id: Optional[str] = None,
    ) -> str:
        """Register upload and return job id immediately (no YOLO on request thread)."""
        return begin_upload(img_path, user_id=user_id, wardrobe_id=wardrobe_id)

    def process_upload_pipeline(self, job_id: str) -> None:
        """Analyze then parse in a worker thread — safe for long-running ML."""
        from pipeline_next.database.storage import update_job

        try:
            result = run_analyze_for_job(job_id)
            status = result.get("status")
            if status == AddonJobStatus.FAILED:
                logger.warning(
                    "Addon analyze failed for job %s: %s",
                    job_id,
                    result.get("error", "unknown"),
                )
                return
            if status == AddonJobStatus.PARSING:
                cache = get_addon_job_cache(job_id) or {}
                upload_mode = result.get("upload_mode") or cache.get("upload_mode")
                if upload_mode == "flat_lay":
                    logger.info("Addon auto-parse flat-lay starting for job %s", job_id)
                    self.run_parse_flat(job_id)
                    return
                person_idx = result.get("auto_person_idx")
                if person_idx is None:
                    person_idx = cache.get("person_idx")
                if person_idx is None:
                    raise ValueError("Person not selected for addon job")
                logger.info("Addon auto-parse starting for job %s person %s", job_id, person_idx)
                self.run_parse(job_id, person_idx)
        except Exception as exc:
            logger.exception("Addon upload pipeline failed for job %s", job_id)
            update_job(job_id=job_id, status=AddonJobStatus.FAILED.value, error=str(exc))

    def run_parse_flat(self, job_id: str) -> Dict[str, Any]:
        """Flat-lay CV parse when no person is present in the upload."""
        try:
            return parse_flat_lay_garments(job_id)
        except Exception as exc:
            logger.exception("Addon flat-lay parse failed for job %s", job_id)
            from pipeline_next.database.storage import update_job

            update_job(job_id=job_id, status=AddonJobStatus.FAILED.value, error=str(exc))
            raise

    def run_parse(self, job_id: str, person_idx: Optional[int] = None) -> Dict[str, Any]:
        """Worn-outfit Gemini parse — must not block the HTTP upload response."""
        try:
            return parse_person_garments(job_id, person_idx=person_idx)
        except Exception as exc:
            logger.exception("Addon parse failed for job %s", job_id)
            from pipeline_next.database.storage import update_job

            update_job(job_id=job_id, status=AddonJobStatus.FAILED.value, error=str(exc))
            raise

    def select_person(
        self,
        job_id: str,
        person_idx: Optional[int] = None,
        click_x: Optional[float] = None,
        click_y: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Record person selection; parsing runs in a background task."""
        return select_person(job_id, person_idx=person_idx, click_x=click_x, click_y=click_y)

    def parse(self, job_id: str) -> Dict[str, Any]:
        cache = get_addon_job_cache(job_id) or {}
        return parse_person_garments(job_id, person_idx=cache.get("person_idx"))

    def confirm(self, job_id: str, selected_part_ids: list) -> Dict[str, Any]:
        return confirm_garments(job_id, selected_part_ids)

    def reparse_part(self, job_id: str, part_id: str) -> Dict[str, Any]:
        return reparse_part(job_id, part_id)

    def get_job(self, job_id: str) -> AddonJobResponse:
        db_job = get_job(job_id)
        cache = get_addon_job_cache(job_id)

        status = AddonJobStatus.QUEUED
        error = None
        scene_type = "vestir_addon"
        ingested: Optional[list] = None

        if db_job:
            try:
                status = AddonJobStatus(db_job.get("status", "queued"))
            except ValueError:
                status = AddonJobStatus.QUEUED
            error = db_job.get("error")
            scene_type = db_job.get("scene_type") or scene_type
            if db_job.get("result"):
                res = db_job["result"]
                if isinstance(res, list) and res:
                    ingested = res[0].get("ingested_items")

        people = None
        image_url = None
        width = None
        height = None
        garments = None
        cutout_url = None

        if cache:
            width = cache.get("width")
            height = cache.get("height")
            display_path = cache.get("display_path")
            if display_path:
                from pipeline_next.services.storage_service import storage_service

                image_url = storage_service.get_relative_path(display_path)
            if cache.get("parse_result"):
                from pipeline_next.vestir_addon.mappers import map_parts_to_garment_cards

                garments = map_parts_to_garment_cards(cache["parse_result"].get("parts", []))
                cutout = cache["parse_result"].get("cutout", {})
                cutout_url = cutout.get("rgba_path") or cutout.get("image_path")

        if db_job and db_job.get("detected_items"):
            from pipeline_next.vestir_addon.mappers import map_people_for_ui

            people = map_people_for_ui(db_job["detected_items"])

        live_scan = self.live_scan_job_state(job_id)

        return AddonJobResponse(
            job_id=job_id,
            status=status,
            scene_type=scene_type,
            people=people,
            image_url=image_url,
            garments=garments,
            cutout_url=cutout_url,
            ingested_item_ids=ingested,
            error=error,
            width=width,
            height=height,
            live_scan=live_scan,
        )


orchestrator = VestirAddonOrchestrator()
