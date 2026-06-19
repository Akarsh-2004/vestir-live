"""Live scan orchestrator — effortless continuous capture.

Frame loop: detect + track + score (fast, never blocks).
Background worker: segment + matte + Gemini + auto-save.
Filmstrip: progressive tray updates.
"""

import base64
import io
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.live_scan.capture_processor import (
    enrich_capture_with_gemini,
    preview_capture_attributes,
)
from pipeline_next.live_scan.capture_queue import CaptureJob, capture_queue
from pipeline_next.live_scan.perception import process_select, register_saved_embedding
from pipeline_next.live_scan.sam_crop import extract_sam_garment_rgba
from pipeline_next.live_scan.session import get_or_create_session, remove_session
from pipeline_next.services.storage_service import storage_service
from pipeline_next.vestir_addon.schemas import (
    AddonJobStatus,
    LiveScanFrameResponse,
    LiveScanJobState,
    LiveScanSaveResponse,
    LiveScanSelectResponse,
    LiveScanStartResponse,
    LiveScanTrayItem,
    LiveScanTrayResponse,
)
from pipeline_next.vestir_addon.staging_store import get_addon_job_cache, touch_addon_job_cache
from pipeline_next.vestir_addon.stages.analyze import begin_live_scan

logger = logging.getLogger("VestirAI.LiveScanOrchestrator")

_LIVE_SCAN_LOCK = threading.Semaphore(1)


def _ensure_live_scan_cache(job_id: str) -> Dict[str, Any]:
    """Return live-scan staging cache, restoring from DB after server reload if needed."""
    cache = get_addon_job_cache(job_id)
    if cache and cache.get("upload_mode") == "live_scan":
        return cache

    from pipeline_next.database.storage import get_job

    job = get_job(job_id)
    if job and str(job.get("scene_type") or "") == "live_scan":
        cache = {
            "upload_mode": "live_scan",
            "vision_only": settings.live_scan_vision_only,
            "sam_crops": settings.live_scan_sam_crops,
            "gemini_on_capture": settings.live_scan_gemini_on_capture,
            "tap_selections": {},
            "cached_people": [],
            "display_path": None,
            "person_idx": None,
        }
        touch_addon_job_cache(job_id, cache)
        logger.info("Restored live scan cache for job %s", job_id)
        return cache

    raise ValueError(f"Live scan session not found: {job_id}")


def _rgba_to_b64(rgba: np.ndarray) -> str:
    """Encode RGBA ndarray as a data-URI PNG string."""
    from PIL import Image
    pil_img = Image.fromarray(rgba, "RGBA")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


class LiveScanOrchestratorMixin:
    def _start_capture_worker(self, job_id: str) -> None:
        def _handler(job: CaptureJob) -> None:
            with _LIVE_SCAN_LOCK:
                self._process_auto_capture(job)

        capture_queue.start_worker(job_id, _handler)

    def _enqueue_auto_capture(self, job_id: str, track_id: int, capture_id: str) -> None:
        try:
            capture_queue.enqueue(job_id, track_id, capture_id=capture_id)
        except Exception as exc:
            logger.warning("Capture enqueue failed: %s", exc)

    def _process_auto_capture(self, job: CaptureJob) -> None:
        job_id = job.job_id
        track_id = job.track_id
        capture_id = job.capture_id
        cache = _ensure_live_scan_cache(job_id)
        session = get_or_create_session(job_id)
        session.lifecycle.mark_processing(track_id)
        session.update_tray_item(capture_id, status="processing", stage="segmenting")

        try:
            select_resp, rgba, perc = self._run_capture_pipeline(
                job_id, track_id, cache=cache, session=session,
            )
            thumb = select_resp.thumbnail_b64
            session.update_tray_item(
                capture_id,
                stage="matting",
                thumbnail_b64=thumb,
                label=f"{select_resp.color} {select_resp.category}".strip(),
                category=select_resp.category,
                color=select_resp.color,
            )

            if perc.cascade.final_confidence >= settings.live_scan_auto_save_confidence:
                details = {
                    "category": select_resp.category,
                    "color": select_resp.color,
                    "pattern": select_resp.pattern,
                    "brand_guess": select_resp.brand_guess,
                    "occasion_tags": select_resp.occasion_tags,
                }
                save_resp = self.save_garment(job_id, track_id, details)
                session.lifecycle.mark_saved(track_id, save_resp.garment_id)
                session.update_tray_item(
                    capture_id,
                    status="saved",
                    stage="saved",
                    garment_id=save_resp.garment_id,
                )
                logger.info(
                    "Auto-saved garment %s job=%s track=%s",
                    save_resp.garment_id, job_id, track_id,
                )
            else:
                session.lifecycle.mark_ready(track_id)
                selections = dict(cache.get("tap_selections") or {})
                selections[str(track_id)] = selections.get(str(track_id), {})
                cache["tap_selections"] = selections
                touch_addon_job_cache(job_id, cache)
                session.update_tray_item(
                    capture_id,
                    status="review",
                    stage="metadata",
                )
        except Exception as exc:
            logger.warning("Auto-capture rejected track %s: %s", track_id, exc)
            session.lifecycle.mark_rejected(track_id, str(exc))
            session.update_tray_item(capture_id, status="rejected", stage="rejected")

    def _run_capture_pipeline(
        self,
        job_id: str,
        track_id: int,
        *,
        cache: Dict[str, Any],
        session: Any,
        box: Optional[List[int]] = None,
    ) -> tuple[LiveScanSelectResponse, np.ndarray, Any]:
        buffered = session.get_best_buffered(track_id)
        frame = session.get_best_track_frame(track_id)
        if frame is None:
            frame = session.full_frame
        if frame is None:
            raise ValueError("No frame data available")

        quality = session.get_track_quality(track_id)
        class_name = "garment"
        detector_conf = 0.5
        for det in session.current_detections:
            if det.track_id == track_id:
                class_name = det.class_name
                detector_conf = det.confidence
                break

        use_box = list(buffered.box) if buffered else list(box or [])
        if len(use_box) < 4:
            raise ValueError("Invalid bounding box for capture")

        polygon = session.get_track_polygon(track_id)
        fused_mask = session.get_fused_mask(track_id)
        q_score = buffered.quality_score if buffered else (quality.score if quality else 0.5)
        track_stability = session._track_stability(track_id)

        perc = process_select(
            frame,
            use_box,
            polygon,
            class_name=class_name,
            detector_conf=detector_conf,
            quality_score=q_score,
            state=session.perception,
            fused_mask=fused_mask,
            track_stability=track_stability,
        )
        rgba = perc.rgba
        class_name = perc.class_name

        from pipeline_next.parsing.garment_cleanup import prepare_rgba_for_addon_preview
        part_id = f"{job_id}_tap_{track_id}"
        rgba_path = storage_service.save_crop_rgba(prepare_rgba_for_addon_preview(rgba), part_id)
        rgba_rel = storage_service.get_relative_path(rgba_path)

        from pipeline_next.live_scan.context_builder import build_live_scan_context
        scan_context = build_live_scan_context(
            frame,
            rgba,
            class_name=class_name,
            box=use_box,
            quality=quality,
            frame_idx=buffered.frame_idx if buffered else None,
        )
        scan_context["parse_context"]["garment_category"] = perc.category
        scan_context["parse_context"]["garment_confidence"] = perc.cascade.final_confidence
        scan_context["parse_context"]["completeness"] = perc.completeness.score
        scan_context["parse_context"]["scene_mode"] = perc.scene_mode

        use_gemini = bool(cache.get("gemini_on_capture", settings.live_scan_gemini_on_capture))
        quality_ok = perc.cascade.final_confidence >= settings.live_scan_min_quality_for_gemini

        if (
            use_gemini
            and settings.gemini_api_key
            and not cache.get("vision_only")
            and quality_ok
        ):
            scene_bgr = frame if settings.live_scan_gemini_send_context else None
            gemini_meta = enrich_capture_with_gemini(
                rgba,
                class_name=perc.category,
                scene_frame_bgr=scene_bgr,
                parse_context=scan_context["parse_context"],
            )
            gemini_meta["category"] = perc.category
        else:
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            gemini_meta = preview_capture_attributes(
                bgr, class_name=perc.category, confidence=perc.cascade.final_confidence,
            )
            gemini_meta["category"] = perc.category
            gemini_meta["metadata_source"] = "vision_only"

        selections: Dict[str, Any] = dict(cache.get("tap_selections") or {})
        selections[str(track_id)] = {
            "rgba_crop_path": rgba_rel,
            "gemini_meta": gemini_meta,
            "box": use_box,
        }
        cache["tap_selections"] = selections
        touch_addon_job_cache(job_id, cache)

        thumbnail_b64 = _rgba_to_b64(rgba)
        select_resp = LiveScanSelectResponse(
            track_id=track_id,
            thumbnail_b64=thumbnail_b64,
            category=str(gemini_meta.get("category", "top")),
            color=str(gemini_meta.get("primaryColor", "neutral")),
            pattern=str(gemini_meta.get("pattern", "solid")),
            brand_guess=gemini_meta.get("brand") or None,
            material=gemini_meta.get("material") or None,
            style=gemini_meta.get("style") or None,
            description=gemini_meta.get("description"),
            metadata_source=str(gemini_meta.get("metadata_source", "vision_only")),
            occasion_tags=list(gemini_meta.get("occasion_tags") or gemini_meta.get("tags") or []),
        )
        return select_resp, rgba, perc

    # ─── Session lifecycle ────────────────────────────────────────────────────

    def start_live_scan(
        self,
        user_id: Optional[str] = None,
        wardrobe_id: Optional[str] = None,
        *,
        vision_only: Optional[bool] = None,
    ) -> LiveScanStartResponse:
        if vision_only is None:
            vision_only = settings.live_scan_vision_only
        job_id = begin_live_scan(
            user_id=user_id,
            wardrobe_id=wardrobe_id,
            vision_only=vision_only,
        )
        session = get_or_create_session(job_id)
        session.set_auto_capture_callback(
            lambda tid, cid, jid=job_id: self._enqueue_auto_capture(jid, tid, cid)
        )
        self._start_capture_worker(job_id)
        return LiveScanStartResponse(
            job_id=job_id,
            status=AddonJobStatus.QUEUED,
            vision_only=bool(vision_only),
            capture_mode=settings.live_scan_capture_mode,
            detect_interval=settings.live_scan_detect_interval,
            ready_score=settings.live_scan_ready_score,
            stable_frames_required=settings.live_scan_stable_frames,
            tray_poll_ms=settings.live_scan_tray_poll_ms,
            dev_overlay=settings.live_scan_dev_overlay,
        )

    # ─── Frame loop ───────────────────────────────────────────────────────────

    def process_live_frame(self, job_id: str, frame_bytes: bytes) -> LiveScanFrameResponse:
        _ensure_live_scan_cache(job_id)

        if not frame_bytes:
            raise ValueError("Empty frame")

        arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image frame data")

        session = get_or_create_session(job_id)
        result = session.process_frame(frame)

        return LiveScanFrameResponse(
            job_id=job_id,
            frame_idx=int(result.get("frame_idx", 0)),
            detections=result.get("detections", []),
            detection_mode=result.get("detection_mode"),
            people_in_frame=bool(result.get("people_in_frame")),
            scene_mode=str(result.get("scene_mode") or "unknown"),
            motion_still=bool(result.get("motion_still")),
            capture_mode=str(result.get("capture_mode") or settings.live_scan_capture_mode),
        )

    # ─── Tap-to-select ────────────────────────────────────────────────────────

    def select_garment(
        self,
        job_id: str,
        track_id: int,
        box: List[int],
    ) -> LiveScanSelectResponse:
        """Manual tap fallback (hybrid mode) — runs capture in background when possible."""
        cache = _ensure_live_scan_cache(job_id)
        session = get_or_create_session(job_id)
        select_resp, _, _ = self._run_capture_pipeline(
            job_id, track_id, cache=cache, session=session, box=box,
        )
        return select_resp

    # ─── Save to wardrobe ─────────────────────────────────────────────────────

    def save_garment(
        self,
        job_id: str,
        track_id: int,
        details: Dict[str, Any],
    ) -> LiveScanSaveResponse:
        """
        User confirmed (possibly edited) metadata → ingest directly, no review step.
        Uses preset_fashion_meta so the user's confirmed fields are saved as-is.
        """
        from pipeline_next.vestir_addon.stages.ingest import ingest_garment_part

        cache = _ensure_live_scan_cache(job_id)

        selections: Dict[str, Any] = cache.get("tap_selections") or {}
        selection = selections.get(str(track_id))
        if not selection:
            raise ValueError(f"No staged crop for track {track_id} — call /select first")

        rgba_rel = selection["rgba_crop_path"]
        gemini_meta: Dict[str, Any] = dict(selection.get("gemini_meta") or {})

        # Merge user edits over Gemini results
        category = str(details.get("category") or gemini_meta.get("category", "top"))
        color = str(details.get("color") or gemini_meta.get("primaryColor", "neutral"))
        pattern = str(details.get("pattern") or gemini_meta.get("pattern", "solid"))
        brand = details.get("brand_guess") or gemini_meta.get("brand")
        occasion_tags = list(details.get("occasion_tags") or gemini_meta.get("tags") or [])

        fashion_meta: Dict[str, Any] = {
            "garment_type": category,
            "subtype": category,
            "primary_color": color,
            "colors": [{"name": color}],
            "pattern": pattern,
            "brand": brand,
            "metadata_source": "live_tap",
            "tags": occasion_tags,
            "embedding_keywords": [category, color, pattern] + occasion_tags,
        }

        part: Dict[str, Any] = {
            "label": "top_garment",
            "rgba_crop_path": rgba_rel,
            "ingest": True,
            "cleanup_applied": True,
            "parser_used": "live_tap_sam",
            "fashion_meta": fashion_meta,
            "parse_detected_classes": [category],
            "confidence": 0.9,
        }

        item_id = ingest_garment_part(
            part,
            scene_type="live_scan_tap",
            source_job_id=job_id,
            extra_tags=["live-scan", "tap-saved"],
            preset_fashion_meta=fashion_meta,
        )
        if not item_id:
            raise ValueError("Ingest returned no item ID")

        try:
            from pipeline_next.services.storage_service import storage_service as ss
            import cv2
            rgba_img = ss.load_image(rgba_rel)
            if rgba_img is not None:
                register_saved_embedding(rgba_img, get_or_create_session(job_id).perception)
        except Exception:
            pass

        logger.info("Live tap saved garment %s for job %s track %s", item_id, job_id, track_id)
        return LiveScanSaveResponse(garment_id=item_id, success=True)

    # ─── Session state ────────────────────────────────────────────────────────

    def live_scan_job_state(self, job_id: str) -> Optional[LiveScanJobState]:
        cache = get_addon_job_cache(job_id)
        if not cache or cache.get("upload_mode") != "live_scan":
            return None
        return LiveScanJobState(upload_mode="live_scan")

    def get_live_scan_tray(self, job_id: str) -> LiveScanTrayResponse:
        _ensure_live_scan_cache(job_id)
        session = get_or_create_session(job_id)
        items = [
            LiveScanTrayItem(**item)
            for item in session.get_tray_items()
        ]
        return LiveScanTrayResponse(job_id=job_id, items=items)

    def close_live_scan(self, job_id: str) -> None:
        """Clean up session memory when the user exits the scan screen."""
        capture_queue.stop_worker(job_id)
        remove_session(job_id)
        logger.info("Closed live scan session %s", job_id)
