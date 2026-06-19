import logging
import threading
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from pipeline.api.deps import optional_user_id
from pipeline.config import settings
from pipeline.services.storage_service import storage_service
from pipeline.vestir_addon.orchestrator import orchestrator
from pipeline.vestir_addon.schemas import (
    AddonJobResponse,
    AddonJobStatus,
    ConfirmGarmentsRequest,
    ConfirmGarmentsResponse,
    LiveScanCaptureResponse,
    LiveScanFinalizeResponse,
    LiveScanFrameResponse,
    LiveScanStartResponse,
    ParseResponse,
    ReparsePartRequest,
    ReparsePartResponse,
    SelectPersonRequest,
    UploadResponse,
)

logger = logging.getLogger("VestirAI.AddonAPI")
router = APIRouter(prefix="/api/vestir-addon", tags=["Vestir Addon"])

# One ML pipeline at a time — concurrent YOLO+SegFormer easily OOMs small instances.
_ML_PIPELINE_LOCK = threading.Semaphore(1)


def _run_upload_pipeline(job_id: str) -> None:
    with _ML_PIPELINE_LOCK:
        orchestrator.process_upload_pipeline(job_id)


def _run_parse_pipeline(job_id: str, person_idx: int | None) -> None:
    with _ML_PIPELINE_LOCK:
        orchestrator.run_parse(job_id, person_idx)


def _schedule_upload_pipeline(job_id: str) -> None:
    thread = threading.Thread(
        target=_run_upload_pipeline,
        args=(job_id,),
        daemon=True,
        name=f"vestir-addon-upload-{job_id}",
    )
    thread.start()


def _run_live_scan_finalize(job_id: str) -> None:
    with _ML_PIPELINE_LOCK:
        orchestrator.run_finalize_live_scan(job_id)


def _schedule_live_scan_finalize(job_id: str) -> None:
    thread = threading.Thread(
        target=_run_live_scan_finalize,
        args=(job_id,),
        daemon=True,
        name=f"vestir-addon-live-finalize-{job_id}",
    )
    thread.start()


@router.post("/live-scan/start", response_model=LiveScanStartResponse)
async def addon_live_scan_start(
    request: Request,
    wardrobe_id: str = Form("main"),
):
    try:
        return orchestrator.start_live_scan(
            user_id=optional_user_id(request),
            wardrobe_id=wardrobe_id,
        )
    except Exception as exc:
        logger.exception("Live scan start failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/live-scan/{job_id}/frame", response_model=LiveScanFrameResponse)
async def addon_live_scan_frame(job_id: str, file: UploadFile = File(...)):
    try:
        frame_bytes = await file.read()
        if not frame_bytes:
            raise ValueError("Empty frame")
        return orchestrator.process_live_frame(job_id, frame_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Live scan frame failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/live-scan/{job_id}/capture", response_model=LiveScanCaptureResponse)
async def addon_live_scan_capture(
    job_id: str,
    file: UploadFile = File(...),
    track_id: int = Form(...),
    class_name: str = Form("garment"),
    confidence: float = Form(0.5),
    blur_score: float = Form(0.0),
    quality_score: float = Form(0.0),
):
    try:
        crop_bytes = await file.read()
        if not crop_bytes:
            raise ValueError("Empty capture image")
        return orchestrator.add_live_capture(
            job_id,
            crop_bytes,
            track_id,
            class_name=class_name,
            confidence=confidence,
            blur_score=blur_score,
            quality_score=quality_score,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Live scan capture failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/live-scan/{job_id}/finalize", response_model=LiveScanFinalizeResponse)
async def addon_live_scan_finalize(job_id: str):
    try:
        result = orchestrator.finalize_live_scan(job_id)
        _schedule_live_scan_finalize(job_id)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Live scan finalize failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/upload", response_model=UploadResponse)
async def addon_upload(
    request: Request,
    file: UploadFile = File(...),
    wardrobe_id: str = Form("main"),
):
    try:
        file_bytes = await file.read()
        img_path = storage_service.save_upload(file_bytes, file.filename)
        job_id = orchestrator.start_upload(
            img_path,
            user_id=optional_user_id(request),
            wardrobe_id=wardrobe_id,
        )
        _schedule_upload_pipeline(job_id)
        return UploadResponse(
            job_id=job_id,
            status=AddonJobStatus.QUEUED,
            people=None,
            image_url=None,
            width=None,
            height=None,
            garments=None,
            cutout_url=None,
        )
    except ValueError as exc:
        # Validation failures (empty/oversized/bad type) are client errors.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Addon upload failed")
        detail = "Upload could not be processed."
        if settings.debug:
            detail = f"Upload failed: {exc}"
        raise HTTPException(status_code=500, detail=detail) from exc


@router.post("/select-person", response_model=ParseResponse)
async def addon_select_person(body: SelectPersonRequest):
    try:
        result = orchestrator.select_person(
            body.job_id,
            person_idx=body.person_idx,
            click_x=body.click_x,
            click_y=body.click_y,
        )
        threading.Thread(
            target=_run_parse_pipeline,
            args=(result["job_id"], result.get("person_idx")),
            daemon=True,
            name=f"vestir-addon-parse-{result['job_id']}",
        ).start()
        return ParseResponse(
            job_id=result["job_id"],
            status=AddonJobStatus.PARSING,
            garments=[],
            cutout_url=None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Addon select-person failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/parse", response_model=ParseResponse)
async def addon_parse(job_id: str):
    try:
        result = orchestrator.parse(job_id)
        return ParseResponse(
            job_id=result["job_id"],
            status=result["status"],
            garments=result.get("garments", []),
            cutout_url=result.get("cutout_url"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Addon parse failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/confirm-garments", response_model=ConfirmGarmentsResponse)
async def addon_confirm_garments(body: ConfirmGarmentsRequest):
    try:
        result = orchestrator.confirm(body.job_id, body.selected_part_ids)
        return ConfirmGarmentsResponse(
            job_id=result["job_id"],
            status=result["status"],
            ingested_item_ids=result.get("ingested_item_ids", []),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Addon confirm-garments failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/reparse-part", response_model=ReparsePartResponse)
async def addon_reparse_part(body: ReparsePartRequest):
    try:
        result = orchestrator.reparse_part(body.job_id, body.part_id)
        return ReparsePartResponse(
            job_id=result["job_id"],
            status=result["status"],
            garment=result["garment"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Addon reparse-part failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/job/{job_id}", response_model=AddonJobResponse)
async def addon_get_job(job_id: str):
    return orchestrator.get_job(job_id)

