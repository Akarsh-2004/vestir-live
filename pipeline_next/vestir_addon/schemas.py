from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AddonJobStatus(str, Enum):
    QUEUED = "queued"
    REQUIRES_SELECTION = "requires_selection"
    PARSING = "parsing"
    REQUIRES_GARMENT_REVIEW = "requires_garment_review"
    ENRICHING = "enriching"
    COMPLETED = "completed"
    FAILED = "failed"


class PersonPolygon(BaseModel):
    id: int
    confidence: float
    box: List[float]
    polygon: List[List[float]]


class GarmentCard(BaseModel):
    part_id: str
    label: str
    garment_type: str
    display_name: Optional[str] = None
    category: str
    preview_url: str
    internal_confidence: float
    confidence_label: Optional[str] = None
    classification_reasons: List[str] = Field(default_factory=list)
    selected: bool = True
    pixel_area: Optional[int] = None


class UploadResponse(BaseModel):
    job_id: str
    status: AddonJobStatus
    people: Optional[List[PersonPolygon]] = None
    image_url: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    garments: Optional[List[GarmentCard]] = None
    cutout_url: Optional[str] = None


class SelectPersonRequest(BaseModel):
    job_id: str
    person_idx: Optional[int] = None
    click_x: Optional[float] = None
    click_y: Optional[float] = None


class ParseResponse(BaseModel):
    job_id: str
    status: AddonJobStatus
    garments: List[GarmentCard] = Field(default_factory=list)
    cutout_url: Optional[str] = None


class ConfirmGarmentsRequest(BaseModel):
    job_id: str
    selected_part_ids: List[str]


class ConfirmGarmentsResponse(BaseModel):
    job_id: str
    status: AddonJobStatus
    ingested_item_ids: List[str] = Field(default_factory=list)


class ReparsePartRequest(BaseModel):
    job_id: str
    part_id: str


class ReparsePartResponse(BaseModel):
    job_id: str
    status: AddonJobStatus
    garment: GarmentCard


class AddonJobResponse(BaseModel):
    job_id: str
    status: AddonJobStatus
    scene_type: Optional[str] = None
    people: Optional[List[PersonPolygon]] = None
    image_url: Optional[str] = None
    garments: Optional[List[GarmentCard]] = None
    cutout_url: Optional[str] = None
    ingested_item_ids: Optional[List[str]] = None
    error: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    live_scan: Optional["LiveScanJobState"] = None


# ─── Live scan: tap-to-save architecture ────────────────────────────────────

class LiveScanDetectionOverlay(BaseModel):
    """One detected garment bbox returned every frame."""
    track_id: int
    box: List[int]
    class_name: str
    confidence: float
    quality_score: float
    garment_confidence: float = 0.0
    quality_reasons: List[str] = Field(default_factory=list)
    guidance_hint: str = ""
    ready_to_capture: bool = False
    track_status: str = "tracking"
    polygon: Optional[List[List[float]]] = None


class LiveScanStartResponse(BaseModel):
    job_id: str
    status: AddonJobStatus
    vision_only: bool = False
    capture_mode: str = "auto"
    detect_interval: int = 3
    ready_score: float = 0.85
    stable_frames_required: int = 3
    tray_poll_ms: int = 800
    dev_overlay: bool = False


class LiveScanFrameResponse(BaseModel):
    job_id: str
    frame_idx: int = 0
    detections: List[LiveScanDetectionOverlay] = Field(default_factory=list)
    detection_mode: Optional[str] = None
    people_in_frame: bool = False
    scene_mode: str = "unknown"
    motion_still: bool = False
    capture_mode: str = "auto"


class LiveScanTrayItem(BaseModel):
    capture_id: str
    track_id: int
    status: str = "processing"
    stage: str = "detected"
    label: str = "Garment"
    thumbnail_b64: Optional[str] = None
    garment_id: Optional[str] = None
    category: Optional[str] = None
    color: Optional[str] = None


class LiveScanTrayResponse(BaseModel):
    job_id: str
    items: List[LiveScanTrayItem] = Field(default_factory=list)


class LiveScanSelectRequest(BaseModel):
    track_id: int
    box: List[int]    # [x1, y1, x2, y2]


class LiveScanSelectResponse(BaseModel):
    """Returned immediately when user taps a garment bbox."""
    track_id: int
    thumbnail_b64: str            # data:image/png;base64,...
    category: str
    color: str
    pattern: str
    brand_guess: Optional[str] = None
    material: Optional[str] = None
    style: Optional[str] = None
    description: Optional[str] = None
    metadata_source: str = "vision_only"  # gemini | vision_only | offline
    occasion_tags: List[str] = Field(default_factory=list)


class LiveScanSaveRequest(BaseModel):
    track_id: int
    details: Dict[str, Any]   # user-confirmed (possibly edited) fields


class LiveScanSaveResponse(BaseModel):
    garment_id: str
    success: bool


class LiveScanJobState(BaseModel):
    upload_mode: str = "live_scan"


AddonJobResponse.model_rebuild()
