"""Shared types for live scan detection and quality scoring."""



from __future__ import annotations



from dataclasses import dataclass, field





@dataclass(frozen=True)

class QualityThresholds:

    min_blur_score: float = 80.0

    min_box_area: float = 0.04

    max_occlusion_iou: float = 0.30

    min_detection_confidence: float = 0.25

    edge_margin_fraction: float = 0.04

    min_track_frames: int = 3

    min_quality_for_gemini: float = 0.6

    ready_to_capture_score: float = 0.85





@dataclass

class Detection:

    track_id: int

    x1: int

    y1: int

    x2: int

    y2: int

    confidence: float

    class_name: str

    class_id: int = 0

    polygon: list | None = None



    @property

    def box(self) -> tuple[int, int, int, int]:

        return self.x1, self.y1, self.x2, self.y2



    def area_fraction(self, frame_w: int, frame_h: int) -> float:

        return ((self.x2 - self.x1) * (self.y2 - self.y1)) / (frame_w * frame_h)





@dataclass

class QualityResult:

    """Multi-dimensional quality score — all detections are still returned."""

    score: float

    blur_score: float

    occlusion: float

    visibility: float = 0.0

    lighting: float = 0.0

    motion: float = 1.0

    mask_quality: float = 0.0

    reasons: list[str] = field(default_factory=list)

    guidance_hint: str = ""

    ready_to_capture: bool = False

