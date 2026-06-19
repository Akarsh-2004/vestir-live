"""Scene understanding filter — reduce false positives before tracking.

Converts raw YOLO detections into valid_garment_candidates by rejecting
people, faces, accessories, furniture, and other non-wardrobe objects.
"""

from __future__ import annotations

import logging
from typing import Sequence

from pipeline_next.live_scan.types import Detection

logger = logging.getLogger("VestirAI.LiveScanSceneFilter")

# COCO / YOLO class names to reject outright (lowercase).
_DENY_CLASS_NAMES: frozenset[str] = frozenset({
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
    "face",
    "head",
    "hand",
    "foot",
    "arm",
    "leg",
    "skin",
})

# Explicit clothing keywords — generic "garment" alone is NOT enough when people are visible.
_EXPLICIT_GARMENT_HINTS: tuple[str, ...] = (
    "shirt",
    "top",
    "tee",
    "t-shirt",
    "blouse",
    "pant",
    "jean",
    "trouser",
    "short",
    "dress",
    "skirt",
    "jacket",
    "coat",
    "hoodie",
    "sweater",
    "blazer",
    "vest",
    "cardigan",
    "legging",
    "clothing",
    "apparel",
    "suit",
    "gown",
    "romper",
    "jumpsuit",
    "outerwear",
    "knit",
    "pullover",
    "windbreaker",
    "parka",
    "tank",
    "polo",
    "henley",
    "chino",
    "jogger",
)

_DENY_CLASS_IDS: frozenset[int] = frozenset({
    0, 24, 26, 27, 28, 31, 32, 39, 41, 56, 57, 59, 60, 62, 63, 64, 65, 66, 67, 73, 74, 75,
})


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def _intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def _overlap_fraction_of_det(
    det_box: tuple[int, int, int, int],
    other_box: tuple[int, int, int, int],
) -> float:
    """How much of the detection box is covered by another region (0–1)."""
    det_area = max(1.0, float((det_box[2] - det_box[0]) * (det_box[3] - det_box[1])))
    return _intersection_area(det_box, other_box) / det_area


def _explicit_garment_class(class_name: str) -> bool:
    name = class_name.lower().strip()
    return any(hint in name for hint in _EXPLICIT_GARMENT_HINTS)


def _is_likely_held_garment(det: Detection, frame_w: int, frame_h: int) -> bool:
    """Large, clothing-shaped box — user holding garment toward camera."""
    if not frame_w or not frame_h:
        return False
    area_frac = det.area_fraction(frame_w, frame_h)
    if area_frac < 0.05:
        return False
    bw = max(1, det.x2 - det.x1)
    bh = max(1, det.y2 - det.y1)
    aspect = bw / bh
    return 0.3 <= aspect <= 4.0


def _looks_like_garment(
    class_name: str,
    *,
    people_present: bool,
    det: Detection | None = None,
    frame_size: tuple[int, int] | None = None,
) -> bool:
    name = class_name.lower().strip()
    if name in _DENY_CLASS_NAMES:
        return False
    if _explicit_garment_class(name):
        return True
    frame_w, frame_h = frame_size or (0, 0)
    if people_present and det is not None and frame_w and frame_h:
        if _is_likely_held_garment(det, frame_w, frame_h):
            return name in ("garment", "clothing", "apparel", "shirt", "top", "tee")
    if people_present:
        return False
    # Empty rail / flat lay: allow generic garment label from CV fallback.
    return name in ("garment", "clothing", "apparel")


def _is_tiny_box(det: Detection, frame_w: int, frame_h: int, min_frac: float = 0.02) -> bool:
    return det.area_fraction(frame_w, frame_h) < min_frac


def _is_head_sized_on_person(
    det: Detection,
    person_boxes: Sequence[tuple[int, int, int, int]],
) -> bool:
    """Small box in the upper portion of a person bbox ≈ face/head false positive."""
    det_area = max(1, (det.x2 - det.x1) * (det.y2 - det.y1))
    det_cy = (det.y1 + det.y2) / 2.0
    for pb in person_boxes:
        px1, py1, px2, py2 = pb
        person_area = max(1, (px2 - px1) * (py2 - py1))
        if det_area > person_area * 0.22:
            continue
        upper_band = py1 + (py2 - py1) * 0.38
        if det_cy <= upper_band and _overlap_fraction_of_det(det.box, pb) > 0.05:
            return True
    return False


def filter_garment_candidates(
    detections: Sequence[Detection],
    *,
    person_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    face_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    frame_size: tuple[int, int] | None = None,
    person_overlap_threshold: float = 0.12,
    face_overlap_threshold: float = 0.08,
) -> list[Detection]:
    """Return only detections that plausibly represent scannable wardrobe garments."""
    people = list(person_boxes or [])
    faces = list(face_boxes or [])
    people_present = bool(people)
    frame_w, frame_h = frame_size or (0, 0)

    kept: list[Detection] = []
    rejected = 0

    for det in detections:
        name = det.class_name.lower().strip()

        if det.class_id in _DENY_CLASS_IDS:
            rejected += 1
            continue
        if name in _DENY_CLASS_NAMES:
            rejected += 1
            continue
        if not _looks_like_garment(
            det.class_name,
            people_present=people_present,
            det=det,
            frame_size=(frame_w, frame_h),
        ):
            rejected += 1
            continue

        held = frame_w and frame_h and _is_likely_held_garment(det, frame_w, frame_h)

        if frame_w and frame_h and people_present and not held and _is_tiny_box(det, frame_w, frame_h, 0.025):
            rejected += 1
            continue

        if people:
            explicit = _explicit_garment_class(name)
            head_like = _is_head_sized_on_person(det, people)
            max_person_cover = max(
                (_overlap_fraction_of_det(det.box, pb) for pb in people),
                default=0.0,
            )
            if head_like:
                rejected += 1
                continue
            if held:
                pass  # held shirt overlaps arms/torso — expected
            elif explicit and max_person_cover <= 0.88:
                pass
            elif not explicit and max_person_cover > person_overlap_threshold:
                rejected += 1
                continue

        if faces:
            max_face_cover = max(
                (_overlap_fraction_of_det(det.box, fb) for fb in faces),
                default=0.0,
            )
            if max_face_cover > face_overlap_threshold:
                rejected += 1
                continue

        kept.append(det)

    if rejected:
        logger.info("Scene filter rejected %d / %d detections", rejected, len(detections))
    return kept
