"""Geometry filters for addon parse parts — label sanity, dedup, noise rejection."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from pipeline_next.vestir_addon.taxonomy import FOOTWEAR_LABELS

logger = logging.getLogger("VestirAI.AddonPartGeometry")

MIN_MASK_PIXEL_RATIO = 0.04
DEDUP_IOU_THRESHOLD = 0.45


def _person_xywh(person_box: Sequence[float]) -> tuple[float, float, float, float]:
    """Normalize person box to x, y, w, h (supports xyxy or xywh)."""
    if len(person_box) < 4:
        return 0.0, 0.0, 1.0, 1.0
    a, b, c, d = [float(v) for v in person_box[:4]]
    if c > a and d > b:
        return a, b, c - a, d - b
    return a, b, c, d


def _bbox_area(bbox: Sequence[float]) -> float:
    _, _, cw, ch = [float(v) for v in bbox[:4]]
    return max(0.0, cw) * max(0.0, ch)


def _bbox_intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


_UPPER_SLOT_LABELS = frozenset({"top_garment", "outerwear"})


def _same_review_slot(label_a: str, label_b: str) -> bool:
    if label_a == label_b:
        return True
    return label_a in _UPPER_SLOT_LABELS and label_b in _UPPER_SLOT_LABELS


def crop_purity_score(part: Dict[str, Any], all_parts: List[Dict[str, Any]]) -> float:
    """1.0 when bbox has no foreign-slot overlap; lower for mixed-garment crops."""
    label = str(part.get("label", "garment"))
    bbox = part.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return 1.0
    area = max(1.0, _bbox_area(bbox))
    foreign_inter = 0.0
    for other in all_parts:
        if other is part or not other.get("ingest", True):
            continue
        other_label = str(other.get("label", "garment"))
        if _same_review_slot(label, other_label):
            continue
        ob = other.get("bbox")
        if not isinstance(ob, (list, tuple)) or len(ob) < 4:
            continue
        foreign_inter += _bbox_intersection_area(bbox, ob)
    return max(0.0, min(1.0, 1.0 - foreign_inter / area))


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _part_rank(part: Dict[str, Any]) -> tuple:
    conf = float(part.get("confidence", 0.0))
    evidence = part.get("label_evidence") if isinstance(part.get("label_evidence"), dict) else {}
    ev_share = float(evidence.get("top_share", 0.0) or 0.0)
    ingest = 1 if part.get("ingest", True) else 0
    score = conf + ev_share * 0.25
    return (ingest, score, ev_share)


def is_valid_part(part: Dict[str, Any], person_box: Sequence[float]) -> bool:
    """Reject tiny crops that are usually mask noise."""
    _, _, pw, ph = _person_xywh(person_box)
    person_area = max(1.0, pw * ph)

    pixel_area = int(part.get("pixel_area") or 0)
    if pixel_area > 0:
        return (pixel_area / person_area) >= MIN_MASK_PIXEL_RATIO

    bbox = part.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        _, _, cw, ch = [float(v) for v in bbox[:4]]
        return (cw * ch / person_area) >= MIN_MASK_PIXEL_RATIO

    return True


_BOTTOM_EVIDENCE_LABELS = frozenset({"pants", "trousers", "jeans", "shorts", "skirt"})
_TOP_EVIDENCE_LABELS = frozenset(
    {"upper-clothes", "upper-clothing", "shirt", "t-shirt", "top", "blouse", "polo", "dress"}
)


def _segformer_suggests_top(part: Dict[str, Any]) -> bool:
    evidence = part.get("label_evidence")
    if not isinstance(evidence, dict):
        return False
    ev_top = str(evidence.get("top_label", "")).lower().strip()
    ev_share = float(evidence.get("top_share", 0.0) or 0.0)
    return ev_top in _TOP_EVIDENCE_LABELS and ev_share >= 0.5


def _segformer_suggests_bottom(part: Dict[str, Any]) -> bool:
    evidence = part.get("label_evidence")
    if not isinstance(evidence, dict):
        return False
    ev_top = str(evidence.get("top_label", "")).lower().strip()
    ev_share = float(evidence.get("top_share", 0.0) or 0.0)
    return ev_top in _BOTTOM_EVIDENCE_LABELS and ev_share >= 0.5


def _strong_bottom_geometry(
    aspect_hw: float,
    rel_y_center: float,
    *,
    part: Optional[Dict[str, Any]] = None,
) -> bool:
    """Lower-body silhouette cues — overrides wrong SegFormer top slot."""
    has_top_evidence = part is not None and _segformer_suggests_top(part)

    # Very tall crop in top slot — almost always legs/jeans, not a shirt.
    if aspect_hw > 1.35 and rel_y_center > 0.48:
        return True

    # Tall narrow lower strip (jeans/legs mis-slotted as top).
    if aspect_hw > 1.15 and rel_y_center > 0.62:
        return True
    if aspect_hw > 1.15 and rel_y_center > 0.55 and not has_top_evidence:
        return True

    # Wide crop in lower body — require lower centroid; skip wide jackets with top evidence.
    if aspect_hw < 0.88 and rel_y_center > 0.62:
        if has_top_evidence and rel_y_center < 0.68:
            return False
        return True

    # Low centroid, not a tall shirt-like crop.
    if rel_y_center > 0.65 and aspect_hw < 1.25:
        if has_top_evidence and aspect_hw < 0.75 and rel_y_center < 0.68:
            return False
        return True

    return False


def correct_label_by_geometry(part: Dict[str, Any], person_box: Sequence[float]) -> Dict[str, Any]:
    """Override wrong parse labels using crop position/shape on the person bbox."""
    bbox = part.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return part

    px, py, pw, ph = _person_xywh(person_box)
    cx, cy, cw, ch = [float(v) for v in bbox[:4]]
    rel_y_center = (cy + ch / 2.0 - py) / max(ph, 1.0)
    aspect_hw = ch / cw if cw > 0 else 1.0  # height / width

    label = str(part.get("label", "garment"))

    if label == "top_garment" and _strong_bottom_geometry(aspect_hw, rel_y_center, part=part):
        part["label"] = "bottom_garment"
        part["label_correction_reason"] = (
            f"geometry: lower-body silhouette (aspect_hw {aspect_hw:.2f}, rel_y {rel_y_center:.2f})"
        )
        logger.info(
            "Relabeled top→bottom (lower-body silhouette aspect_hw %.2f, rel_y %.2f)",
            aspect_hw,
            rel_y_center,
        )
        return part

    if label == "top_garment" and _segformer_suggests_top(part) and rel_y_center < 0.52:
        return part

    if label == "top_garment" and _segformer_suggests_bottom(part):
        part["label"] = "bottom_garment"
        ev = part.get("label_evidence") or {}
        part["label_correction_reason"] = (
            f"geometry: SegFormer evidence {ev.get('top_label')} ({ev.get('top_share', 0):.2f})"
        )
        logger.info("Relabeled top→bottom (SegFormer evidence)")
    elif label in FOOTWEAR_LABELS and rel_y_center < 0.70:
        part["ingest"] = False
        part["label_correction_reason"] = "geometry: footwear too high on body"
        logger.info("Dropped footwear false positive (rel_y %.2f)", rel_y_center)

    return part


def deduplicate_parts(parts: List[Dict[str, Any]], iou_threshold: float = DEDUP_IOU_THRESHOLD) -> List[Dict[str, Any]]:
    """Merge overlapping parts — higher-confidence / SegFormer-evidence parts win."""
    ranked = sorted(parts, key=_part_rank, reverse=True)
    kept: List[Dict[str, Any]] = []

    for part in ranked:
        bbox = part.get("bbox")
        dominated = False
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            survivors: List[Dict[str, Any]] = []
            for existing in kept:
                eb = existing.get("bbox")
                if (
                    isinstance(eb, (list, tuple))
                    and len(eb) >= 4
                    and _bbox_iou(bbox, eb) > iou_threshold
                ):
                    if _part_rank(part) > _part_rank(existing):
                        logger.info(
                            "Dedup replaced %s (rank=%.2f) with %s (rank=%.2f)",
                            existing.get("label"),
                            _part_rank(existing)[1],
                            part.get("label"),
                            _part_rank(part)[1],
                        )
                        continue
                    dominated = True
                survivors.append(existing)
            kept = survivors

        if not dominated:
            kept.append(part)

    return kept


def postprocess_parse_parts(parts: List[Dict[str, Any]], person_box: Sequence[float]) -> List[Dict[str, Any]]:
    """Filter noise, correct labels by body geometry, then deduplicate overlapping crops."""
    filtered = [p for p in parts if is_valid_part(p, person_box)]
    corrected = [correct_label_by_geometry(dict(p), person_box) for p in filtered]
    return deduplicate_parts(corrected)
