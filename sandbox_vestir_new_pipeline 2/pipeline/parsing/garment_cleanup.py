"""Stage 2.5 — garment-only asset cleanup (skin removal, hole repair, texture fill)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline.parsing.garment_refiner import garment_refiner
from pipeline.parsing.mask_cleanup import MaskCleanup
from pipeline.parsing.occlusion_repair import component_filter, constrain_mask, occlusion_repair
from pipeline.parsing.schp.labels import LIP_LABELS

logger = logging.getLogger("VestirAI.GarmentCleanup")

SCHP_LABEL_TO_GARMENT = {i: name.replace("-", "_") for i, name in LIP_LABELS.items()}
GARMENT_LABELS = {1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 18, 19}

GARMENT_GROUPS: List[Dict[str, Any]] = [
    {"name": "hat", "labels": [1], "category": "hat", "vestir_label": "hat"},
    {"name": "sunglasses", "labels": [4], "category": "accessory", "vestir_label": "accessory"},
    {"name": "glove", "labels": [3], "category": "accessory", "vestir_label": "accessory"},
    {"name": "top", "labels": [5, 7], "category": "top", "vestir_label": "top_garment"},
    {"name": "dress", "labels": [6], "category": "dress", "vestir_label": "dress"},
    {"name": "scarf", "labels": [11], "category": "accessory", "vestir_label": "accessory"},
    {"name": "skirt", "labels": [12], "category": "bottom", "vestir_label": "bottom_garment"},
    {"name": "pants", "labels": [9], "category": "bottom", "vestir_label": "bottom_garment"},
    {"name": "socks", "labels": [8], "category": "socks", "vestir_label": "footwear"},
    {"name": "shoes", "labels": [18, 19], "category": "shoes", "vestir_label": "footwear"},
]

GROUP_LAYER_HINT = {
    "top": "upper",
    "dress": "dress",
    "pants": "lower",
    "skirt": "lower",
    "shoes": "shoes",
    "socks": "shoes",
    "hat": "hat",
}


def extract_garment_rgba(
    original_image_rgb: np.ndarray,
    semantic_map: np.ndarray,
    label_ids: List[int],
) -> np.ndarray:
    if semantic_map.shape[:2] != original_image_rgb.shape[:2]:
        semantic_map = cv2.resize(
            semantic_map.astype(np.uint8),
            (original_image_rgb.shape[1], original_image_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    mask = np.zeros(semantic_map.shape, dtype=bool)
    for lid in label_ids:
        mask |= semantic_map == lid

    rgba = np.zeros((*original_image_rgb.shape[:2], 4), dtype=np.uint8)
    rgba[..., :3] = original_image_rgb
    rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
    return rgba


def _internal_holes(mask: np.ndarray) -> np.ndarray:
    """Return alpha=0 holes fully enclosed by foreground."""
    if mask.size == 0:
        return np.zeros_like(mask)
    fg = (mask > 0).astype(np.uint8) * 255
    inv = cv2.bitwise_not(fg)
    flood = inv.copy()
    flood_mask = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 0)
    holes = np.where(flood > 0, 255, 0).astype(np.uint8)
    return holes


def _smooth_alpha(alpha: np.ndarray) -> np.ndarray:
    """Smooth edge band only; keep repaired interior opaque to avoid new holes."""
    filled = MaskCleanup.fill_holes(alpha)
    interior = filled > 200
    blurred = cv2.GaussianBlur(filled, (3, 3), sigmaX=0.8, sigmaY=0.8)
    out = np.where(interior, 255, blurred)
    out = np.where(out < 20, 0, out)
    return out.astype(np.uint8)

# SCHP LIP body-part labels to subtract from garment masks (not clothing classes).
BODY_LABELS_DEFAULT = (
    "face",
    "hair",
    "torso-skin",
    "left-arm",
    "right-arm",
    "left-leg",
    "right-leg",
)

# FASHN human-parser body labels (aliases merged at lookup time).
FASHN_BODY_ALIASES = {
    "face": ("face",),
    "hair": ("hair",),
    "torso-skin": ("torso-skin", "torso"),
    "left-arm": ("left-arm", "arms"),
    "right-arm": ("right-arm", "arms"),
    "left-leg": ("left-leg", "legs"),
    "right-leg": ("right-leg", "legs"),
}

BODY_LABELS_BY_GARMENT = {
    # Keep sleeves/hands — subtracting arms punched holes in long-sleeve tops.
    "top_garment": ("face", "hair", "torso-skin"),
    "outerwear": ("face", "hair", "torso-skin"),
    # Subtract torso/arms from pants; FASHN torso+arms bleed into dark trousers.
    "bottom_garment": ("face", "torso-skin", "left-arm", "right-arm", "top"),
    "footwear": ("face", "left-leg", "right-leg", "torso-skin"),
    "hat": ("face", "hair"),
    "left_shoe": ("left-leg", "torso-skin"),
    "right_shoe": ("right-leg", "torso-skin"),
}


@dataclass
class BodyMaskBundle:
    body_mask: np.ndarray
    skin_source: str  # schp | ycrcb | schp+ycrcb
    body_pixels: int = 0


@dataclass
class CleanupResult:
    final_mask: np.ndarray
    completed_bgr: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


def _schp_limb_mask(
    schp_label_masks: Dict[str, np.ndarray],
    shape: Tuple[int, int],
    parts: Tuple[str, ...],
) -> np.ndarray:
    h, w = shape
    limb = np.zeros((h, w), dtype=np.uint8)
    for part_name in parts:
        aliases = FASHN_BODY_ALIASES.get(part_name, (part_name,))
        part_mask = None
        for alias in aliases:
            candidate = schp_label_masks.get(alias)
            if candidate is not None and np.any(candidate > 0):
                part_mask = candidate if part_mask is None else cv2.bitwise_or(part_mask, candidate)
        if part_mask is not None and np.any(part_mask > 0):
            if part_mask.shape[:2] != (h, w):
                part_mask = cv2.resize(part_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            limb = cv2.bitwise_or(limb, (part_mask > 0).astype(np.uint8) * 255)
    return limb


def _garment_median_luminance(crop_bgr: np.ndarray, garment_mask: Optional[np.ndarray]) -> float:
    if garment_mask is None or not np.any(garment_mask > 0):
        return 0.0
    ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    vals = ycrcb[:, :, 0][garment_mask > 0]
    return float(np.median(vals)) if vals.size else 0.0


def _ycrcb_skin_mask(crop_bgr: np.ndarray, allowed_mask: Optional[np.ndarray] = None) -> np.ndarray:
    ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    skin = (cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 135)
    out = (skin.astype(np.uint8) * 255)
    if allowed_mask is not None:
        out = cv2.bitwise_and(out, (allowed_mask > 0).astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(out, kernel, iterations=1)


def _adaptive_skin_mask(
    crop_bgr: np.ndarray,
    garment_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """YCrCb skin detection; on light garments require chroma shift away from fabric."""
    ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    skin = (cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 135)

    if garment_mask is not None and np.any(garment_mask > 0):
        fabric_y = float(np.median(y[garment_mask > 0]))
        fabric_cr = float(np.median(cr[garment_mask > 0]))
        fabric_cb = float(np.median(cb[garment_mask > 0]))
        if fabric_y >= 140:
            chroma_dist = np.abs(cr.astype(np.float32) - fabric_cr) + np.abs(cb.astype(np.float32) - fabric_cb)
            skin &= chroma_dist >= 10
            skin &= cr.astype(np.float32) >= fabric_cr + 4

    out = (skin.astype(np.uint8) * 255)
    if garment_mask is not None:
        out = cv2.bitwise_and(out, (garment_mask > 0).astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(out, kernel, iterations=1)


def _exposed_skin_on_garment(
    crop_bgr: np.ndarray,
    schp_label_masks: Dict[str, np.ndarray],
    label: str,
    garment_mask: Optional[np.ndarray],
) -> np.ndarray:
    """Skin/hands visible through or over the garment — remove and inpaint with fabric."""
    h, w = crop_bgr.shape[:2]
    if label in {"top_garment", "outerwear"}:
        limb_parts = ("left-arm", "right-arm", "torso-skin", "face")
    elif label == "bottom_garment":
        limb_parts = ("left-arm", "right-arm", "torso-skin")
    else:
        return np.zeros((h, w), dtype=np.uint8)

    limb = _schp_limb_mask(schp_label_masks, (h, w), limb_parts)
    skin = _adaptive_skin_mask(crop_bgr, garment_mask)
    exposed = cv2.bitwise_and(limb, skin)
    if garment_mask is not None:
        exposed = cv2.bitwise_and(exposed, (garment_mask > 0).astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(exposed, kernel, iterations=1)


def build_body_mask_from_schp(
    label_masks: Dict[str, np.ndarray],
    label: str,
    shape: Tuple[int, int],
) -> np.ndarray:
    h, w = shape
    body = np.zeros((h, w), dtype=np.uint8)
    parts = BODY_LABELS_BY_GARMENT.get(label, BODY_LABELS_DEFAULT)
    for part_name in parts:
        aliases = FASHN_BODY_ALIASES.get(part_name, (part_name,))
        part_mask = None
        for alias in aliases:
            candidate = label_masks.get(alias)
            if candidate is not None and np.any(candidate > 0):
                part_mask = candidate if part_mask is None else cv2.bitwise_or(part_mask, candidate)
        if part_mask is not None and np.any(part_mask > 0):
            if part_mask.shape[:2] != (h, w):
                part_mask = cv2.resize(part_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            body = cv2.bitwise_or(body, (part_mask > 0).astype(np.uint8) * 255)
    return body


def build_body_mask_combined(
    crop_bgr: np.ndarray,
    label: str,
    *,
    schp_label_masks: Optional[Dict[str, np.ndarray]] = None,
    allowed_mask: Optional[np.ndarray] = None,
    garment_mask: Optional[np.ndarray] = None,
    landmarks: Optional[Dict[str, int]] = None,
) -> BodyMaskBundle:
    h, w = crop_bgr.shape[:2]
    body = np.zeros((h, w), dtype=np.uint8)
    source_parts: List[str] = []
    skin_scope = garment_mask if garment_mask is not None else allowed_mask

    if schp_label_masks:
        schp_body = build_body_mask_from_schp(schp_label_masks, label, (h, w))
        if np.any(schp_body > 0):
            body = cv2.bitwise_or(body, schp_body)
            source_parts.append("schp")
        if label in {"top_garment", "outerwear", "bottom_garment"}:
            exposed_skin = _exposed_skin_on_garment(
                crop_bgr,
                schp_label_masks,
                label,
                skin_scope,
            )
            if np.any(exposed_skin > 0):
                body = cv2.bitwise_or(body, exposed_skin)
                source_parts.append("limb-skin")

    # Dark tops only: broad YCrCb on garment mask. Light fabric matches skin heuristics and
    # gets punched through — rely on limb-skin (above) for pale shirts.
    if (
        label in {"top_garment", "outerwear"}
        and skin_scope is not None
        and _garment_median_luminance(crop_bgr, skin_scope) < 140
    ):
        ycrcb_body = _ycrcb_skin_mask(crop_bgr, skin_scope)
        if np.any(ycrcb_body > 0):
            body = cv2.bitwise_or(body, ycrcb_body)
            source_parts.append("ycrcb-garment")
    elif label != "bottom_garment" and not schp_label_masks:
        ycrcb_body = _ycrcb_skin_mask(crop_bgr, allowed_mask)
        if np.any(ycrcb_body > 0):
            body = cv2.bitwise_or(body, ycrcb_body)
            source_parts.append("ycrcb")

    if allowed_mask is not None:
        body = cv2.bitwise_and(body, (allowed_mask > 0).astype(np.uint8) * 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    body = cv2.dilate(body, kernel, iterations=1)
    source = "+".join(source_parts) if source_parts else "none"
    return BodyMaskBundle(body_mask=body, skin_source=source, body_pixels=int(np.sum(body > 0)))


def try_load_schp_label_masks(crop_bgr: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    try:
        from pipeline.parsing.human_parse import run_human_parse

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        parsing_result, _parser = run_human_parse(crop_rgb)
        return parsing_result.label_masks
    except Exception as exc:
        logger.debug("Human parser unavailable for garment cleanup: %s", exc)
        return None


def _split_hole_components(
    holes_mask: np.ndarray,
    small_max_area: int,
) -> Tuple[np.ndarray, np.ndarray]:
    small = np.zeros_like(holes_mask)
    large = np.zeros_like(holes_mask)
    if not np.any(holes_mask > 0):
        return small, large

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(holes_mask, connectivity=8)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        component = (labels == idx).astype(np.uint8) * 255
        if area <= small_max_area:
            small = cv2.bitwise_or(small, component)
        else:
            large = cv2.bitwise_or(large, component)
    return small, large


def _maybe_waist_amodal_fill(
    label: str,
    garment_mask: np.ndarray,
    body_mask: np.ndarray,
    allowed_mask: Optional[np.ndarray],
    landmarks: Optional[Dict[str, int]],
) -> np.ndarray:
    if label != "bottom_garment" or not np.any(garment_mask > 0):
        return garment_mask

    h, w = garment_mask.shape[:2]
    hip_row = int(h * 0.55)
    if landmarks and "hip_row" in landmarks:
        hip_row = int(landmarks["hip_row"])

    ys, _ = np.where(garment_mask > 0)
    if len(ys) == 0:
        return garment_mask
    top_y = int(ys.min())
    if top_y > hip_row - int(h * 0.05):
        return garment_mask

    blocked = cv2.bitwise_or(body_mask, np.zeros_like(garment_mask))
    if allowed_mask is not None:
        blocked = cv2.bitwise_or(blocked, cv2.bitwise_not((allowed_mask > 0).astype(np.uint8) * 255))

    completion = occlusion_repair.complete_occluded_garment(
        label,
        garment_mask,
        allowed_mask=allowed_mask,
        blocked_mask=blocked,
    )
    return completion.mask


def finalize_garment_mask_for_export(
    mask: np.ndarray,
    label: str,
    *,
    allowed_mask: Optional[np.ndarray] = None,
    blocked_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fill internal holes and bridge fragmented SegFormer regions before RGBA export."""
    if not np.any(mask > 0):
        return mask

    out = MaskCleanup.repair_silhouette(mask, label=label)
    return constrain_mask(out, allowed_mask, blocked_mask)


def cleanup_garment_asset(
    crop_bgr: np.ndarray,
    garment_mask: np.ndarray,
    label: str,
    *,
    schp_label_masks: Optional[Dict[str, np.ndarray]] = None,
    allowed_mask: Optional[np.ndarray] = None,
    blocked_mask: Optional[np.ndarray] = None,
    landmarks: Optional[Dict[str, int]] = None,
    run_grabcut: bool = False,
    local_bbox: Optional[List[float]] = None,
    leave_body_holes_transparent: bool = False,
) -> CleanupResult:
    """
    Produce a garment-only mask and inpainted BGR crop ready for RGBA export.

    Order: constrain → subtract body → repair holes → constrained amodal fill → optional GrabCut.
    """
    h, w = crop_bgr.shape[:2]
    visible = constrain_mask(garment_mask, allowed_mask, blocked_mask)
    before_pixels = int(np.sum(visible > 0))

    body_bundle = build_body_mask_combined(
        crop_bgr,
        label,
        schp_label_masks=schp_label_masks,
        allowed_mask=allowed_mask,
        garment_mask=visible,
        landmarks=landmarks,
    )
    body_mask = body_bundle.body_mask
    if blocked_mask is not None:
        body_mask = cv2.bitwise_or(body_mask, (blocked_mask > 0).astype(np.uint8) * 255)

    garment_core = cv2.subtract(visible, body_mask)
    holes = cv2.bitwise_and(visible, body_mask)
    hole_pixels = int(np.sum(holes > 0))

    small_max = max(120, int(h * w * 0.008))
    small_holes, large_holes = _split_hole_components(holes, small_max)

    working_mask = garment_core.copy()
    completed_bgr = crop_bgr.copy()

    if not leave_body_holes_transparent:
        if np.any(small_holes > 0):
            completed_bgr = occlusion_repair.inpaint_missing_texture(
                completed_bgr, working_mask, small_holes
            )
            working_mask = cv2.bitwise_or(working_mask, small_holes)

        amodal_meta: Dict[str, Any] = {"amodal_fill_applied": False, "amodal_missing_pixels": 0}
        if label in occlusion_repair.AMODAL_FILL_LABELS:
            fill_blocked = body_mask.copy()
            if blocked_mask is not None:
                fill_blocked = cv2.bitwise_or(fill_blocked, (blocked_mask > 0).astype(np.uint8) * 255)

            if np.any(large_holes > 0) or label == "bottom_garment":
                completion = occlusion_repair.complete_occluded_garment(
                    label,
                    working_mask,
                    allowed_mask=allowed_mask,
                    blocked_mask=fill_blocked,
                )
                working_mask = completion.mask
                amodal_meta = completion.metadata
                if np.any(completion.missing_mask > 0):
                    completed_bgr = occlusion_repair.inpaint_missing_texture(
                        completed_bgr,
                        garment_core,
                        completion.missing_mask,
                    )

            working_mask = _maybe_waist_amodal_fill(
                label, working_mask, body_mask, allowed_mask, landmarks
            )

        unfilled_holes = cv2.bitwise_and(holes, cv2.bitwise_not(working_mask))
        if np.any(unfilled_holes > 0):
            completed_bgr = occlusion_repair.inpaint_missing_texture(
                completed_bgr, working_mask, unfilled_holes
            )
            working_mask = cv2.bitwise_or(working_mask, unfilled_holes)
    else:
        amodal_meta = {"amodal_fill_applied": False, "amodal_missing_pixels": 0}

    working_mask = constrain_mask(working_mask, allowed_mask, blocked_mask)

    grabcut_applied = False
    if run_grabcut and label in {"top_garment", "bottom_garment", "footwear", "outerwear"}:
        bbox = local_bbox
        if bbox is None:
            ys, xs = np.where(working_mask > 0)
            if len(xs) > 0:
                bbox = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        if bbox is not None:
            try:
                refined = garment_refiner.refine_garment_mask(
                    crop_bgr,
                    working_mask,
                    bbox,
                    iterations=2,
                    allowed_mask=allowed_mask,
                    blocked_mask=body_mask,
                )
                working_mask = constrain_mask(refined, allowed_mask, blocked_mask)
                grabcut_applied = True
            except Exception as exc:
                logger.debug("GrabCut during cleanup skipped for %s: %s", label, exc)

    final_mask = finalize_garment_mask_for_export(
        working_mask,
        label,
        allowed_mask=allowed_mask,
        blocked_mask=blocked_mask,
    )
    # Step B: fill enclosed transparent holes via inpaint (skip for worn FASHN export).
    enclosed_holes = _internal_holes(final_mask)
    if not leave_body_holes_transparent and np.any(enclosed_holes > 0):
        completed_bgr = cv2.inpaint(completed_bgr, enclosed_holes, 5, cv2.INPAINT_TELEA)
        final_mask = cv2.bitwise_or(final_mask, enclosed_holes)
    # Step C: smooth alpha edges while preserving hard background.
    final_mask = _smooth_alpha(final_mask)

    after_pixels = int(np.sum(final_mask > 0))
    hole_inpainted = int(np.sum(small_holes > 0))

    metadata = {
        "cleanup_applied": True,
        "parser_skin_source": body_bundle.skin_source,
        "body_pixels_removed": hole_pixels,
        "hole_pixels_inpainted": hole_inpainted,
        "garment_pixels_before_cleanup": before_pixels,
        "garment_pixels_after_cleanup": after_pixels,
        "grabcut_after_cleanup": grabcut_applied,
        "enclosed_holes_filled": int(np.sum(enclosed_holes > 0)),
        **amodal_meta,
    }
    return CleanupResult(final_mask=final_mask, completed_bgr=completed_bgr, metadata=metadata)


def export_garment_rgba(
    crop_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    label: str,
    smooth_edges: bool = True,
) -> np.ndarray:
    """Worn-garment RGBA: original crop RGB + mask alpha (no inpaint fill)."""
    alpha = ((mask > 0).astype(np.uint8) * 255)
    if smooth_edges:
        alpha = _smooth_alpha(alpha)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgba = np.zeros((*crop_bgr.shape[:2], 4), dtype=np.uint8)
    fg = alpha >= 8
    rgba[fg, :3] = rgb[fg]
    rgba[:, :, 3] = alpha
    return rgba


def cleanup_rgba_crop(
    rgba: np.ndarray,
    label: str = "top_garment",
    *,
    preserve_parser_silhouette: bool = False,
) -> np.ndarray:
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return rgba

    rgba = rgba.copy()
    alpha = rgba[:, :, 3]

    alpha = MaskCleanup.repair_silhouette(alpha, label=label)
    rgba[:, :, 3] = alpha

    alpha = rgba[:, :, 3]
    h, w = alpha.shape
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    alpha_copy = alpha.copy()
    cv2.floodFill(alpha_copy, flood_mask, (0, 0), 255)
    interior_holes = cv2.bitwise_not(alpha_copy)
    holes = (alpha == 0) & (interior_holes == 255)
    if holes.any() and not preserve_parser_silhouette:
        inpaint_mask = holes.astype(np.uint8) * 255
        rgb_bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        rgb_filled = cv2.inpaint(rgb_bgr, inpaint_mask, 5, cv2.INPAINT_TELEA)
        rgba[:, :, :3] = cv2.cvtColor(rgb_filled, cv2.COLOR_BGR2RGB)
        rgba[holes, 3] = 255

    rgba[:, :, 3] = _smooth_alpha(rgba[:, :, 3])

    ys, xs = np.where(rgba[:, :, 3] > 0)
    if len(xs) > 0 and len(ys) > 0:
        padding = 10
        x1 = max(0, int(xs.min()) - padding)
        y1 = max(0, int(ys.min()) - padding)
        x2 = min(rgba.shape[1], int(xs.max()) + padding + 1)
        y2 = min(rgba.shape[0], int(ys.max()) + padding + 1)
        rgba = rgba[y1:y2, x1:x2]

    return rgba


def build_parts_from_semantic_map(
    image_bgr: np.ndarray,
    semantic_map: np.ndarray,
    *,
    job_id: str,
    person_index: int,
    crop_x1: int = 0,
    crop_y1: int = 0,
    min_pixels: int = 500,
    parser_used: str = "schp",
) -> List[Dict[str, Any]]:
    from pipeline.services.storage_service import storage_service
    from pipeline.config import settings

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_bgr.shape[:2]
    parts: List[Dict[str, Any]] = []

    dress_pixels = int(np.sum(np.isin(semantic_map, [6])))
    dress_dominant = dress_pixels >= max(min_pixels * 2, int(h * w * 0.05))
    skip_groups = {"top", "pants", "skirt"} if dress_dominant else set()

    for group in GARMENT_GROUPS:
        if group["name"] in skip_groups:
            continue

        raw_mask = np.zeros((h, w), dtype=np.uint8)
        for lid in group["labels"]:
            raw_mask[semantic_map == lid] = 255
        pixel_area = int(np.sum(raw_mask > 0))
        if pixel_area < min_pixels:
            continue

        vestir_label = str(group["vestir_label"])
        if vestir_label == "bottom_garment":
            raw_mask = MaskCleanup.bridge_bottom_garment_mask(raw_mask)
        cleanup_result = cleanup_garment_asset(
            image_bgr,
            raw_mask,
            vestir_label,
            schp_label_masks=None,
            run_grabcut=False,
        )
        final_mask = cleanup_result.final_mask
        final_pixel_area = int(np.sum(final_mask > 0))
        if final_pixel_area < min_pixels // 2:
            continue

        full_rgba = cv2.cvtColor(cleanup_result.completed_bgr, cv2.COLOR_BGR2RGBA)
        full_rgba[:, :, 3] = final_mask
        rgba_clean = cleanup_rgba_crop(full_rgba, label=vestir_label)
        if rgba_clean.size == 0 or int(np.sum(rgba_clean[:, :, 3] > 0)) < min_pixels // 2:
            continue

        ys, xs = np.where(final_mask > 0)
        local_x1, local_y1 = int(xs.min()), int(ys.min())
        local_x2, local_y2 = int(xs.max()) + 1, int(ys.max()) + 1

        part_id = f"{job_id}_person_{person_index}_schp_{group['name']}"
        rgba_crop_path = storage_service.save_crop_rgba(rgba_clean, part_id)

        mask_path = settings.storage_dir / "crops" / f"{part_id}_mask.png"
        cv2.imwrite(str(mask_path), final_mask)

        gbx1 = local_x1 + crop_x1
        gby1 = local_y1 + crop_y1
        gbw = local_x2 - local_x1
        gbh = local_y2 - local_y1

        parts.append({
            "label": vestir_label,
            "rgba_crop_path": storage_service.get_relative_path(rgba_crop_path),
            "mask_path": storage_service.get_relative_path(mask_path),
            "bbox": [gbx1, gby1, gbw, gbh],
            "pixel_area": final_pixel_area,
            "confidence": 0.85,
            "ingest": vestir_label not in {"accessory"},
            "parser_used": parser_used,
            "semantic_group": group["name"],
            "cleanup_applied": True,
            **cleanup_result.metadata,
        })

    parts.sort(key=lambda p: p["pixel_area"], reverse=True)
    return parts
