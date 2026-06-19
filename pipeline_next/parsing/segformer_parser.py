import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pipeline_next.config import settings
from pipeline_next.parsing.schp.labels import LIP_LABEL_TO_ID
from pipeline_next.parsing.garment_refiner import garment_refiner
from pipeline_next.parsing.mask_cleanup import MaskCleanup
from pipeline_next.parsing.garment_cleanup import cleanup_garment_asset, cleanup_rgba_crop, try_load_schp_label_masks
from pipeline_next.parsing.gemini_completeness import find_missing_garments, extract_missing_mask
from pipeline_next.parsing.occlusion_repair import crop_mask, occlusion_repair
from pipeline_next.services.model_registry import model_registry
from pipeline_next.services.storage_service import storage_service

logger = logging.getLogger("VestirAI.SegFormerParser")


def _normalize_label(label: str) -> str:
    return label.strip().lower().replace("_", "-").replace(" ", "-")


# mattmdjaga/segformer_b2_clothes class names → LIP label indices
SEGFORMER_LABEL_TO_LIP: Dict[str, int] = {
    "background": 0,
    "hat": 1,
    "hair": 2,
    "glove": 3,
    "sunglasses": 4,
    "upper-clothes": 5,
    "upper-clothing": 5,
    "shirt": 5,
    "top": 5,
    "dress": 6,
    "coat": 7,
    "jacket": 7,
    "socks": 8,
    "pants": 9,
    "trousers": 9,
    "jeans": 9,
    "shorts": 9,
    "torso-skin": 10,
    "scarf": 11,
    "skirt": 12,
    "face": 13,
    "left-arm": 14,
    "right-arm": 15,
    "left-leg": 16,
    "right-leg": 17,
    "left-shoe": 18,
    "right-shoe": 19,
    "shoe": 18,
    "shoes": 18,
    "footwear": 18,
    "belt": 0,
    "bag": 0,
    "jumpsuits": 9,
}


def companion_mask_path(rgba_crop_path: str) -> Path:
    """Resolve mask PNG path from an rgba crop relative path (avoids double-path bugs)."""
    rel = str(rgba_crop_path).replace("\\", "/").split("/")[-1]
    stem = Path(rel).stem
    return settings.storage_dir / "crops" / f"{stem}_mask.png"


def infer_clothing_masks(
    crop_bgr: np.ndarray,
    person_mask: np.ndarray,
) -> tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Run SegFormer once on a person crop and return per-garment binary masks.
    Masks exclude arms/face/legs — suitable for crossed-arm poses.
    """
    empty: Dict[str, np.ndarray] = {}
    segformer_bundle = model_registry.get_segformer()
    if segformer_bundle is None:
        return empty, np.zeros(crop_bgr.shape[:2], dtype=np.float32)

    processor, model = segformer_bundle
    h, w = crop_bgr.shape[:2]
    support = (person_mask > 0).astype(np.uint8) * 255 if person_mask is not None else np.ones((h, w), np.uint8) * 255

    neutral = crop_bgr.copy()
    neutral[support == 0] = 128
    crop_rgb = cv2.cvtColor(neutral, cv2.COLOR_BGR2RGB)

    device = next(model.parameters()).device
    inputs = processor(images=crop_rgb, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    upsampled_logits = F.interpolate(
        logits,
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    probs = torch.softmax(upsampled_logits, dim=1)
    conf_tensor, pred_tensor = probs.max(dim=1)
    seg_map = pred_tensor.squeeze(0).cpu().numpy().astype(np.uint8)
    confidence_map = conf_tensor.squeeze(0).cpu().numpy().astype(np.float32)

    id_to_label = {
        int(idx): _normalize_label(str(label))
        for idx, label in getattr(model.config, "id2label", {}).items()
    }
    parser = SegFormerParser()
    raw_masks = parser._build_raw_masks(seg_map, id_to_label, support)

    # Drop low-confidence SegFormer pixels (reduces background leak and jagged edges).
    from pipeline_next.parsing.mask_refinement import apply_confidence_gate, refine_binary_mask

    conf_min = float(getattr(settings, "segformer_confidence_min", 0.35))
    gated_masks: Dict[str, np.ndarray] = {}
    for key, m in raw_masks.items():
        gated = apply_confidence_gate(m, confidence_map, min_conf=conf_min)
        if np.any(gated > 0):
            gated_masks[key] = refine_binary_mask(gated, label=key, aggressive=False)
    raw_masks = gated_masks

    coat_mask = np.zeros((h, w), dtype=np.uint8)
    for class_id, model_label in id_to_label.items():
        if model_label in {"coat", "jacket", "outerwear"}:
            coat_mask = cv2.bitwise_or(coat_mask, (seg_map == class_id).astype(np.uint8) * 255)
    if np.any(coat_mask > 0):
        coat_mask = cv2.bitwise_and(coat_mask, support)
        raw_masks["outerwear"] = coat_mask

    return raw_masks, confidence_map


def get_segformer_label_map(image_rgb: np.ndarray) -> Optional[np.ndarray]:
    """Run SegFormer inference and return an H×W LIP-compatible integer label map."""
    segformer_bundle = model_registry.get_segformer()
    if segformer_bundle is None:
        return None

    processor, model = segformer_bundle
    h, w = image_rgb.shape[:2]
    device = next(model.parameters()).device
    inputs = processor(images=image_rgb, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    upsampled_logits = F.interpolate(
        logits,
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    segformer_labels = upsampled_logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    id_to_label = {
        int(idx): _normalize_label(str(label))
        for idx, label in getattr(model.config, "id2label", {}).items()
    }

    lip_map = np.zeros_like(segformer_labels, dtype=np.uint8)
    for sf_id, name in id_to_label.items():
        lip_id = SEGFORMER_LABEL_TO_LIP.get(name)
        if lip_id is None:
            lip_id = LIP_LABEL_TO_ID.get(name, 0)
        lip_map[segformer_labels == sf_id] = lip_id

    if not np.any(lip_map > 0):
        return None
    return lip_map


class SegFormerParser:
    """
    True SegFormer clothes parser for selected group-photo people.

    The model emits clothing semantic labels. This helper maps those labels into
    the app's stable parsed-part names so the existing UI, wardrobe store, and
    composer alignment can continue unchanged.
    """

    LABEL_GROUPS = {
        "top_garment": {"upper-clothes", "upper-clothing", "shirt", "t-shirt", "top", "dress"},
        "bottom_garment": {"pants", "trousers", "jeans", "skirt", "shorts"},
        "footwear": {"left-shoe", "right-shoe", "shoe", "shoes", "footwear"},
        "hat": {"hat", "cap", "beanie"},
        "bag": {"bag", "backpack", "handbag", "purse"},
        "accessory": {"scarf", "glove", "sunglasses", "belt"},
    }

    INGEST_LABELS = {"top_garment", "bottom_garment", "footwear", "hat"}
    MISSING_MAP = {
        "top": "top_garment",
        "jacket": "top_garment",
        "vest": "top_garment",
        "dress": "top_garment",
        "pants": "bottom_garment",
        "shorts": "bottom_garment",
        "skirt": "bottom_garment",
        "shoes": "footwear",
        "socks": "footwear",
        "hat": "hat",
    }

    def parse_clothing_layers(
        self,
        img_bgr: np.ndarray,
        person_mask: np.ndarray,
        person_box: List[float],
        job_id: str,
        person_index: int,
        blocked_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        segformer_bundle = model_registry.get_segformer()
        if segformer_bundle is None:
            raise RuntimeError("SegFormer model is not available. Check model download/cache status.")

        processor, model = segformer_bundle

        h_img, w_img = img_bgr.shape[:2]
        px1, py1, px2, py2 = [int(v) for v in person_box]
        pad_x = int(max(8, (px2 - px1) * 0.04))
        pad_y = int(max(8, (py2 - py1) * 0.04))
        crop_x1 = max(0, px1 - pad_x)
        crop_y1 = max(0, py1 - pad_y)
        crop_x2 = min(w_img, px2 + pad_x)
        crop_y2 = min(h_img, py2 + pad_y)

        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1
        if crop_w <= 10 or crop_h <= 10:
            raise ValueError(f"Selected person crop is too small: {crop_w}x{crop_h}")

        person_crop_bgr = img_bgr[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        person_mask_crop = person_mask[crop_y1:crop_y2, crop_x1:crop_x2]
        blocked_mask_crop = crop_mask(blocked_mask, crop_x1, crop_y1, crop_x2, crop_y2)
        visible_support_mask = person_mask_crop.copy()
        if blocked_mask_crop is not None:
            visible_support_mask[blocked_mask_crop > 0] = 0

        neutral_crop = person_crop_bgr.copy()
        neutral_crop[visible_support_mask == 0] = 128
        crop_rgb = cv2.cvtColor(neutral_crop, cv2.COLOR_BGR2RGB)

        device = next(model.parameters()).device
        inputs = processor(images=crop_rgb, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

        upsampled_logits = F.interpolate(
            logits,
            size=(crop_h, crop_w),
            mode="bilinear",
            align_corners=False,
        )
        probs = torch.softmax(upsampled_logits, dim=1)
        conf_tensor, pred_tensor = probs.max(dim=1)
        seg_map = pred_tensor.squeeze(0).cpu().numpy().astype(np.uint8)
        confidence_map = conf_tensor.squeeze(0).cpu().numpy().astype(np.float32)

        id_to_label = {
            int(idx): _normalize_label(str(label))
            for idx, label in getattr(model.config, "id2label", {}).items()
        }
        raw_masks = self._build_raw_masks(seg_map, id_to_label, visible_support_mask)
        label_evidence = self._build_label_evidence(seg_map, id_to_label, visible_support_mask)

        cutout_result = self._save_selected_person_cutout(
            person_crop_bgr,
            visible_support_mask,
            job_id,
            person_index,
            crop_x1,
            crop_y1,
            crop_w,
            crop_h,
        )
        parts = self._save_parts(
            person_crop_bgr,
            raw_masks,
            confidence_map,
            job_id,
            person_index,
            crop_x1,
            crop_y1,
            visible_support_mask,
            blocked_mask_crop,
            label_evidence,
        )
        parts = self._append_missing_parts_via_gemini(
            person_crop_bgr,
            parts,
            job_id,
            person_index,
            crop_x1,
            crop_y1,
        )

        return {
            "person_id": f"person_{job_id}_{person_index}",
            "cutout": cutout_result,
            "parts": parts,
            "parser_used": "segformer",
        }

    def _append_missing_parts_via_gemini(
        self,
        person_crop_bgr: np.ndarray,
        parts: List[Dict[str, Any]],
        job_id: str,
        person_index: int,
        crop_x1: int,
        crop_y1: int,
    ) -> List[Dict[str, Any]]:
        detected = [str(p.get("label", "")).lower() for p in parts]
        missing = find_missing_garments(person_crop_bgr, detected)
        out = list(parts)
        for item in missing:
            try:
                extracted = extract_missing_mask(person_crop_bgr, item)
                if not extracted:
                    continue
                mask = extracted["mask"]
                if int(np.sum(mask > 0)) < 100:
                    continue
                x1, y1, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
                x2, y2 = x1 + w, y1 + h
                rgba_crop = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGBA)
                rgba_crop[:, :, 3] = mask
                rgba_crop = rgba_crop[y1:y2, x1:x2]
                label = self.MISSING_MAP.get(item, "accessory")
                part_id = f"{job_id}_person_{person_index}_segformer_missing_{item}"
                rgba_path = storage_service.save_crop_rgba(rgba_crop, part_id)
                out.append({
                    "label": label,
                    "rgba_crop_path": storage_service.get_relative_path(rgba_path),
                    "bbox": [x1 + crop_x1, y1 + crop_y1, w, h],
                    "pixel_area": int(np.sum(mask > 0)),
                    "confidence": 0.5,
                    "ingest": label in self.INGEST_LABELS,
                    "parser_used": "segformer",
                    "source": "gemini_completeness_pass",
                })
            except Exception as exc:  # noqa: BLE001
                logger.debug("Gemini completeness append failed: %s", exc)
        return out

    def _build_raw_masks(
        self,
        seg_map: np.ndarray,
        id_to_label: Dict[int, str],
        person_mask_crop: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        h, w = seg_map.shape[:2]
        raw_masks: Dict[str, np.ndarray] = {}

        for app_label, model_labels in self.LABEL_GROUPS.items():
            combined = np.zeros((h, w), dtype=np.uint8)
            for class_id, model_label in id_to_label.items():
                if model_label in model_labels:
                    combined = cv2.bitwise_or(combined, (seg_map == class_id).astype(np.uint8) * 255)

            if np.any(combined > 0):
                combined = cv2.bitwise_and(combined, person_mask_crop)
                raw_masks[app_label] = combined

        return raw_masks

    def _build_label_evidence(
        self,
        seg_map: np.ndarray,
        id_to_label: Dict[int, str],
        person_mask_crop: np.ndarray,
    ) -> Dict[str, Dict[str, Any]]:
        evidence: Dict[str, Dict[str, Any]] = {}
        active = person_mask_crop > 0
        if not np.any(active):
            return evidence

        for app_label, model_labels in self.LABEL_GROUPS.items():
            counts: Dict[str, int] = {}
            total = 0
            for class_id, model_label in id_to_label.items():
                if model_label not in model_labels:
                    continue
                cls_mask = (seg_map == class_id) & active
                cnt = int(np.sum(cls_mask))
                if cnt <= 0:
                    continue
                counts[model_label] = cnt
                total += cnt

            if total <= 0:
                continue

            shares = {name: round(cnt / float(total), 4) for name, cnt in counts.items()}
            top_label = max(shares.items(), key=lambda item: item[1])[0]
            evidence[app_label] = {
                "scores": shares,
                "top_label": top_label,
                "top_share": shares[top_label],
                "total_pixels": total,
            }
        return evidence

    def _save_selected_person_cutout(
        self,
        person_crop_bgr: np.ndarray,
        person_mask_crop: np.ndarray,
        job_id: str,
        person_index: int,
        crop_x1: int,
        crop_y1: int,
        crop_w: int,
        crop_h: int,
    ) -> Dict[str, Any]:
        cutout_rgba = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGBA)
        cutout_rgba[:, :, 3] = person_mask_crop
        item_id = f"person_{job_id}_{person_index}_segformer"
        crop_path = storage_service.save_crop_rgba(cutout_rgba, item_id)

        mask_path = settings.storage_dir / "crops" / f"{item_id}_mask.png"
        cv2.imwrite(str(mask_path), person_mask_crop)

        coverage_ratio = float(np.sum(person_mask_crop > 0) / max(1, crop_w * crop_h))
        return {
            "rgba_crop_path": storage_service.get_relative_path(crop_path),
            "mask_path": storage_service.get_relative_path(mask_path),
            "coverage_ratio": round(coverage_ratio, 4),
            "method_used": "segformer",
            "bbox": [crop_x1, crop_y1, crop_w, crop_h],
            "contour_polygon": [],
        }

    def _save_parts(
        self,
        person_crop_bgr: np.ndarray,
        raw_masks: Dict[str, np.ndarray],
        confidence_map: np.ndarray,
        job_id: str,
        person_index: int,
        crop_x1: int,
        crop_y1: int,
        allowed_mask: np.ndarray,
        blocked_mask: Optional[np.ndarray],
        label_evidence: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        crop_h, crop_w = person_crop_bgr.shape[:2]
        min_area = max(80, int(crop_h * crop_w * 0.003))
        parts: List[Dict[str, Any]] = []

        schp_label_masks = try_load_schp_label_masks(person_crop_bgr)
        landmarks = {
            "shoulder_row": int(crop_h * 0.22),
            "hip_row": int(crop_h * 0.55),
        }

        for label, raw_mask in raw_masks.items():
            repair_result = occlusion_repair.repair(
                label,
                raw_mask,
                allowed_mask=allowed_mask,
                blocked_mask=blocked_mask,
                confidence_map=confidence_map,
            )
            preserve_components = 3 if label in {"top_garment", "outerwear"} else 2 if label in {"footwear", "accessory"} else 1
            fill_holes = label not in {"hat", "bag", "accessory", "footwear", "left_shoe", "right_shoe"}
            cleaned_mask, _, local_bbox = MaskCleanup.clean_mask(
                repair_result.mask,
                fill_holes=fill_holes,
                allowed_mask=allowed_mask,
                blocked_mask=blocked_mask,
                preserve_components=preserve_components,
                min_area=min_area,
            )
            pixel_area = int(np.sum(cleaned_mask > 0))
            if pixel_area < min_area:
                continue

            bx1, by1, bx2, by2 = [int(v) for v in local_bbox]
            if bx2 <= bx1 or by2 <= by1:
                continue

            grabcut_refined = False
            if label in {"top_garment", "bottom_garment", "footwear"}:
                refined_mask = garment_refiner.refine_garment_mask(
                    person_crop_bgr,
                    cleaned_mask,
                    local_bbox,
                    iterations=2,
                    allowed_mask=allowed_mask,
                    blocked_mask=blocked_mask,
                )
                cleaned_mask, _, local_bbox = MaskCleanup.clean_mask(
                    refined_mask,
                    fill_holes=fill_holes,
                    allowed_mask=allowed_mask,
                    blocked_mask=blocked_mask,
                    preserve_components=preserve_components,
                    min_area=min_area,
                )
                pixel_area = int(np.sum(cleaned_mask > 0))
                if pixel_area < min_area:
                    continue
                bx1, by1, bx2, by2 = [int(v) for v in local_bbox]
                if bx2 <= bx1 or by2 <= by1:
                    continue
                grabcut_refined = True

            active_conf = confidence_map[cleaned_mask > 0]
            confidence = float(active_conf.mean()) if active_conf.size else 0.0
            if confidence < 0.18:
                continue

            skin_ratio = self._skin_like_ratio(person_crop_bgr, cleaned_mask)
            if self._should_suppress_part(label, cleaned_mask, local_bbox, crop_h, crop_w, skin_ratio):
                continue

            cleanup_result = cleanup_garment_asset(
                person_crop_bgr,
                cleaned_mask,
                label,
                schp_label_masks=schp_label_masks,
                allowed_mask=allowed_mask,
                blocked_mask=blocked_mask,
                landmarks=landmarks,
                run_grabcut=grabcut_refined,
                local_bbox=local_bbox,
            )
            final_mask = cleanup_result.final_mask
            completed_bgr = cleanup_result.completed_bgr

            final_pixel_area = int(np.sum(final_mask > 0))
            if final_pixel_area < min_area:
                continue

            bx1, by1, bw, bh = cv2.boundingRect((final_mask > 0).astype(np.uint8))
            bx2 = bx1 + bw
            by2 = by1 + bh

            full_rgba = cv2.cvtColor(completed_bgr, cv2.COLOR_BGR2RGBA)
            full_rgba[:, :, 3] = final_mask
            rgba_crop = cleanup_rgba_crop(full_rgba, label=label)

            part_id = f"{job_id}_person_{person_index}_segformer_{label}"
            rgba_crop_path = storage_service.save_crop_rgba(rgba_crop, part_id)

            mask_path = settings.storage_dir / "crops" / f"{part_id}_mask.png"
            cv2.imwrite(str(mask_path), final_mask)

            repair_meta = repair_result.metadata
            part_evidence = (label_evidence or {}).get(label, {})
            parts.append({
                "label": label,
                "rgba_crop_path": storage_service.get_relative_path(rgba_crop_path),
                "mask_path": storage_service.get_relative_path(mask_path),
                "bbox": [bx1 + crop_x1, by1 + crop_y1, bx2 - bx1, by2 - by1],
                "pixel_area": final_pixel_area,
                "grabcut_refined": grabcut_refined,
                "confidence": round(confidence, 4),
                "ingest": label in self.INGEST_LABELS,
                "parser_used": "segformer",
                "label_evidence": part_evidence,
                "skin_like_ratio": round(skin_ratio, 4),
                **repair_meta,
                **cleanup_result.metadata,
            })

        # Merge overlapping parts with same label (duplicate suppression)
        merged = []
        for part in parts:
            mask_path = companion_mask_path(str(part.get("rgba_crop_path", "")))
            suppress = False
            for existing in merged:
                existing_mask_path = companion_mask_path(str(existing.get("rgba_crop_path", "")))
                try:
                    mask_a = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    mask_b = cv2.imread(str(existing_mask_path), cv2.IMREAD_GRAYSCALE)
                    if mask_a is None or mask_b is None:
                        continue
                    # Resize smaller mask to larger mask's size for IoU
                    h = max(mask_a.shape[0], mask_b.shape[0])
                    w = max(mask_a.shape[1], mask_b.shape[1])
                    if mask_a.shape != (h, w):
                        mask_a = cv2.resize(mask_a, (w, h))
                    if mask_b.shape != (h, w):
                        mask_b = cv2.resize(mask_b, (w, h))
                    intersection = np.logical_and(mask_a > 0, mask_b > 0).sum()
                    union = np.logical_or(mask_a > 0, mask_b > 0).sum()
                    iou = intersection / union if union > 0 else 0
                    if iou > 0.5 and part["label"] == existing["label"]:
                        suppress = True
                        # Keep the larger area part
                        if part["pixel_area"] > existing["pixel_area"]:
                            merged.remove(existing)
                            merged.append(part)
                        break
                except Exception:
                    continue
            if not suppress:
                merged.append(part)
        parts = merged

        parts.sort(key=lambda part: part["pixel_area"], reverse=True)
        return parts

    def _skin_like_ratio(self, crop_bgr: np.ndarray, mask: np.ndarray) -> float:
        if not np.any(mask > 0):
            return 0.0

        ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
        _, cr, cb = cv2.split(ycrcb)
        skin = (cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 135)
        active = mask > 0
        return float(np.sum(skin & active) / max(1, np.sum(active)))

    def _should_suppress_part(
        self,
        label: str,
        mask: np.ndarray,
        bbox: List[float],
        crop_h: int,
        crop_w: int,
        skin_ratio: float,
    ) -> bool:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)
        area_ratio = float(np.sum(mask > 0) / max(1, crop_h * crop_w))
        aspect = width / float(height)
        center_y = (y1 + y2) / 2.0 / max(1, crop_h)

        if label in {"bag", "accessory"}:
            # Hands are commonly mislabeled as purse/bag/accessory by clothes parsers.
            return skin_ratio > 0.30 or area_ratio < 0.025

        if label == "bottom_garment":
            if center_y < 0.45 or height < crop_h * 0.16:
                return True
            if aspect > 3.2 and area_ratio < 0.12:
                return True

        if label == "top_garment":
            if height < crop_h * 0.18 or area_ratio < 0.035:
                return True

        if label == "footwear":
            if center_y < 0.62 or area_ratio < 0.008:
                return True

        return False


segformer_parser = SegFormerParser()
