import cv2
import numpy as np
import logging
from typing import Dict, Any, Tuple, List
from pipeline_next.config import settings
from pipeline_next.parsing.human_parse import run_human_parse
from pipeline_next.parsing.semantic_mapper import semantic_mapper

logger = logging.getLogger("VestirAI.Extraction.FineParser")

class FineParserExtractor:
    """
    Decomposed module for Stage 1-4 of Human Ingestion:
    - Preprocessing & Isolation (CLAHE + Background neutralisation)
    - Topological landmarks estimation (Shoulder, Hip, Knee)
    - Semantic SCHP (CE2P) Parsing
    - Same-Color Waist Splitting
    """
    
    def isolate_and_preprocess(
        self, img_bgr: np.ndarray, person_mask: np.ndarray, x1: int, y1: int, x2: int, y2: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage 1: Extract crop, neutralize background, run CLAHE contrast adjustment."""
        person_crop_bgr = img_bgr[y1:y2, x1:x2].copy()
        person_mask_crop = person_mask[y1:y2, x1:x2]

        # Background neutralization
        person_crop_bgr[person_mask_crop == 0] = 128

        # Apply CLAHE on L channel
        lab = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        enhanced_lab = cv2.merge([l_enhanced, a, b])
        enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

        return enhanced_bgr, enhanced_rgb, person_mask_crop

    def estimate_pose_priors(
        self, crop_h: int, crop_w: int, mask_crop: np.ndarray
    ) -> Tuple[Dict[str, int], Dict[str, np.ndarray]]:
        """Stage 2: Estimate anatomical vertical zones (shoulders, hips, knees)."""
        shoulder_row = int(crop_h * 0.22)
        hip_row = int(crop_h * 0.55)
        knee_row = int(crop_h * 0.82)

        torso_prior = np.zeros((crop_h, crop_w), dtype=np.uint8)
        torso_prior[shoulder_row:hip_row, :] = mask_crop[shoulder_row:hip_row, :]

        legs_prior = np.zeros((crop_h, crop_w), dtype=np.uint8)
        legs_prior[hip_row:knee_row, :] = mask_crop[hip_row:knee_row, :]

        feet_prior = np.zeros((crop_h, crop_w), dtype=np.uint8)
        feet_prior[knee_row:crop_h, :] = mask_crop[knee_row:crop_h, :]

        landmarks = {
            "shoulder_row": shoulder_row,
            "hip_row": hip_row,
            "knee_row": knee_row
        }
        prior_masks = {
            "torso_prior": torso_prior,
            "legs_prior": legs_prior,
            "feet_prior": feet_prior
        }

        return landmarks, prior_masks

    def semantic_parse_schp(
        self, crop_rgb: np.ndarray, crop_w: int, crop_h: int
    ) -> Tuple[Any, Dict[str, np.ndarray]]:
        """Stage 3: Run SCHP inference and map to granular masks."""
        TARGET_SHORT_SIDE = 384
        scale = max(1.0, TARGET_SHORT_SIDE / min(crop_h, crop_w))
        
        if scale > 1.0:
            new_h, new_w = int(crop_h * scale), int(crop_w * scale)
            scaled_rgb = cv2.resize(crop_rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        else:
            scaled_rgb = crop_rgb.copy()
            scale = 1.0

        parsing_result, parser_used = run_human_parse(crop_rgb)
        granular_masks = semantic_mapper.map_to_parts(parsing_result.label_masks, parser=parser_used)
        return parsing_result, granular_masks

    def garment_instance_split(
        self, crop_bgr: np.ndarray, mask_crop: np.ndarray, granular_masks: Dict[str, np.ndarray],
        landmarks: Dict[str, int], dress_rule_applied: bool
    ) -> Tuple[Dict[str, np.ndarray], bool]:
        """Stage 4: Split top/bottom using vertical color ΔE and Sobel waist band gradient."""
        if dress_rule_applied:
            return granular_masks, False

        top_mask = granular_masks.get("top_garment")
        bottom_mask = granular_masks.get("bottom_garment")
        
        if top_mask is None or bottom_mask is None:
            return granular_masks, False

        crop_h, crop_w = crop_bgr.shape[:2]
        color_dist = self._upper_lower_color_distance(crop_bgr, mask_crop)
        force_split = color_dist < settings.same_color_delta_e_threshold

        t_bin = (top_mask > 0).astype(np.uint8)
        b_bin = (bottom_mask > 0).astype(np.uint8)

        intersection = np.logical_and(t_bin, b_bin).sum()
        union = np.logical_or(t_bin, b_bin).sum()
        iou = intersection / (union + 1e-6)

        trigger = (iou >= settings.waist_split_iou_trigger) or (force_split and (iou >= 0.1 or t_bin.sum() == 0 or b_bin.sum() == 0))

        if union < 500 or not trigger:
            return granular_masks, False

        logger.info(f"Multi-cue same-color splitting active. Color ΔE={color_dist:.1f}, overlap IoU={iou:.2f}")

        combined = np.logical_or(t_bin, b_bin)
        hip_row = landmarks["hip_row"]
        waist_lo = max(1, hip_row - int(crop_h * 0.08))
        waist_hi = min(crop_h - 1, hip_row + int(crop_h * 0.08))

        best_row = hip_row
        max_gradient = -1.0
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

        for row in range(waist_lo, waist_hi):
            row_pixels = combined[row] > 0
            if row_pixels.sum() < crop_w * 0.2:
                continue
            row_gradient = np.abs(gray[row].astype(float) - gray[row-1].astype(float))[row_pixels].mean()
            if row_gradient > max_gradient:
                max_gradient = row_gradient
                best_row = row

        if max_gradient < 5.0:
            best_row = hip_row

        corrected_top = np.zeros((crop_h, crop_w), dtype=np.uint8)
        corrected_bottom = np.zeros((crop_h, crop_w), dtype=np.uint8)

        corrected_top[:best_row, :] = combined[:best_row, :]
        corrected_bottom[best_row:, :] = combined[best_row:, :]

        granular_masks["top_garment"] = (corrected_top * 255).astype(np.uint8)
        granular_masks["bottom_garment"] = (corrected_bottom * 255).astype(np.uint8)

        logger.info(f"Same-color waist split at row {best_row} (anatomical: {best_row/crop_h:.0%})")
        return granular_masks, True

    def _upper_lower_color_distance(self, person_bgr: np.ndarray, person_fg_mask: np.ndarray) -> float:
        h = person_bgr.shape[0]
        mid = h // 2
        upper_pixels = person_bgr[:mid][person_fg_mask[:mid] > 0]
        lower_pixels = person_bgr[mid:][person_fg_mask[mid:] > 0]

        if len(upper_pixels) < 100 or len(lower_pixels) < 100:
            return 100.0

        upper_lab = cv2.cvtColor(upper_pixels.mean(axis=0).reshape(1,1,3).astype(np.uint8), cv2.COLOR_BGR2Lab)[0,0]
        lower_lab = cv2.cvtColor(lower_pixels.mean(axis=0).reshape(1,1,3).astype(np.uint8), cv2.COLOR_BGR2Lab)[0,0]
        return float(np.sqrt(((upper_lab.astype(float) - lower_lab.astype(float))**2).sum()))

fine_parser_extractor = FineParserExtractor()
