import cv2
import numpy as np
import logging
from typing import Dict, List, Any, Tuple
from pipeline_next.parsing.gemini_completeness import find_missing_garments, extract_missing_mask

logger = logging.getLogger("VestirAI.HumanClothingParser")

class HumanClothingParser:
    """
    Drop-in replacement for Human Clothing Ingestion Parser.
    Interfaces with the new production-grade SCHP + SAM2 semantic human parsing architecture.
    Includes a robust geometry-based fallback system in case of offline execution,
    missing weights, or model inference failures.
    """
    
    _MISSING_TO_LAYER = {
        "pants": "lower",
        "shorts": "lower",
        "skirt": "lower",
        "shoes": "shoes",
        "socks": "shoes",
        "top": "upper",
        "jacket": "upper",
        "vest": "upper",
        "dress": "upper",
        "hat": "upper",
    }

    def _augment_with_gemini_completeness(self, img: np.ndarray, base_layers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        detected = [str(layer.get("layer_type", "")).lower() for layer in base_layers]
        missing = find_missing_garments(img, detected)
        enriched = list(base_layers)
        for item in missing:
            extracted = extract_missing_mask(img, item)
            if not extracted:
                continue
            mask = extracted["mask"]
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(cnt) < 80:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            epsilon = 0.003 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            poly = approx.reshape((-1, 2)).astype(float).tolist()
            layer_type = self._MISSING_TO_LAYER.get(item, "upper")
            enriched.append({
                "layer_type": layer_type,
                "box": [float(x), float(y), float(x + w), float(y + h)],
                "polygon": poly,
                "mask": mask,
                "source": "gemini_completeness_pass",
                "missing_item": item,
            })
        return enriched

    def parse_clothing_layers(self, img: np.ndarray, person_mask: np.ndarray, person_box: List[float]) -> List[Dict[str, Any]]:
        """
        Partitions the human mask into semantic clothing layers.
        Attempts real semantic parsing first, falling back to anatomical guidelines on any failure.
        """
        try:
            logger.info("Attempting semantic human parsing...")
            from pipeline_next.parsing.garment_mask_builder import garment_mask_builder
            
            # Run the hybrid semantic human parsing pipeline
            layers = garment_mask_builder.parse_garments(img, person_mask, person_box)
            
            # Check for failure conditions (empty masks, corrupted parsing)
            if not layers:
                logger.warning("⚠️ [Vestir AI] Semantic parser returned empty layers. Activating anatomical fallback...")
                return self._parse_clothing_layers_geometric_fallback(img, person_mask, person_box)
                
            layers = self._augment_with_gemini_completeness(img, layers)
            logger.info("Semantic parser extracted %d clothing layers.", len(layers))
            return layers
            
        except Exception as e:
            logger.error(f"❌ [Vestir AI] Semantic human parsing failed: {e}. Activating high-availability anatomical fallback...")
            layers = self._parse_clothing_layers_geometric_fallback(img, person_mask, person_box)
            return self._augment_with_gemini_completeness(img, layers)

    def _parse_clothing_layers_geometric_fallback(
        self, 
        img: np.ndarray, 
        person_mask: np.ndarray, 
        person_box: List[float],
        granular: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Original geometry-based vertical parser.
        Offers high-speed, zero-dependency offline clothing layering fallback.
        Supports granular midpoint splits for left/right upper-body arms and shoes if granular=True.
        """
        h, w = img.shape[:2]
        px1, py1, px2, py2 = [int(v) for v in person_box]
        
        ph = py2 - py1
        pw = px2 - px1
        
        layers = []
        
        if ph <= 50 or pw <= 50:
            return layers
            
        ar = ph / pw
        
        # Adjust vertical dividers based on crop aspect ratio (awareness of what parts are in the image)
        if ar >= 2.35:
            # Full body crop
            head_end = py1 + int(ph * 0.15)       # Head and neck (0% - 15%)
            waist_end = py1 + int(ph * 0.55)      # Torso/Upper Body (15% - 55%)
            legs_end = py1 + int(ph * 0.94)       # Legs/Lower Body (55% - 94%)
            has_shoes = True
            has_bottoms = True
        elif ar >= 1.3:
            # Mid-shot / Thigh-up crop (No shoes)
            head_end = py1 + int(ph * 0.18)       # Head and neck (0% - 18%)
            waist_end = py1 + int(ph * 0.70)      # Torso/Upper Body (18% - 70%)
            legs_end = py2                        # Legs/Lower Body (70% - 100%)
            has_shoes = False
            has_bottoms = True
        else:
            # Upper-body / Waist-up crop (No bottoms, no shoes)
            head_end = py1 + int(ph * 0.22)       # Head and neck (0% - 22%)
            waist_end = py2                       # Torso/Upper Body (22% - 100%)
            legs_end = py2
            has_shoes = False
            has_bottoms = False
        
        # x-midpoint for arm and shoe splits
        mx = px1 + pw // 2

        # --- 1. Upper Body Garment Extraction ---
        upper_mask = person_mask.copy()
        upper_mask[0:head_end, :] = 0
        upper_mask[waist_end:h, :] = 0
        
        # --- 2. Lower Body Garment Extraction ---
        lower_mask = person_mask.copy()
        if has_bottoms:
            lower_mask[0:waist_end, :] = 0
            lower_mask[legs_end:h, :] = 0
        else:
            lower_mask[:, :] = 0
        
        # --- 3. Shoes Extraction ---
        shoes_mask = person_mask.copy()
        if has_shoes:
            shoes_mask[0:legs_end, :] = 0
        else:
            shoes_mask[:, :] = 0
        
        if granular:
            # Map to extended granular schema
            # 1. top_garment
            if np.sum(upper_mask) > 1000:
                contours, _ = cv2.findContours(upper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 200:
                        ux, uy, uw, uh = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        layers.append({
                            "layer_type": "top_garment",
                            "box": [float(ux), float(uy), float(ux + uw), float(uy + uh)],
                            "polygon": poly,
                            "mask": upper_mask
                        })
            
            # 2. bottom_garment
            if np.sum(lower_mask) > 1000:
                contours, _ = cv2.findContours(lower_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 200:
                        lx, ly, lw, lh = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        layers.append({
                            "layer_type": "bottom_garment",
                            "box": [float(lx), float(ly), float(lx + lw), float(ly + lh)],
                            "polygon": poly,
                            "mask": lower_mask
                        })

            # 3. left_arm (left half of upper mask)
            left_arm_mask = upper_mask.copy()
            left_arm_mask[:, mx:w] = 0
            if np.sum(left_arm_mask) > 300:
                contours, _ = cv2.findContours(left_arm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 100:
                        lax, lay, law, lah = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        layers.append({
                            "layer_type": "left_arm",
                            "box": [float(lax), float(lay), float(lax + law), float(lay + lah)],
                            "polygon": poly,
                            "mask": left_arm_mask
                        })

            # 4. right_arm (right half of upper mask)
            right_arm_mask = upper_mask.copy()
            right_arm_mask[:, 0:mx] = 0
            if np.sum(right_arm_mask) > 300:
                contours, _ = cv2.findContours(right_arm_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 100:
                        rax, ray, raw, rah = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        layers.append({
                            "layer_type": "right_arm",
                            "box": [float(rax), float(ray), float(rax + raw), float(ray + rah)],
                            "polygon": poly,
                            "mask": right_arm_mask
                        })

            # 5. left_shoe (left half of shoes mask)
            left_shoe_mask = shoes_mask.copy()
            left_shoe_mask[:, mx:w] = 0
            if np.sum(left_shoe_mask) > 150:
                contours, _ = cv2.findContours(left_shoe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 50:
                        lsx, lsy, lsw, lsh = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        layers.append({
                            "layer_type": "left_shoe",
                            "box": [float(lsx), float(lsy), float(lsx + lsw), float(lsy + lsh)],
                            "polygon": poly,
                            "mask": left_shoe_mask
                        })

            # 6. right_shoe (right half of shoes mask)
            right_shoe_mask = shoes_mask.copy()
            right_shoe_mask[:, 0:mx] = 0
            if np.sum(right_shoe_mask) > 150:
                contours, _ = cv2.findContours(right_shoe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 50:
                        rsx, rsy, rsw, rsh = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        layers.append({
                            "layer_type": "right_shoe",
                            "box": [float(rsx), float(rsy), float(rsx + rsw), float(rsy + rsh)],
                            "polygon": poly,
                            "mask": right_shoe_mask
                        })
        else:
            # Standard vertical parser output
            if np.sum(upper_mask) > 1000:
                contours, _ = cv2.findContours(upper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    # Find largest contour inside the band
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 200:
                        ux, uy, uw, uh = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        
                        layers.append({
                            "layer_type": "upper",
                            "box": [float(ux), float(uy), float(ux + uw), float(uy + uh)],
                            "polygon": poly,
                            "mask": upper_mask
                        })
                        
            # --- 2. Lower Body Garment Extraction ---
            if np.sum(lower_mask) > 1000:
                contours, _ = cv2.findContours(lower_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 200:
                        lx, ly, lw, lh = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        
                        layers.append({
                            "layer_type": "lower",
                            "box": [float(lx), float(ly), float(lx + lw), float(ly + lh)],
                            "polygon": poly,
                            "mask": lower_mask
                        })
                        
            # --- 3. Shoes Extraction ---
            if np.sum(shoes_mask) > 300:
                contours, _ = cv2.findContours(shoes_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(cnt) > 100:
                        sx, sy, sw, sh = cv2.boundingRect(cnt)
                        epsilon = 0.003 * cv2.arcLength(cnt, True)
                        approx = cv2.approxPolyDP(cnt, epsilon, True)
                        poly = approx.reshape((-1, 2)).astype(float).tolist()
                        
                        layers.append({
                            "layer_type": "shoes",
                            "box": [float(sx), float(sy), float(sx + sw), float(sy + sh)],
                            "polygon": poly,
                            "mask": shoes_mask
                        })
                        
        return layers


human_clothing_parser = HumanClothingParser()

_SCHP_AVAILABLE: bool | None = None


def _schp_checkpoint_exists() -> bool:
    from pipeline_next.parsing.schp.model_loader import schp_model_loader

    if schp_model_loader.model_path.exists():
        return True
    logger.info("SCHP checkpoint not found — attempting download...")
    try:
        schp_model_loader.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        schp_model_loader._download_weights()
        if schp_model_loader.model_path.exists():
            logger.info("SCHP checkpoint downloaded to %s", schp_model_loader.model_path)
            return True
    except Exception as exc:
        logger.warning("SCHP checkpoint download failed: %s — will use SegFormer instead", exc)
    return False


def _is_schp_available() -> bool:
    global _SCHP_AVAILABLE
    if _SCHP_AVAILABLE is None:
        _SCHP_AVAILABLE = _schp_checkpoint_exists()
    return _SCHP_AVAILABLE


def run_semantic_parse(image_rgb: np.ndarray) -> tuple[np.ndarray | None, str]:
    """
    Return (H×W LIP-compatible label map, parser name) or (None, 'none').

    Priority: SegFormer → SCHP → none (caller uses geometric fallback).
    """
    try:
        from pipeline_next.parsing.segformer_parser import get_segformer_label_map

        label_map = get_segformer_label_map(image_rgb)
        if label_map is not None and np.any(label_map > 0):
            logger.info("Using SegFormer label map as semantic source")
            return label_map, "segformer"
    except Exception as exc:
        logger.warning("SegFormer label map failed: %s", exc)

    if _is_schp_available():
        try:
            from pipeline_next.parsing.schp.inference import run_schp_inference

            parsing_result = run_schp_inference(image_rgb)
            if parsing_result.segmentation_map is not None and np.any(parsing_result.segmentation_map > 0):
                logger.info("Using SCHP label map as semantic source")
                return parsing_result.segmentation_map, "schp"
        except Exception as exc:
            logger.warning("SCHP inference failed: %s", exc)

    logger.warning("All semantic parsers failed — caller will use geometric fallback")
    return None, "none"


def run_schp_parse(image_rgb: np.ndarray) -> np.ndarray | None:
    """Backward-compatible wrapper — returns semantic label map or None."""
    label_map, _parser = run_semantic_parse(image_rgb)
    return label_map
