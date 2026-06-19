import cv2
import numpy as np
from typing import Dict, List, Any
from pipeline_next.config import settings
from pipeline_next.parsing.human_parse import run_human_parse
from pipeline_next.parsing.semantic_mapper import semantic_mapper
from pipeline_next.parsing.garment_cleanup import build_parts_from_semantic_map

class GarmentMaskBuilder:
    """
    Central orchestrator of the SCHP + SAM2 hybrid human parsing pipeline_next.
    Responsible for extracting tight crops, executing neural inference,
    semantic mapping, and applying SAM2/GrabCut boundary perfection.
    """

    def parse_garments(
        self,
        img: np.ndarray,
        person_mask: np.ndarray,
        person_box: List[float],
        job_id: str = "temp_job"
    ) -> List[Dict[str, Any]]:
        """
        Runs the full semantic human parsing pipeline on an isolated person region.
        
        Returns a list of parsed garment layers matching the downstream interface:
          - layer_type: 'upper' | 'lower' | 'shoes' | 'accessory'
          - box: [gx1, gy1, gx2, gy2] in global coordinates
          - polygon: List[List[float]] in global coordinates
          - mask: binary mask in global image size
        """
        h, w = img.shape[:2]
        
        # 1. Determine padding-matched crop offset boundaries in the original image
        px1, py1, px2, py2 = [int(v) for v in person_box]
        pad = 8
        crop_x1 = max(0, px1 - pad)
        crop_y1 = max(0, py1 - pad)
        crop_x2 = min(w, px2 + pad)
        crop_y2 = min(h, py2 + pad)
        
        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1
        
        if crop_w <= 10 or crop_h <= 10:
            return []

        # 2. Extract tight person crop (RGB format for SCHP inference)
        person_crop_bgr = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        
        # Apply the person binary mask inside the crop to ensure background is clean/zeroed
        person_mask_crop = person_mask[crop_y1:crop_y2, crop_x1:crop_x2]
        
        # Zero-out pixels outside the person mask to eliminate background clutter
        person_crop_bgr[person_mask_crop == 0] = 0
        person_crop_rgb = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGB)

        # 3. Run human parsing on the isolated crop (SCHP default)
        parsing_result, parser_used = run_human_parse(person_crop_rgb)
        semantic_map = getattr(parsing_result, "segmentation_map", None)

        if settings.debug_exports_enabled:
            garment_masks = semantic_mapper.map_to_garment_categories(
                parsing_result.label_masks, parser=parser_used
            )
            self._save_debug_visualizations(
                person_crop_rgb,
                parsing_result,
                garment_masks,
                job_id,
            )

        if semantic_map is None or not np.any(semantic_map > 0):
            return []

        parts = build_parts_from_semantic_map(
            person_crop_bgr,
            semantic_map,
            job_id=job_id,
            person_index=0,
            crop_x1=crop_x1,
            crop_y1=crop_y1,
            parser_used=parser_used,
        )

        layers = []
        for part in parts:
            if not part.get("ingest", True):
                continue

            group_name = str(part.get("semantic_group", ""))
            bbox = part.get("bbox") or [0, 0, 0, 0]
            gbx1, gby1, gbw, gbh = [int(v) for v in bbox[:4]]
            gbx2 = gbx1 + gbw
            gby2 = gby1 + gbh
            global_bbox = [float(gbx1), float(gby1), float(gbx2), float(gby2)]

            global_mask = np.zeros((h, w), dtype=np.uint8)
            mask_rel = part.get("mask_path")
            if mask_rel:
                mask_path = settings.storage_dir / str(mask_rel).split("data/storage/")[-1]
                if mask_path.exists():
                    loaded = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if loaded is not None:
                        if loaded.shape == (crop_h, crop_w):
                            global_mask[crop_y1:crop_y2, crop_x1:crop_x2] = loaded
                        elif loaded.shape == (h, w):
                            global_mask = loaded

            if group_name in {"top", "dress"}:
                layer_type = "upper"
            elif group_name in {"pants", "skirt"}:
                layer_type = "lower"
            elif group_name in {"shoes", "socks"}:
                layer_type = "shoes"
            else:
                layer_type = "accessory"

            contours, _ = cv2.findContours(global_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                epsilon = 0.003 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                global_poly = approx.reshape((-1, 2)).astype(float).tolist()
            else:
                global_poly = [
                    [global_bbox[0], global_bbox[1]],
                    [global_bbox[2], global_bbox[1]],
                    [global_bbox[2], global_bbox[3]],
                    [global_bbox[0], global_bbox[3]],
                ]

            layers.append({
                "layer_type": layer_type,
                "box": global_bbox,
                "polygon": global_poly,
                "mask": global_mask,
                "category_tag": group_name,
                "rgba_crop_path": part.get("rgba_crop_path"),
            })

        return layers

    def _save_debug_visualizations(
        self,
        crop_rgb: np.ndarray,
        parsing_result: Any,
        garment_masks: Dict[str, np.ndarray],
        job_id: str
    ):
        """Saves optional debug visualization images into data/storage/debug/"""
        debug_dir = settings.storage_dir / "debug" / job_id
        debug_dir.mkdir(parents=True, exist_ok=True)
        
        crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)

        # 1. Save raw person crop
        cv2.imwrite(str(debug_dir / "crop_input.jpg"), crop_bgr)

        # 2. Save segmentation map colored overlay
        h, w = crop_rgb.shape[:2]
        seg_overlay = crop_bgr.copy()
        
        # Color palette for 20 classes
        np.random.seed(42)
        colors = np.random.randint(0, 255, (20, 3), dtype=np.uint8)
        colors[0] = [0, 0, 0] # Background is black
        
        for i in range(20):
            mask = (parsing_result.segmentation_map == i)
            # Safe, high-performance NumPy blending (50% blend)
            seg_overlay[mask] = (seg_overlay[mask] * 0.5 + colors[i] * 0.5).astype(np.uint8)
            
        cv2.imwrite(str(debug_dir / "schp_segmentation.png"), seg_overlay)

        # 3. Save mapped garment category masks
        for cat, mask in garment_masks.items():
            cv2.imwrite(str(debug_dir / f"mask_raw_{cat}.png"), mask)

        # 4. Save confidence heatmap
        conf_heatmap = (parsing_result.confidence_map * 255).astype(np.uint8)
        colored_heatmap = cv2.applyColorMap(conf_heatmap, cv2.COLORMAP_JET)
        cv2.imwrite(str(debug_dir / "confidence_heatmap.png"), colored_heatmap)

garment_mask_builder = GarmentMaskBuilder()
