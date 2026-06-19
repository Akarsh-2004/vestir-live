import logging
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pipeline_next.config import settings
from pipeline_next.services.model_registry import model_registry
from pipeline_next.services.storage_service import storage_service

logger = logging.getLogger("VestirAI.Extraction.SegFormerParser")

def _normalize_label(label: str) -> str:
    return label.strip().lower().replace("_", "-").replace(" ", "-")

class SegFormerExtractor:
    """
    Decoupled SegFormer semantic clothes segmenter.
    Runs raw model inference and returns class maps without post-processing or occlusion repair.
    """
    LABEL_GROUPS = {
        "top_garment": {"upper-clothes", "upper-clothing", "shirt", "t-shirt", "top", "dress"},
        "bottom_garment": {"pants", "trousers", "jeans", "skirt", "shorts"},
        "footwear": {"left-shoe", "right-shoe", "shoe", "shoes", "footwear"},
        "hat": {"hat", "cap", "beanie"},
        "bag": {"bag", "backpack", "handbag", "purse"},
        "accessory": {"scarf", "glove", "sunglasses", "belt"},
    }

    def semantic_parse(
        self,
        crop_rgb: np.ndarray,
        crop_w: int,
        crop_h: int,
        visible_support_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Runs SegFormer forward pass and maps labels to base groups."""
        segformer_bundle = model_registry.get_segformer()
        if segformer_bundle is None:
            raise RuntimeError("SegFormer model is not available in ModelRegistry.")

        processor, model = segformer_bundle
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

        # Group masks
        raw_masks: Dict[str, np.ndarray] = {}
        for app_label, model_labels in self.LABEL_GROUPS.items():
            combined = np.zeros((crop_h, crop_w), dtype=np.uint8)
            for class_id, model_label in id_to_label.items():
                if model_label in model_labels:
                    combined = cv2.bitwise_or(combined, (seg_map == class_id).astype(np.uint8) * 255)

            if np.any(combined > 0):
                combined = cv2.bitwise_and(combined, visible_support_mask)
                raw_masks[app_label] = combined

        return seg_map, confidence_map, raw_masks

segformer_extractor = SegFormerExtractor()
