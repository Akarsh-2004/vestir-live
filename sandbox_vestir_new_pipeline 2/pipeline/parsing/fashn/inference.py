"""FASHN Human Parser inference — SegFormer-B4 (fashn-ai/fashn-human-parser)."""

import logging
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from pipeline_next.config import settings
from pipeline_next.parsing.fashn.labels import IDS_TO_LABELS
from pipeline_next.parsing.schp.inference import ParsingResult

logger = logging.getLogger("VestirAI.FashnParser")


def _class_mean_confidence(seg_map: np.ndarray, conf_map: np.ndarray, class_id: int) -> float:
    region = seg_map == class_id
    if not np.any(region):
        return 0.0
    return float(conf_map[region].mean())


def _build_label_masks(
    segmentation_map: np.ndarray,
    confidence_map: np.ndarray,
    confidence_threshold: float,
) -> Dict[str, np.ndarray]:
    """
    Build per-class binary masks from the argmax segmentation map.
    Gate whole classes by mean confidence — never erode masks pixel-by-pixel
    (that punched holes in sweater sleeves and collars).
    """
    label_masks: Dict[str, np.ndarray] = {}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for class_id, name in IDS_TO_LABELS.items():
        if class_id == 0:
            continue
        if _class_mean_confidence(segmentation_map, confidence_map, class_id) < confidence_threshold:
            continue

        class_mask = (segmentation_map == class_id).astype(np.uint8) * 255
        if not np.any(class_mask):
            continue

        class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        label_masks[name] = class_mask

    return label_masks


def run_fashn_inference(img_rgb: np.ndarray) -> ParsingResult:
    """
    Run FASHN human parsing on an RGB crop using the official HF processor
    (384x576, INTER_AREA resize) and bilinear logit upsampling per model card.
    """
    from pipeline_next.services.model_registry import model_registry

    bundle = model_registry.get_fashn_parser()
    if bundle is None:
        raise RuntimeError("FASHN human parser is not available")

    processor, model = bundle
    h, w = img_rgb.shape[:2]
    pil_image = Image.fromarray(img_rgb, mode="RGB")
    inputs = processor(images=pil_image, return_tensors="pt")

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)

    with torch.inference_mode():
        outputs = model(pixel_values=pixel_values)
        logits = outputs.logits

    upsampled = torch.nn.functional.interpolate(
        logits,
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    probs = torch.softmax(upsampled, dim=1).squeeze(0).cpu().numpy()
    segmentation_map = np.argmax(probs, axis=0).astype(np.uint8)
    confidence_map = np.max(probs, axis=0).astype(np.float32)

    threshold = float(getattr(settings, "fashn_confidence_threshold", 0.35))
    label_masks = _build_label_masks(segmentation_map, confidence_map, threshold)

    logger.info(
        "FASHN parse complete: %d active classes in %dx%d crop",
        len(label_masks),
        w,
        h,
    )
    return ParsingResult(segmentation_map, confidence_map, label_masks)
