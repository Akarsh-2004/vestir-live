import cv2
import numpy as np
from pathlib import Path

"""canonicalize.py

Provides functions to convert a cleaned garment mask and image into a canonical wardrobe asset.
The steps are:
1. Tight bounding box extraction
2. Square padding
3. Scaling to reference size (e.g., 512px height)
4. Anchor point computation based on category
"""

def get_bounding_box(mask: np.ndarray) -> tuple:
    """Return (x, y, w, h) of the tight bounding box around non-zero mask pixels."""
    coords = cv2.findNonZero(mask)
    x, y, w, h = cv2.boundingRect(coords)
    return x, y, w, h

def pad_to_square(img: np.ndarray, mask: np.ndarray) -> tuple:
    """Pad image and mask to a square canvas, centered.
    Returns padded_image, padded_mask.
    """
    h, w = img.shape[:2]
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    padded_img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0,0,0,0])
    padded_mask = cv2.copyMakeBorder(mask, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    return padded_img, padded_mask

def resize_to_reference(img: np.ndarray, mask: np.ndarray, reference_height: int = 512) -> tuple:
    """Resize while preserving aspect ratio to the given reference height.
    Returns resized_image, resized_mask.
    """
    h = img.shape[0]
    scale = reference_height / h
    new_w = int(img.shape[1] * scale)
    resized_img = cv2.resize(img, (new_w, reference_height), interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(mask, (new_w, reference_height), interpolation=cv2.INTER_NEAREST)
    return resized_img, resized_mask

def compute_anchor_point(category: str, bbox: tuple, img_shape: tuple) -> tuple:
    """Return (x, y) anchor coordinates normalized [0,1] within the image.
    Heuristics per category:
    - hat: top centre
    - top: shoulder line (mid‑top)
    - bottom: waist centre
    - shoes: bottom centre
    """
    _, _, w, h = bbox
    img_h, img_w = img_shape[:2]
    if category == "hat":
        return (0.5, 0.0)
    elif category == "top":
        return (0.5, 0.2)  # approximate shoulder line
    elif category == "bottom":
        return (0.5, 0.7)  # waist/hip line
    elif category == "shoes":
        return (0.5, 1.0)
    else:
        return (0.5, 0.5)

def canonicalize(image: np.ndarray, mask: np.ndarray, category: str) -> dict:
    """Run the full canonicalization pipeline.
    Returns a dict with keys:
    - "png": canonical RGBA image bytes (PNG encoded)
    - "bbox": original bounding box
    - "anchor": normalized anchor point
    - "scale": final scale factor relative to reference size
    """
    # 1. Tight bbox
    x, y, w, h = get_bounding_box(mask)
    bbox = (x, y, w, h)
    # Crop to bbox
    cropped_img = image[y:y+h, x:x+w]
    cropped_mask = mask[y:y+h, x:x+w]
    # 2. Pad to square
    padded_img, padded_mask = pad_to_square(cropped_img, cropped_mask)
    # 3. Resize to reference
    resized_img, resized_mask = resize_to_reference(padded_img, padded_mask)
    # 4. Compute anchor
    anchor = compute_anchor_point(category, (0,0,resized_img.shape[1], resized_img.shape[0]), resized_img.shape)
    # Encode PNG with alpha from mask
    if resized_img.shape[2] == 3:
        rgba = np.dstack((resized_img, resized_mask))
    else:
        rgba = resized_img
    _, png_bytes = cv2.imencode('.png', rgba)
    result = {
        "png": png_bytes.tobytes(),
        "bbox": bbox,
        "anchor": anchor,
        "scale": resized_img.shape[0] / reference_height if (reference_height := 512) else 1.0
    }
    return result
