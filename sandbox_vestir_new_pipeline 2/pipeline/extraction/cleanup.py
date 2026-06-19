import cv2
import numpy as np
from pathlib import Path

# This module provides utilities to clean up raw garment masks by removing skin, neck, hand, and torso remnants.
# It expects a binary mask (uint8) where garment pixels are 255 and background is 0.

def remove_skin(mask: np.ndarray, skin_prob_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Remove skin pixels based on a per-pixel skin probability map.

    Args:
        mask: Binary garment mask (uint8).
        skin_prob_map: Float32 map with values in [0, 1] indicating skin likelihood.
        threshold: Probability above which a pixel is considered skin.
    Returns:
        Cleaned binary mask.
    """
    skin_mask = (skin_prob_map > threshold).astype(np.uint8) * 255
    cleaned = cv2.subtract(mask, skin_mask)
    return cleaned

def remove_neck_and_hands(mask: np.ndarray, landmarks: dict) -> np.ndarray:
    """Remove neck and hand regions using detected landmarks.

    The `landmarks` dict should contain keys like 'neck_left', 'neck_right', 'left_hand', 'right_hand'
    with (x, y) pixel coordinates.
    """
    cleaned = mask.copy()
    h, w = mask.shape[:2]
    # Simple polygon removal for neck region
    if "neck_left" in landmarks and "neck_right" in landmarks:
        pts = np.array([
            landmarks["neck_left"],
            landmarks["neck_right"],
            (w, 0),
            (0, 0)
        ], dtype=np.int32)
        cv2.fillPoly(cleaned, [pts], 0)
    # Hand removal
    for hand_key in ("left_hand", "right_hand"):
        if hand_key in landmarks:
            cx, cy = landmarks[hand_key]
            cv2.circle(cleaned, (int(cx), int(cy)), radius=30, color=0, thickness=-1)
    return cleaned

def cleanup_mask(mask: np.ndarray, skin_prob_map: np.ndarray = None, landmarks: dict = None) -> np.ndarray:
    """High‑level cleanup pipeline.

    1. Optionally remove skin using a skin probability map.
    2. Optionally remove neck and hand regions using landmarks.
    3. Apply morphological opening to smooth edges.
    """
    cleaned = mask.copy()
    if skin_prob_map is not None:
        cleaned = remove_skin(cleaned, skin_prob_map)
    if landmarks is not None:
        cleaned = remove_neck_and_hands(cleaned, landmarks)
    # Morphological opening to remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    return cleaned
