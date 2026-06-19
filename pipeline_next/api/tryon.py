from __future__ import annotations

import io
import json
import logging
import os
import uuid
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Request
from PIL import Image

from pipeline_next.config import settings
from pipeline_next.database.storage import get_wardrobe_item
from pipeline_next.services.storage_service import storage_service
from pipeline_next.composer.alignment import CATEGORY_LAYOUT, aligned_path_for, aligned_relative_path
from pipeline_next.detectors.yolo_detector import yolo_detector
from pipeline_next.composer.gemini_image import (
    composite_tryon,
    _composite_offline,
    extract_cutout_rgba,
    generate_synthetic_avatar,
    probe_gemini_capabilities,
    GeminiImageError,
    GeminiImage,
)

router = APIRouter(prefix="/api/tryon", tags=["Try-On"])

logger = logging.getLogger("VestirAI.TryOn")

_CATEGORY_MAP: Dict[str, str] = {
    "top": "top", "shirt": "top", "hoodie": "top", "sweater": "top",
    "jacket": "top", "outerwear": "top", "blazer": "top",
    "bottom": "bottom", "pants": "bottom", "jeans": "bottom",
    "trousers": "bottom", "shorts": "bottom", "skirt": "bottom",
    "shoes": "shoes", "sneakers": "shoes", "footwear": "shoes", "boots": "shoes",
    "hat": "hat", "cap": "hat", "beanie": "hat", "headwear": "hat",
    "dress": "dress", "one-piece": "dress",
}


def _detect_category(garment: Dict[str, Any]) -> str:
    subtype = (garment.get("subtype") or "").lower().strip()
    gtype = (garment.get("garment_type") or "").lower().strip()
    for key, cat in _CATEGORY_MAP.items():
        if key == subtype or key == gtype:
            return cat
    return "garment"


def _extract_face_region(bgr_img: np.ndarray) -> Optional[np.ndarray]:
    """Detect face region in an image using OpenCV Haar cascade.
    Returns the face region as an RGBA numpy array or None if no face found.
    """
    import os
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        return None
    cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    padding = int(w * 0.3)
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(bgr_img.shape[1], x + w + padding)
    y2 = min(bgr_img.shape[0], y + h + padding)
    face_bgr = bgr_img[y1:y2, x1:x2]
    face_rgba = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGBA)
    return face_rgba


def _blend_face_onto_composite(composite_rgba: np.ndarray, face_rgba: np.ndarray) -> np.ndarray:
    """Blend the user's face onto the composite result by replacing the face area."""
    import os
    result = composite_rgba.copy()
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        return result
    cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(result[:, :, :3], cv2.COLOR_RGBA2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
    if len(faces) == 0:
        return result
    fx, fy, fw, fh = faces[0]
    face_resized = cv2.resize(face_rgba, (fw, fh), interpolation=cv2.INTER_LANCZOS4)
    alpha = face_resized[:, :, 3:4].astype(np.float32) / 255.0
    roi = result[fy:fy+fh, fx:fx+fw]
    blended = (roi[:, :, :3].astype(np.float32) * (1 - alpha) +
               face_resized[:, :, :3].astype(np.float32) * alpha)
    result[fy:fy+fh, fx:fx+fw, :3] = blended.astype(np.uint8)
    return result


def _face_rect_from_person_box(box: List[float], img_h: int, img_w: int) -> tuple:
    """Estimate head/face region from a YOLO person bounding box."""
    px1, py1, px2, py2 = [float(v) for v in box]
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)
    fw = int(pw * 0.52)
    fh = int(ph * 0.26)
    cx = int((px1 + px2) / 2)
    x = max(0, cx - fw // 2)
    y = max(0, int(py1 + ph * 0.06))
    fw = min(fw, img_w - x)
    fh = min(fh, img_h - y)
    return x, y, max(20, fw), max(20, fh)


def _find_face_rect(
    bgr: np.ndarray,
    *,
    allow_person_prior: bool = False,
) -> Optional[tuple]:
    """Detect face as (x, y, w, h). Tries Haar (multi-scale) then YOLO head prior."""
    img_h, img_w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    cascade_names = (
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
    )
    detect_params = (
        (1.05, 3, 22),
        (1.1, 4, 28),
        (1.15, 5, 36),
    )

    for name in cascade_names:
        path = cv2.data.haarcascades + name
        if not os.path.exists(path):
            continue
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            continue
        for scale, neighbors, min_sz in detect_params:
            faces = cascade.detectMultiScale(
                gray, scale, neighbors, minSize=(min_sz, min_sz)
            )
            if len(faces) > 0:
                return tuple(sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0])

        up = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
        faces = cascade.detectMultiScale(up, 1.08, 3, minSize=(28, 28))
        if len(faces) > 0:
            x, y, fw, fh = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
            return (int(x / 1.5), int(y / 1.5), int(fw / 1.5), int(fh / 1.5))

    if allow_person_prior:
        try:
            people = yolo_detector.detect_people(bgr, conf_threshold=0.15)
            if people:
                best = max(
                    people,
                    key=lambda p: (float(p["box"][2]) - float(p["box"][0]))
                    * (float(p["box"][3]) - float(p["box"][1])),
                )
                return _face_rect_from_person_box(best["box"], img_h, img_w)
        except Exception as exc:  # noqa: BLE001
            logger.warning("YOLO head prior failed: %s", exc)

    return None


def _make_soft_face_mask(h: int, w: int) -> np.ndarray:
    """Tight elliptical mask — strong center, soft edge only (avoids white halo)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, int(h * 0.46)
    axes = (max(1, int(w * 0.38)), max(1, int(h * 0.44)))
    cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 255, -1)
    k = max(3, (min(h, w) // 18) | 1)
    return cv2.GaussianBlur(mask, (k, k), 0)


def _lab_match_patch(src_bgr: np.ndarray, ref_bgr: np.ndarray, blend_mask: np.ndarray) -> np.ndarray:
    """Match user face lighting/color to model skin region in LAB space."""
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = blend_mask > 48
    if not np.any(m):
        m = np.ones(src_lab.shape[:2], dtype=bool)

    out = src_lab.copy()
    for ch in range(3):
        s_mean = float(src_lab[:, :, ch][m].mean())
        s_std = float(src_lab[:, :, ch][m].std()) + 1e-5
        r_mean = float(ref_lab[:, :, ch][m].mean())
        r_std = float(ref_lab[:, :, ch][m].std()) + 1e-5
        matched = (src_lab[:, :, ch] - s_mean) * (r_std / s_std) + r_mean
        out[:, :, ch] = matched * 0.82 + src_lab[:, :, ch] * 0.18
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def _opencv_face_swap(model_bytes: bytes, user_bytes: bytes) -> bytes:
    """Local fallback when Gemini image-gen is unavailable.

    Tight face paste + LAB color match + Poisson blend (preview quality, not full VTON).
    """
    nparr_m = np.frombuffer(model_bytes, np.uint8)
    model_bgr = cv2.imdecode(nparr_m, cv2.IMREAD_COLOR)
    nparr_u = np.frombuffer(user_bytes, np.uint8)
    user_bgr = cv2.imdecode(nparr_u, cv2.IMREAD_COLOR)

    if model_bgr is None or user_bgr is None:
        raise ValueError("Could not decode images for face swap")

    model_face = _find_face_rect(model_bgr, allow_person_prior=True)
    if model_face is None:
        raise ValueError("No face detected in model/product image")

    user_face = _find_face_rect(user_bgr, allow_person_prior=False)
    if user_face is None:
        user_face = _find_face_rect(user_bgr, allow_person_prior=True)
    if user_face is None:
        raise ValueError("No face detected in user photo")

    mx, my, mw, mh = model_face
    ux, uy, uw, uh = user_face

    pad = 0.14
    mh_img, mw_img = model_bgr.shape[:2]
    uh_img, uw_img = user_bgr.shape[:2]

    mx1 = max(0, mx - int(mw * pad))
    my1 = max(0, my - int(mh * pad * 0.5))
    mx2 = min(mw_img, mx + mw + int(mw * pad))
    my2 = min(mh_img, my + mh + int(mh * pad * 0.85))

    ux1 = max(0, ux - int(uw * pad))
    uy1 = max(0, uy - int(uh * pad * 0.5))
    ux2 = min(uw_img, ux + uw + int(uw * pad))
    uy2 = min(uh_img, uy + uh + int(uh * pad * 0.85))

    target_w = mx2 - mx1
    target_h = my2 - my1
    user_face_crop = user_bgr[uy1:uy2, ux1:ux2]

    if target_w < 10 or target_h < 10 or user_face_crop.shape[0] < 10 or user_face_crop.shape[1] < 10:
        raise ValueError("Face regions too small for face swap")

    model_roi = model_bgr[my1:my2, mx1:mx2].copy()
    user_face_resized = cv2.resize(user_face_crop, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    mask = _make_soft_face_mask(target_h, target_w)
    user_face_resized = _lab_match_patch(user_face_resized, model_roi, mask)

    result = model_bgr.copy()
    cx, cy = target_w // 2, target_h // 2
    center_clone = (mx1 + cx, my1 + cy)
    cloned = False
    for mode in (cv2.MIXED_CLONE, cv2.NORMAL_CLONE):
        try:
            result = cv2.seamlessClone(
                user_face_resized, result, mask, center_clone, mode
            )
            cloned = True
            logger.info("[FaceSwap] seamlessClone mode=%s", mode)
            break
        except cv2.error:
            continue

    if not cloned:
        alpha = (mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
        roi = result[my1:my2, mx1:mx2].astype(np.float32)
        blended = roi * (1.0 - alpha) + user_face_resized.astype(np.float32) * alpha
        result[my1:my2, mx1:mx2] = np.clip(blended, 0, 255).astype(np.uint8)

    out = io.BytesIO()
    Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB)).save(out, format="PNG", optimize=True)
    return out.getvalue()


def _is_face_region_usable(face_rgba: np.ndarray) -> bool:
    """Reject heavily blurred/flat face patches to avoid blocky overlays."""
    if face_rgba is None or face_rgba.ndim != 3 or face_rgba.shape[2] < 3:
        return False
    h, w = face_rgba.shape[:2]
    if h < 48 or w < 48:
        return False
    rgb = face_rgba[:, :, :3].astype(np.float32)
    tone_std = float(np.std(rgb))
    gray = cv2.cvtColor(face_rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
    edge_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return tone_std > 18.0 and edge_var > 35.0


def _rgba_from_detection(img_bgr: np.ndarray, detection: Dict[str, Any]) -> Optional[bytes]:
    """Build RGBA crop from YOLO polygon/box detection."""
    h, w = img_bgr.shape[:2]
    poly = detection.get("polygon") or []
    mask = np.zeros((h, w), dtype=np.uint8)

    if poly and len(poly) >= 3:
        pts = np.array(poly, dtype=np.float32).reshape((-1, 2))
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    else:
        box = detection.get("box") or []
        if len(box) == 4:
            x1, y1, x2, y2 = [int(v) for v in box]
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w, x2))
            y2 = max(0, min(h, y2))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 255

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    pad_x = max(2, int((x2 - x1 + 1) * 0.04))
    pad_y = max(2, int((y2 - y1 + 1) * 0.04))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w - 1, x2 + pad_x)
    y2 = min(h - 1, y2 + pad_y)

    rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = mask
    crop = rgba[y1:y2 + 1, x1:x2 + 1]
    out = io.BytesIO()
    Image.fromarray(crop, mode="RGBA").save(out, format="PNG", optimize=True)
    return out.getvalue()


def _extract_torso_from_person(img_bgr: np.ndarray, person_box: List[float]) -> Optional[bytes]:
    """Extract likely upper-garment area from a detected person box."""
    h, w = img_bgr.shape[:2]
    if len(person_box) != 4:
        return None

    px1, py1, px2, py2 = [int(v) for v in person_box]
    px1 = max(0, min(w - 1, px1))
    py1 = max(0, min(h - 1, py1))
    px2 = max(0, min(w, px2))
    py2 = max(0, min(h, py2))
    if px2 - px1 < 20 or py2 - py1 < 20:
        return None

    pw = px2 - px1
    ph = py2 - py1
    # Torso prior: trim side margins and focus from upper chest to waist.
    tx1 = px1 + int(0.16 * pw)
    tx2 = px2 - int(0.16 * pw)
    ty1 = py1 + int(0.16 * ph)
    ty2 = py1 + int(0.70 * ph)
    tx1 = max(0, min(w - 1, tx1))
    tx2 = max(0, min(w, tx2))
    ty1 = max(0, min(h - 1, ty1))
    ty2 = max(0, min(h, ty2))
    if tx2 - tx1 < 20 or ty2 - ty1 < 20:
        return None

    crop_bgr = img_bgr[ty1:ty2, tx1:tx2]
    ch, cw = crop_bgr.shape[:2]
    if ch < 20 or cw < 20:
        return None

    margin_x = max(2, int(cw * 0.07))
    margin_y = max(2, int(ch * 0.07))
    rect = (margin_x, margin_y, max(1, cw - margin_x * 2), max(1, ch - margin_y * 2))
    mask = np.zeros((ch, cw), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(crop_bgr, mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    if cv2.countNonZero(fg_mask) < int(ch * cw * 0.06):
        return None

    ys, xs = np.where(fg_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    pad_x = max(2, int((x2 - x1 + 1) * 0.06))
    pad_y = max(2, int((y2 - y1 + 1) * 0.06))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(cw - 1, x2 + pad_x)
    y2 = min(ch - 1, y2 + pad_y)

    rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = fg_mask
    garment = rgba[y1:y2 + 1, x1:x2 + 1]
    out = io.BytesIO()
    Image.fromarray(garment, mode="RGBA").save(out, format="PNG", optimize=True)
    return out.getvalue()


def _normalize_uploaded_image_bytes(
    image_bytes: bytes,
    *,
    label: str = "image",
    max_side: int = 2048,
    min_side: int = 64,
) -> bytes:
    """Decode any supported upload and re-encode as JPEG for Gemini/OpenCV."""
    if not image_bytes:
        raise ValueError(f"Empty {label}")

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not decode {label}: {exc}") from exc

    if img.mode in ("RGBA", "LA", "P"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        alpha = img.convert("RGBA").split()[-1]
        background.paste(img.convert("RGBA"), mask=alpha)
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")

    width, height = img.size
    if min(width, height) < min_side:
        raise ValueError(f"{label} is too small ({width}x{height})")
    if max(width, height) > max_side:
        scale = max_side / float(max(width, height))
        img = img.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.LANCZOS,
        )

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=92, optimize=True)
    normalized = out.getvalue()
    if len(normalized) < 1024:
        raise ValueError(f"{label} appears blank or corrupted after normalization")
    return normalized


def _bytes_to_bgr(image_bytes: bytes, *, label: str = "image") -> np.ndarray:
    """Decode upload bytes to BGR, preferring Pillow over OpenCV."""
    normalized = _normalize_uploaded_image_bytes(image_bytes, label=label)
    rgb = np.array(Image.open(io.BytesIO(normalized)).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _fallback_extract_product_cutout(product_bytes: bytes) -> bytes:
    """Local fallback garment cutout when Gemini extraction is unavailable."""
    bgr = _bytes_to_bgr(product_bytes, label="product image")

    h, w = bgr.shape[:2]
    if h < 20 or w < 20:
        raise ValueError("Product image is too small for fallback cutout")

    # If a person is present (model photo), isolate torso garment region first.
    try:
        people = yolo_detector.detect_people(bgr, conf_threshold=0.2)
        if people:
            best_person = max(
                people,
                key=lambda p: max(
                    1.0,
                    (float(p["box"][2]) - float(p["box"][0])) * (float(p["box"][3]) - float(p["box"][1])),
                ),
            )
            torso_rgba = _extract_torso_from_person(bgr, best_person["box"])
            if torso_rgba is not None:
                return torso_rgba
    except Exception as exc:  # noqa: BLE001
        logger.warning("Person-aware torso extraction failed, trying other fallbacks: %s", exc)

    # First try YOLO garment masks to avoid taking the whole human model.
    try:
        detections = yolo_detector.detect_flat_lay_garments(bgr, conf_threshold=0.2)
        if detections:
            image_area = float(h * w)
            best = max(
                detections,
                key=lambda d: (
                    0.65 * ((max(1.0, (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) / image_area))
                    + 0.35 * float(d.get("confidence", 0.0))
                ),
            )
            rgba_bytes = _rgba_from_detection(bgr, best)
            if rgba_bytes is not None:
                return rgba_bytes
    except Exception as exc:  # noqa: BLE001
        logger.warning("YOLO fallback cutout failed, trying GrabCut: %s", exc)

    margin_x = max(4, int(w * 0.06))
    margin_y = max(4, int(h * 0.06))
    rect = (margin_x, margin_y, max(1, w - margin_x * 2), max(1, h - margin_y * 2))

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    non_zero = cv2.countNonZero(fg_mask)
    if non_zero < int(h * w * 0.02):
        fg_mask[:, :] = 255

    ys, xs = np.where(fg_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        fg_mask[:, :] = 255
        ys, xs = np.where(fg_mask > 0)

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    pad_x = max(2, int((x2 - x1 + 1) * 0.04))
    pad_y = max(2, int((y2 - y1 + 1) * 0.04))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w - 1, x2 + pad_x)
    y2 = min(h - 1, y2 + pad_y)

    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = fg_mask
    crop = rgba[y1:y2 + 1, x1:x2 + 1]
    out = io.BytesIO()
    Image.fromarray(crop, mode="RGBA").save(out, format="PNG", optimize=True)
    return out.getvalue()


def _prepare_front_photo_avatar(front_bytes: bytes) -> bytes:
    """Single-portrait fallback when Gemini synthesis is unavailable (not a collage)."""
    nparr = np.frombuffer(front_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode front photo")

    target_w, target_h = 512, 768
    h, w = img.shape[:2]
    scale = max(target_w / w, target_h / h)
    resized = cv2.resize(
        img,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_LANCZOS4,
    )
    rh, rw = resized.shape[:2]
    x1 = max(0, (rw - target_w) // 2)
    y1 = max(0, int((rh - target_h) * 0.22))
    crop = resized[y1 : y1 + target_h, x1 : x1 + target_w]
    if crop.shape[0] < target_h or crop.shape[1] < target_w:
        crop = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    out = io.BytesIO()
    Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).save(out, format="PNG", optimize=True)
    return out.getvalue()


@router.get("/gemini-status")
async def gemini_tryon_status():
    """Diagnose whether this API key can run text vs image generation."""
    try:
        return probe_gemini_capabilities()
    except GeminiImageError as exc:
        return {"api_key_set": False, "error": str(exc)}


@router.post("/avatar")
async def generate_avatar(
    photos: List[UploadFile] = File(...),
):
    """Synthesize a neutral full-body model reference via Gemini (not a photo collage)."""
    if not photos:
        raise HTTPException(status_code=400, detail="At least one photo required")

    photo_bytes_list = []
    for photo in photos:
        data = await photo.read()
        if data:
            photo_bytes_list.append(data)

    if not photo_bytes_list:
        raise HTTPException(status_code=400, detail="Empty photo data")

    front_bytes = photo_bytes_list[0]
    side_bytes = photo_bytes_list[1] if len(photo_bytes_list) > 1 else None

    synthesized = False
    source = "front-photo-prepared"
    gemini_note = ""

    try:
        gi = generate_synthetic_avatar(front_bytes, side_bytes)
        result_bytes = gi.png_bytes
        source = gi.source_model
        synthesized = True
        gemini_note = f"Synthesized with {source}"
    except GeminiImageError as exc:
        err = str(exc)
        if "429" in err or "quota" in err.lower():
            logger.warning("Avatar Gemini quota exceeded — using prepared front photo fallback")
            try:
                result_bytes = _prepare_front_photo_avatar(front_bytes)
                gemini_note = (
                    "Gemini image quota exceeded. Using your prepared front photo for try-on "
                    "(not AI-synthesized). Enable billing on your API key for studio avatars."
                )
            except Exception as prep_exc:  # noqa: BLE001
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Gemini image quota exceeded and front-photo fallback failed. "
                        "Try-on still works with your uploaded front photo in the extension."
                    ),
                ) from prep_exc
        else:
            raise HTTPException(status_code=503, detail=f"Avatar synthesis failed: {err}") from exc

    item_id = f"avatar_{uuid.uuid4().hex[:8]}"
    out_path = settings.storage_dir / "avatars" / f"{item_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(result_bytes)
    pil_img = Image.open(io.BytesIO(result_bytes))
    width, height = pil_img.size

    return {
        "id": item_id,
        "image_url": str(out_path.relative_to(settings.storage_dir)).replace("\\", "/"),
        "width": width,
        "height": height,
        "source_model": source,
        "synthesized": synthesized,
        "gemini_note": gemini_note,
    }


@router.post("/ecommerce")
async def tryon_ecommerce(
    product_image: UploadFile = File(...),
    user_photo: Optional[UploadFile] = File(None),
    user_photos: Optional[List[UploadFile]] = File(None),
    measurements: Optional[str] = Form(None),
):
    """One-shot ecommerce try-on with identity preservation.
    Accepts user_photo (avatar) and/or user_photos[] (front/side/back).
    Extracts garment from product image, composites onto user photo,
    then blends the user's face onto the result for identity lock.
    """
    product_bytes = await product_image.read()
    if not product_bytes:
        raise HTTPException(status_code=400, detail="Empty product image")
    try:
        product_bytes = _normalize_uploaded_image_bytes(product_bytes, label="product image")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Collect all available user photos
    user_bytes_list = []
    if user_photo:
        data = await user_photo.read()
        if data:
            user_bytes_list.append(data)
    if user_photos:
        for up in user_photos:
            data = await up.read()
            if data:
                user_bytes_list.append(data)

    if not user_bytes_list:
        raise HTTPException(status_code=400, detail="No user photo provided")

    normalized_user_bytes: List[bytes] = []
    for idx, raw in enumerate(user_bytes_list):
        try:
            normalized_user_bytes.append(
                _normalize_uploaded_image_bytes(raw, label=f"user photo {idx + 1}")
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Use the first user photo as the primary for compositing
    user_bytes = normalized_user_bytes[0]

    try:
        rgba_bytes, gemini_meta = extract_cutout_rgba(product_bytes, category_hint="garment")
    except GeminiImageError as e:
        logger.warning("Gemini ecommerce cutout failed, using local fallback: %s", e)
        try:
            rgba_bytes = _fallback_extract_product_cutout(product_bytes)
            gemini_meta = GeminiImage(
                png_bytes=rgba_bytes,
                source_model="offline-grabcut",
                cached=False,
            )
        except Exception as fallback_exc:  # noqa: BLE001
            raise HTTPException(
                status_code=400,
                detail=f"Could not extract garment: {e}. Fallback failed: {fallback_exc}",
            )

    measurements_text = ""
    if measurements:
        try:
            m = json.loads(measurements)
            parts = [f"{k}: {v}" for k, v in m.items() if v]
            if parts:
                measurements_text = f"The user's body measurements are: {', '.join(parts)}. "
        except json.JSONDecodeError:
            pass

    category_hint = "garment"
    try:
        result = composite_tryon(user_bytes, rgba_bytes, category_hint=category_hint)
        result_bytes = result.png_bytes
        offline = False
        source = result.source_model
    except GeminiImageError:
        result_bytes = _composite_offline(user_bytes, rgba_bytes, category_hint)
        offline = True
        source = "offline"

    face_rgba = None
    # Only use OpenCV face paste for offline composites — Gemini output should not get
    # a second face overlay (causes floating face cutout artifacts).
    if offline:
        try:
            result_rgba = np.array(Image.open(io.BytesIO(result_bytes)).convert("RGBA"))
            for ub in normalized_user_bytes:
                try:
                    bgr = _bytes_to_bgr(ub, label="user photo")
                except ValueError:
                    continue
                if bgr is not None:
                    face = _extract_face_region(bgr)
                    if face is not None and _is_face_region_usable(face):
                        face_rgba = face
                        break
            if face_rgba is not None:
                result_rgba = _blend_face_onto_composite(result_rgba, face_rgba)
                buf = io.BytesIO()
                Image.fromarray(result_rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
                result_bytes = buf.getvalue()
                logger.info("Offline face blend applied to ecommerce try-on")
        except Exception as e:
            logger.warning(f"Face blending failed, using raw composite: {e}")

    item_id = f"tryon_ecom_{uuid.uuid4().hex[:8]}"
    out_path = settings.storage_dir / "tryon" / f"{item_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(result_bytes)

    return {
        "id": item_id,
        "image_url": str(out_path.relative_to(settings.storage_dir)).replace("\\", "/"),
        "source_model": source,
        "offline": offline,
        "identity_preserved": face_rgba is not None,
        "garment_extraction": {
            "source_model": gemini_meta.source_model,
            "cached": gemini_meta.cached,
        },
    }


@router.post("/identity-swap")
async def tryon_identity_swap(
    model_image: UploadFile = File(...),
    user_photo: UploadFile = File(...),
):
    """Identity-preserving store model try-on.

    Architecture: keep the original store/product photo completely intact
    (clothing, pose, background, lighting, store aesthetic), and ONLY replace
    the model's face/identity with the user's appearance.

    This is the correct approach for ecommerce try-on — the product photography
    is already perfect; we just swap who's wearing it.

    Provider chain (see ``services/identity_tryon.py``):
      1. InstantID / local VTON when ``INSTANTID_ENABLED=1`` (future)
      2. Gemini multimodal image generation (primary)
      3. OpenCV face paste only if ``ALLOW_OPENCV_TRYON_FALLBACK=1`` (dev preview)
    """
    from pipeline_next.services.identity_tryon import run_identity_swap

    model_bytes = await model_image.read()
    if not model_bytes:
        raise HTTPException(status_code=400, detail="Empty model image")

    user_bytes = await user_photo.read()
    if not user_bytes:
        raise HTTPException(status_code=400, detail="Empty user photo")

    try:
        outcome = run_identity_swap(model_bytes, user_bytes)
    except GeminiImageError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    result_bytes = outcome.png_bytes
    source = outcome.source_model
    gemini_note = outcome.gemini_note
    swap_quality = "gemini" if outcome.gemini_used else "opencv"

    # Normalise to PNG
    try:
        pil = Image.open(io.BytesIO(result_bytes)).convert("RGB")
        buf = io.BytesIO()
        pil.save(buf, format="PNG", optimize=True)
        result_bytes = buf.getvalue()
    except Exception as exc:
        logger.warning("[IdentitySwap] PNG conversion failed: %s", exc)

    item_id = f"tryon_swap_{uuid.uuid4().hex[:8]}"
    out_path = settings.storage_dir / "tryon" / f"{item_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(result_bytes)

    return {
        "id": item_id,
        "image_url": str(out_path.relative_to(settings.storage_dir)).replace("\\", "/"),
        "source_model": source,
        "offline": source == "opencv-face-swap",
        "swap_quality": swap_quality,
        "identity_applied": True,
        "gemini_used": outcome.gemini_used,
        "preview_only": outcome.preview_only,
        "gemini_note": gemini_note,
    }


@router.post("/composite")
async def tryon_composite(
    request: Request,
    user_photo: UploadFile = File(...),
    garment_id: str = Form(...),
):
    from pipeline_next.api.deps import assert_item_owner, optional_user_id
    from pipeline_next.services.user_profile import get_profile, measurements_summary

    user_id = optional_user_id(request)
    garment = get_wardrobe_item(garment_id)
    if not garment:
        raise HTTPException(status_code=404, detail="Garment not found")
    assert_item_owner(garment, user_id)
    body_measurements = measurements_summary(get_profile(user_id)) if user_id else {}

    aligned = aligned_path_for(garment_id)
    if not aligned.exists():
        raise HTTPException(status_code=400, detail="Garment has no aligned cutout. Run alignment first.")

    try:
        garment_bytes = aligned.read_bytes()
        user_bytes = await user_photo.read()
        category = _detect_category(garment)

        try:
            result = composite_tryon(user_bytes, garment_bytes, category_hint=category)
            result_bytes = result.png_bytes
            offline = False
        except GeminiImageError:
            result_bytes = _composite_offline(user_bytes, garment_bytes, category)
            offline = True

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Try-on failed: {str(e)}")

    item_id = f"tryon_{uuid.uuid4().hex[:8]}"
    out_path = settings.storage_dir / "tryon" / f"{item_id}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(result_bytes)

    return {
        "id": item_id,
        "image_url": str(out_path.relative_to(settings.storage_dir)).replace("\\", "/"),
        "garment_id": garment_id,
        "offline": offline,
        "measurements_used": body_measurements,
    }
