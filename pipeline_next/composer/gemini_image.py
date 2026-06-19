"""Gemini-powered image generation + cutout extraction for the Outfit Composer.

Two operations:

1. ``generate_apparel(prompt, category)`` - text-to-image: generates a fashion
   catalog photo of a single garment on a pure white background. Used to seed
   the closet without uploading real photos.

2. ``extract_cutout(image_bytes, category_hint)`` - image-to-image: takes an
   uploaded photo (worn outfit, flat-lay, anything containing clothing) and
   asks Gemini to redraw the matching garment as an isolated apparel cutout on
   a pure white background. Used by the new "Gemini Cutout (Fast)" upload mode.

Both flows return RGBA bytes by piping the Gemini PNG output through
:func:`key_out_background`, which floods the canvas-corner color into an alpha
channel so the closet ends up with proper transparent cutouts.

We borrow two patterns from the reference VTON repo
(github.com/Akarsh-2004/fitted_prototype @ feature/vton-pipeline-refine):

* Hash-based caching of generated PNGs (skip the API call when an identical
  prompt/image was processed before).
* A quality-quality "looks like a garment" guardrail that rejects responses
  with empty / huge / bordering masks before they pollute the closet.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from pipeline_next.config import settings

logger = logging.getLogger("VestirAI.GeminiImage")


def _scrub_bytes_b64(image_bytes: bytes, *, prefer_jpeg: bool = False) -> Tuple[str, str]:
    """Re-encode image bytes without EXIF; return (base64, mime) for Gemini."""
    from pipeline_next.services.image_privacy import scrub_bytes_for_external_api

    clean, mime = scrub_bytes_for_external_api(image_bytes, prefer_jpeg=prefer_jpeg)
    return base64.b64encode(clean).decode("ascii"), mime


GEMINI_HOST = "https://generativelanguage.googleapis.com"
# Models that support multimodal image generation + editing via :generateContent.
# Order matters: first that succeeds wins. ``gemini-2.0-flash-exp-image-generation``
# is the confirmed image-gen model; we also try newer preview models.
# If none work, we fall back to Imagen (text-to-image) or offline rules.
# Models for text-to-image generation (no image input required).
TEXT_TO_IMAGE_MODELS: Tuple[str, ...] = (
    "gemini-2.5-flash-image",
    "gemini-2.5-pro-exp-image-generation",
    "imagen-4.0-fast-generate-001",
)
# Models that support multimodal image-to-image generation (image + text input).
# These are a subset — vanilla "gemini-2.0-flash-001" does NOT support image gen.
# WARNING: Most accounts do not have access to these models. The code gracefully
# falls back to offline extraction + compositing when they fail.
# Only models that exist on the API (404 names removed). Discovery adds account-specific extras.
IMAGE_TO_IMAGE_MODELS: Tuple[str, ...] = (
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-image-preview",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image-preview",
    "gemini-3-pro-image",
)
# Populated lazily from the ListModels API (see ``_discover_image_edit_models``).
_DISCOVERED_IMAGE_MODELS: Optional[Tuple[str, ...]] = None
_GEMINI_IMAGE_GEN_LOCK = threading.Lock()
# Imagen :predict fallback for pure text-to-image generation (no image editing).
# We use the "fast" variant to keep seed runs snappy.
IMAGEN_MODEL_FALLBACK = "imagen-4.0-fast-generate-001"
HTTP_TIMEOUT = 60

# Pure-white pixels (R,G,B >= 244 and channel spread <= 12) are treated as
# background by the key-out step. Tuned for catalog-style backgrounds; works
# for both Imagen and Gemini-multimodal outputs.
WHITE_THRESHOLD = 244
WHITE_SPREAD = 12

# Minimum / maximum opaque area ratio for a result to be considered a valid
# garment cutout (between 4% and 88% of the canvas).
MIN_AREA_RATIO = 0.04
MAX_AREA_RATIO = 0.88


@dataclass
class GeminiImage:
    """Container for a successful Gemini image response."""

    png_bytes: bytes
    source_model: str
    cached: bool = False


class GeminiImageError(Exception):
    """Raised when every Gemini image-gen model attempt fails."""


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------


def _cache_dir() -> Path:
    target = settings.storage_dir / "gemini_cache"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _hash_payload(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
        h.update(b"\x00")
    return h.hexdigest()[:24]


# ---------------------------------------------------------------------------
# Background keying (white -> transparent)
# ---------------------------------------------------------------------------


def key_out_background(png_bytes: bytes) -> bytes:
    """Convert a solid-white background PNG into an RGBA cutout.

    Strategy: any pixel whose RGB is near-white *and* whose channel spread is
    small (i.e. not a cream / off-white garment) gets alpha=0. We then run a
    small alpha feather to soften the cutout edges.
    """
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    arr = np.array(img)
    rgb = arr[:, :, :3].astype(np.int16)
    near_white = (rgb >= WHITE_THRESHOLD).all(axis=2)
    spread_ok = (rgb.max(axis=2) - rgb.min(axis=2)) <= WHITE_SPREAD
    bg_mask = near_white & spread_ok

    alpha = np.where(bg_mask, 0, 255).astype(np.uint8)

    # Feather: blur the alpha by a 1px Gaussian so the cutout edge isn't jagged.
    from PIL import ImageFilter

    alpha_img = Image.fromarray(alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))
    arr[:, :, 3] = np.array(alpha_img)

    out = Image.fromarray(arr, mode="RGBA")
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def cutout_area_ratio(rgba_bytes: bytes) -> float:
    """Return the fraction of pixels with alpha > 32 (opaque body of cutout)."""
    img = Image.open(io.BytesIO(rgba_bytes)).convert("RGBA")
    alpha = np.array(img)[:, :, 3]
    return float((alpha > 32).mean())


def ensure_garment_cutout(rgba_bytes: bytes) -> None:
    """Mirrors the reference VTON repo's `_ensure_likely_garment` guardrail.

    Raises :class:`GeminiImageError` with an actionable message if the cutout
    is empty, near-empty, or covers almost the entire canvas.
    """
    ratio = cutout_area_ratio(rgba_bytes)
    if ratio < MIN_AREA_RATIO:
        raise GeminiImageError(
            f"Generated cutout is too small ({ratio * 100:.1f}% of canvas). "
            "Gemini likely returned an empty or off-frame image."
        )
    if ratio > MAX_AREA_RATIO:
        raise GeminiImageError(
            f"Generated cutout fills almost the entire canvas ({ratio * 100:.1f}%). "
            "Gemini did not isolate the garment from its background."
        )


# ---------------------------------------------------------------------------
# Gemini HTTP plumbing
# ---------------------------------------------------------------------------


def _api_key() -> str:
    key = (
        settings.gemini_api_key
        or os.getenv("GEMINI_API_KEY_PAID", "")
        or os.getenv("GEMINI_API_KEY", "")
        or os.getenv("GOOGLE_API_KEY", "")
    )
    if not key:
        raise GeminiImageError(
            "Gemini API key is missing. Set GEMINI_API_KEY_PAID (preferred), "
            "or GEMINI_API_KEY / GOOGLE_API_KEY in .env"
        )
    return key


def _format_gemini_http_error(status: int, detail: str) -> str:
    """Turn raw Gemini HTTP errors into actionable messages."""
    if status != 429:
        return f"Gemini HTTP {status}: {detail[:300]}"

    lower = detail.lower()
    if "free_tier" in lower or "generate_content_free_tier" in lower:
        return (
            "Gemini IMAGE generation quota exhausted on the FREE TIER for this API key. "
            "Text/chat may still work (premium) but image output needs billing enabled on "
            "the Google Cloud project behind this key: https://aistudio.google.com/apikey "
            f"(raw: {detail[:180]})"
        )
    return f"Gemini HTTP 429 (rate limit / quota): {detail[:280]}"


def _post(url: str, payload: Dict, timeout: int = HTTP_TIMEOUT) -> Dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        raise GeminiImageError(_format_gemini_http_error(exc.code, detail)) from exc
    except urllib.error.URLError as exc:
        raise GeminiImageError(f"Gemini network error: {exc}") from exc


def _extract_inline_png(response: Dict) -> Optional[bytes]:
    """Walk a generateContent response and return the first inline PNG bytes."""
    candidates = response.get("candidates") or []
    for cand in candidates:
        content = cand.get("content") or {}
        for part in content.get("parts") or []:
            inline = part.get("inlineData") or part.get("inline_data")
            if not inline:
                continue
            mime = inline.get("mimeType") or inline.get("mime_type") or ""
            data = inline.get("data")
            if data and mime.startswith("image/"):
                return base64.b64decode(data)
    return None


def _gemini_multimodal_call(
    model: str,
    text_prompt: str,
    image_b64: Optional[str] = None,
    image_mime: str = "image/png",
) -> bytes:
    """Single attempt against a Gemini multimodal image-gen model."""
    url = f"{GEMINI_HOST}/v1beta/models/{model}:generateContent?key={_api_key()}"
    parts: List[Dict] = [{"text": text_prompt}]
    if image_b64:
        parts.append({"inlineData": {"mimeType": image_mime, "data": image_b64}})

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
    }
    resp = _post(url, payload)
    png = _extract_inline_png(resp)
    if png is None:
        # Surface any safety / quota / error message for easier debugging.
        snippet = json.dumps(resp)[:400]
        raise GeminiImageError(f"{model} returned no image data: {snippet}")
    return png


def _imagen_predict_call(prompt: str) -> bytes:
    """Imagen 4 :predict fallback (text-to-image only, billed tier)."""
    url = f"{GEMINI_HOST}/v1beta/models/{IMAGEN_MODEL_FALLBACK}:predict?key={_api_key()}"
    payload = {
        "instances": [{"prompt": prompt}],
        "parameters": {"sampleCount": 1, "aspectRatio": "1:1"},
    }
    resp = _post(url, payload)
    preds = resp.get("predictions") or []
    if not preds:
        raise GeminiImageError(f"Imagen returned no predictions: {json.dumps(resp)[:300]}")
    b64 = preds[0].get("bytesBase64Encoded") or preds[0].get("bytes_base64_encoded")
    if not b64:
        raise GeminiImageError(f"Imagen response missing bytesBase64Encoded: {json.dumps(preds[0])[:300]}")
    return base64.b64decode(b64)


# ---------------------------------------------------------------------------
# Public generation helpers
# ---------------------------------------------------------------------------


def _try_models(text_prompt: str, image_b64: Optional[str], image_mime: str) -> GeminiImage:
    errors: List[str] = []
    models = IMAGE_TO_IMAGE_MODELS if image_b64 else TEXT_TO_IMAGE_MODELS

    for model in models:
        try:
            if model == IMAGEN_MODEL_FALLBACK and image_b64 is None:
                png = _imagen_predict_call(text_prompt)
            else:
                png = _gemini_multimodal_call(model, text_prompt, image_b64, image_mime)
            return GeminiImage(png_bytes=png, source_model=model)
        except GeminiImageError as exc:
            errors.append(f"{model}: {exc}")
            continue

    raise GeminiImageError(
        "All Gemini image-gen models failed. Last errors: " + " | ".join(errors[-3:])
    )


def _generate_apparel_prompt(subtype: str, gtype: str, brand: str, style: str, material: str, pattern: str, primary_rgb: list) -> str:
    """Build a text-to-image prompt for generating an isolated apparel cutout."""
    prompt = (
        f"A single {subtype} ({gtype}), {style} style, made of {material}, "
        f"with a {pattern} pattern. Brand: {brand}. "
        f"Dominant color RGB: ({primary_rgb[0]}, {primary_rgb[1]}, {primary_rgb[2]}). "
        f"Isolated fashion product on pure white background, front-facing, "
        f"well-lit studio lighting, no mannequin, no human. "
        f"The garment must be centered and fill 40-60% of the frame with balanced vertical spacing. "
        f"Top garments should show the full torso shape from collar to hem. "
        f"Bottom garments should show waistband to cuffs. "
        f"Shoes should be shown as a pair side-by-side. "
        f"Output 1024x1024."
    )
    return prompt


def _make_mannequin_prompt(category_hint: Optional[str] = None) -> str:
    """Build the mannequin-aware suffix for cutout extraction prompts.

    Instructs Gemini to output a 1024x1024 image where the garment is
    positioned so our composer alignment can layer it naturally:
      - Tops centered in Y-band 185-500px (torso)
      - Bottoms centered in Y-band 430-820px (legs)
      - Shoes centered in Y-band 805-970px (feet)
      - Hats centered in Y-band 45-190px (head)
    This avoids cutouts that are tiny, huge, or off-center.
    """
    hint = (category_hint or "").lower()
    if "top" in hint or "shirt" in hint or "hoodie" in hint or "sweater" in hint or "jacket" in hint:
        position = "Center the garment in the upper-middle of the canvas. The neckline should be at roughly 20% from top, the hem at roughly 55% from top — this matches a mannequin torso."
    elif "bottom" in hint or "pants" in hint or "jeans" in hint or "skirt" in hint or "shorts" in hint:
        position = "Center the garment in the lower-middle of the canvas. The waistband should be at roughly 42% from top, the hem/cuffs at roughly 80% from top — this matches mannequin legs."
    elif "shoe" in hint or "sneaker" in hint or "boots" in hint:
        position = "Position the shoe pair at the bottom-center of the canvas. The soles should be near 95% from top, the opening at roughly 78% from top — matching mannequin feet."
    elif "hat" in hint or "cap" in hint or "beanie" in hint:
        position = "Center the headwear in the upper portion of the canvas. The crown should be at roughly 5% from top, the brim at roughly 18% from top."
    else:
        position = "Center the garment on the canvas with balanced vertical margins so it aligns with a mannequin body slot."

    return (
        "Output a 1024x1024 PNG with a transparent background (pure white #FFFFFF). "
        f"{position} "
        "The garment must be front-facing, symmetrical, well-lit, without any mannequin, body, or background shadows. "
        "Scale the garment to fill the allocated vertical band naturally."
    )


def _sample_color_from_prompt(prompt: str) -> str:
    """Extract a hex color hint from a generation prompt, defaulting to grey."""
    import re
    rgb_match = re.search(r"RGB:\s*\((\d+),\s*(\d+),\s*(\d+)\)", prompt)
    if rgb_match:
        r = int(rgb_match.group(1)); g = int(rgb_match.group(2)); b = int(rgb_match.group(3))
        return f"{r:02x}{g:02x}{b:02x}"
    color_map = {
        "navy": "326482", "blue": "326482", "denim": "326482",
        "charcoal": "32323c", "grey": "b4b4b4", "gray": "b4b4b4",
        "white": "f0f0f0", "black": "1e1e1e", "olive": "505546",
        "green": "505546", "red": "b43c3c", "brown": "503228",
        "cream": "f5f0e1", "beige": "f5f0e1", "khaki": "c3b091",
        "pink": "e8a0b0", "yellow": "e8d44d", "orange": "d4843c",
        "purple": "7c4c8c",
    }
    prompt_lower = prompt.lower()
    for word, hex_color in color_map.items():
        if word in prompt_lower:
            return hex_color
    return "cccccc"


def generate_apparel(prompt: str, *, cache_key_suffix: str = "") -> GeminiImage:
    """Text-to-image apparel cutout (Gemini / Imagen) with placeholder fallback."""
    from pipeline_next.services.placeholder_generator import generate_placeholder

    cache_id = _hash_payload(prompt.encode("utf-8"), cache_key_suffix.encode("utf-8"))
    cache_path = _cache_dir() / f"gen_{cache_id}.png"
    if cache_path.exists():
        return GeminiImage(png_bytes=cache_path.read_bytes(), source_model="cache", cached=True)

    try:
        image = _try_models(prompt, None, "image/png")
        cache_path.write_bytes(image.png_bytes)
        return image
    except GeminiImageError as exc:
        logger.warning("Gemini apparel generation failed, using placeholder: %s", exc)
        color = _sample_color_from_prompt(prompt)
        png = generate_placeholder(color, size=1024)
        cache_path.write_bytes(png)
        return GeminiImage(png_bytes=png, source_model="offline")


def extract_cutout(image_bytes: bytes, *, category_hint: Optional[str] = None) -> GeminiImage:
    """Image-to-image extraction of a garment cutout from an uploaded photo."""
    from pipeline_next.services.image_privacy import scrub_bytes_for_external_api

    image_bytes, _mime = scrub_bytes_for_external_api(image_bytes, prefer_jpeg=False)
    cache_id = _hash_payload(image_bytes, (category_hint or "").encode("utf-8"))
    cache_path = _cache_dir() / f"cut_{cache_id}.png"
    if cache_path.exists():
        return GeminiImage(png_bytes=cache_path.read_bytes(), source_model="cache", cached=True)

    hint = (
        f"Focus on the {category_hint} item if multiple garments are visible. "
        if category_hint
        else "Focus on the most prominent garment if multiple items are visible. "
    )

    hint_l = (category_hint or "").lower()
    category_rule = (
        "Extract exactly ONE clothing item. "
        "Do not include body parts, face, hair, mannequin, or other garments. "
    )
    if any(term in hint_l for term in ("upper", "top", "shirt", "hoodie", "sweater", "jacket")):
        category_rule = (
            "Extract ONLY the upper-body garment. Include the garment sleeves, "
            "collar, hood, and hem if present, but remove the human body, arms, "
            "hands, head, pants, and shoes. Do not redraw a full outfit. "
        )
    elif any(term in hint_l for term in ("lower", "bottom", "pants", "jeans", "trousers", "shorts", "skirt")):
        category_rule = (
            "Extract ONLY the lower-body garment from waistband to cuffs/hem. "
            "Remove the torso, shirt, skin, feet, and shoes. The pants should be "
            "front-facing and centered as a product cutout. "
        )
    elif any(term in hint_l for term in ("shoe", "sneaker", "footwear", "boots")):
        category_rule = (
            "Extract ONLY the pair of shoes. Remove legs, socks, pants, body, "
            "floor, and background. Output the shoes as a centered ecommerce "
            "product pair, not as part of a full outfit. "
        )
    elif any(term in hint_l for term in ("hat", "headwear", "cap", "beanie")):
        category_rule = (
            "Extract ONLY the headwear item. Remove head, hair, face, neck, body, "
            "and every other garment. "
        )

    mannequin_rule = _make_mannequin_prompt(category_hint)

    prompt = (
        "You are an ecommerce fashion product photographer. "
        f"{hint}"
        f"{category_rule}"
        "Redraw the garment from the supplied photo as a clean, centered apparel "
        "cutout on a PURE white #FFFFFF background. The garment must be "
        "front-facing, symmetrical, well-lit with soft studio lighting, no "
        "mannequin, no human body, no face, no skin, no hair, no hands, no "
        "shadows on the background, no text, no watermarks. Preserve the "
        "garment's original color, texture, fabric folds and silhouette as "
        f"faithfully as possible. {mannequin_rule}"
    )

    image_b64, mime = _scrub_bytes_b64(image_bytes, prefer_jpeg=False)
    try:
        image = _try_models(prompt, image_b64, mime)
        cache_path.write_bytes(image.png_bytes)
        return image
    except GeminiImageError:
        raise


def _sniff_mime(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _placeholder_rgba_for_prompt(prompt: str) -> bytes:
    from pipeline_next.services.placeholder_generator import generate_placeholder

    return generate_placeholder(_sample_color_from_prompt(prompt), size=1024)


def _bust_generate_cache(prompt: str, cache_key_suffix: str) -> None:
    cache_id = _hash_payload(prompt.encode("utf-8"), cache_key_suffix.encode("utf-8"))
    bad = _cache_dir() / f"gen_{cache_id}.png"
    try:
        bad.unlink(missing_ok=True)
    except OSError:
        pass


def generate_apparel_rgba(prompt: str, *, cache_key_suffix: str = "") -> Tuple[bytes, GeminiImage]:
    """Generate an apparel image and return ``(rgba_png_bytes, original)``."""
    original = generate_apparel(prompt, cache_key_suffix=cache_key_suffix)
    rgba = key_out_background(original.png_bytes)
    try:
        ensure_garment_cutout(rgba)
        return rgba, original
    except GeminiImageError as exc:
        logger.warning(
            "Apparel cutout guardrail failed (%s); using catalog placeholder for seed closet",
            exc,
        )
        _bust_generate_cache(prompt, cache_key_suffix)
        png = _placeholder_rgba_for_prompt(prompt)
        ensure_garment_cutout(png)
        return png, GeminiImage(png_bytes=png, source_model="offline-guardrail")


def extract_cutout_rgba(image_bytes: bytes, *, category_hint: Optional[str] = None) -> Tuple[bytes, GeminiImage]:
    """Extract a garment cutout from an uploaded image and return RGBA bytes."""
    original = extract_cutout(image_bytes, category_hint=category_hint)
    rgba = key_out_background(original.png_bytes)
    try:
        ensure_garment_cutout(rgba)
        return rgba, original
    except GeminiImageError as exc:
        cache_id = _hash_payload(image_bytes, (category_hint or "").encode("utf-8"))
        (_cache_dir() / f"cut_{cache_id}.png").unlink(missing_ok=True)
        raise GeminiImageError(
            f"{exc} Try a flat garment photo with a plain background."
        ) from exc


# ---------------------------------------------------------------------------
# Try-On compositing (reuses the same model fallback chain)
# ---------------------------------------------------------------------------

_TRYON_PROMPTS: Dict[str, str] = {
    "top": (
        "Paste this top onto the person's torso naturally. The neckline should "
        "align with the person's collarbone, the hem should reach the natural waist. "
        "Scale the top so the shoulders match the person's shoulder width. "
        "The garment must lie flat against the body without floating or gaps. "
        "Do not alter the user's face, arms below elbows, pants, or shoes."
    ),
    "bottom": (
        "Paste these pants onto the person's legs. The waistband must sit at the "
        "natural waistline. The legs of the pants should follow the contour of the "
        "person's legs down to the ankles. Scale the width to match the person's "
        "body proportions. Do not alter the user's top, shoes, or face."
    ),
    "shoes": (
        "Paste these shoes onto the person's feet. The heels should align with "
        "the floor plane. Scale the shoes to match the person's foot size. "
        "Do not alter the user's pants, legs, or background."
    ),
    "hat": (
        "Paste this hat onto the person's head. The brim should sit naturally on "
        "the forehead. Scale the hat to match the person's head size. "
        "Do not alter the user's face, hair, or upper body."
    ),
    "dress": (
        "Paste this dress onto the person's full body. The shoulders should align "
        "with the person's, the hem should fall naturally below the knees. "
        "The dress must follow the body's silhouette without floating. "
        "Match the person's proportions precisely."
    ),
    "garment": (
        "Overlay this garment onto the person's photo realistically. "
        "Scale and position the garment to match the person's body proportions — "
        "shoulder width, torso length, leg length. The garment must sit flush against "
        "the body with no gaps. Match lighting, perspective, and skin tone. "
        "Do not alter the user's face, hair, skin, or background."
    ),
}


def composite_tryon(
    user_image_bytes: bytes,
    garment_image_bytes: bytes,
    category_hint: str = "garment",
    cache: Optional[Dict] = None,
) -> GeminiImage:
    """Composite a garment onto a user photo using the Gemini model fallback chain.

    Returns a :class:`GeminiImage` with the composited RGBA result.
    Falls back to ``_composite_offline()`` if all Gemini models fail.
    """
    prompt = _TRYON_PROMPTS.get(category_hint, _TRYON_PROMPTS["garment"])
    text_prompt = (
        "You are a precise virtual try-on AI. The user provided a photo of themselves "
        "and a clothing item. "
        f"The item is a {category_hint}. {prompt} "
        "IMPORTANT: The garment cutout was extracted as a centered 1024x1024 product "
        "image. Scale it down to match the person's body proportions in the photo. "
        "The final composite must look like a real photograph of the person wearing "
        "that specific garment — not a sticker pasted on top. "
        "Output ONLY the composited image. Keep the original photo dimensions."
    )

    user_b64, user_mime = _scrub_bytes_b64(user_image_bytes, prefer_jpeg=True)
    garment_b64, garment_mime = _scrub_bytes_b64(garment_image_bytes, prefer_jpeg=False)

    errors: List[str] = []
    with _GEMINI_IMAGE_GEN_LOCK:
        for model in _image_edit_model_chain():
            try:
                png = _gemini_multimodal_call_two_images(
                    model=model,
                    text_prompt=text_prompt,
                    image1_b64=user_b64,
                    image1_mime=user_mime,
                    image2_b64=garment_b64,
                    image2_mime=garment_mime,
                )
                logger.info("[TryOn] Composite generated via %s", model)
                return GeminiImage(png_bytes=png, source_model=model)
            except GeminiImageError as exc:
                errors.append(f"{model}: {exc}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{model}: unexpected {exc}")

    if errors:
        logger.warning(
            "Gemini try-on composite failed for all models; falling back to offline compositor: %s",
            " | ".join(errors[-2:]),
        )
    else:
        logger.warning("Gemini try-on composite unavailable; using offline compositor")
    rgba = _composite_offline(user_image_bytes, garment_image_bytes, category_hint)
    return GeminiImage(png_bytes=rgba, source_model="offline")


def _discover_image_edit_models() -> Tuple[str, ...]:
    """Query Gemini ListModels for image-capable generateContent models."""
    global _DISCOVERED_IMAGE_MODELS
    if _DISCOVERED_IMAGE_MODELS is not None:
        return _DISCOVERED_IMAGE_MODELS

    discovered: List[str] = []
    try:
        url = f"{GEMINI_HOST}/v1beta/models?key={_api_key()}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data.get("models") or []:
            name = (item.get("name") or "").replace("models/", "")
            methods = item.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            lower = name.lower()
            if any(
                token in lower
                for token in ("image", "imagen", "flash-exp-image", "flash-image")
            ):
                discovered.append(name)
        logger.info("[Gemini] Discovered %d image-edit models", len(discovered))
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Gemini] ListModels discovery failed: %s", exc)

    _DISCOVERED_IMAGE_MODELS = tuple(discovered)
    return _DISCOVERED_IMAGE_MODELS


def _image_edit_model_chain() -> Tuple[str, ...]:
    """Static preferred models first, then API-discovered extras."""
    merged: List[str] = []
    seen: set = set()
    for model in IMAGE_TO_IMAGE_MODELS + _discover_image_edit_models():
        if model and model not in seen:
            seen.add(model)
            merged.append(model)
    return tuple(merged)


def _gemini_multimodal_call_two_images(
    model: str,
    text_prompt: str,
    image1_b64: str,
    image1_mime: str,
    image2_b64: str,
    image2_mime: str = "image/jpeg",
) -> bytes:
    """Single Gemini call with text + two image inputs."""
    url = f"{GEMINI_HOST}/v1beta/models/{model}:generateContent?key={_api_key()}"
    parts: List[Dict] = [
        {"text": text_prompt},
        {"inlineData": {"mimeType": image1_mime, "data": image1_b64}},
        {"inlineData": {"mimeType": image2_mime, "data": image2_b64}},
    ]
    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
    }
    resp = _post(url, payload)
    png = _extract_inline_png(resp)
    if png is None:
        snippet = json.dumps(resp)[:400]
        raise GeminiImageError(f"{model} returned no image data: {snippet}")
    return png


def _composite_offline(
    user_image_bytes: bytes,
    garment_image_bytes: bytes,
    category: str = "top",
) -> bytes:
    """Rule-based fallback compositing using CATEGORY_LAYOUT positioning.

    Used when all Gemini models are unavailable.
    """
    from PIL import Image
    from pipeline_next.composer.alignment import CATEGORY_LAYOUT

    user_img = Image.open(io.BytesIO(user_image_bytes)).convert("RGBA")
    garment_img = Image.open(io.BytesIO(garment_image_bytes)).convert("RGBA")

    user_w, user_h = user_img.size
    canvas_w = max(user_w, 1024)
    canvas_h = max(user_h, 1024)

    scale = min(canvas_w / user_w, canvas_h / user_h) * 0.85
    new_w = int(user_w * scale)
    new_h = int(user_h * scale)
    user_resized = user_img.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 255))
    paste_x = (canvas_w - new_w) // 2
    paste_y = (canvas_h - new_h) // 2
    canvas.alpha_composite(user_resized, (paste_x, paste_y))

    layout = CATEGORY_LAYOUT.get(category, CATEGORY_LAYOUT["top"])
    target_h = layout.get("size", 315)
    ratio = target_h / garment_img.height
    g_w = int(garment_img.width * ratio)
    g_h = int(garment_img.height * ratio)
    if g_w > layout.get("cap", 420):
        ratio = layout["cap"] / g_w
        g_w = int(g_w * ratio)
        g_h = int(g_h * ratio)
    garment_resized = garment_img.resize((g_w, g_h), Image.LANCZOS)

    gx = (canvas_w - garment_resized.width) // 2
    gy = int(canvas_h * (layout.get("y", 185) / 1024))
    canvas.alpha_composite(garment_resized, (gx, gy))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def identity_swap_tryon(
    model_image_bytes: bytes,
    user_photo_bytes: bytes,
) -> GeminiImage:
    """Replace model identity in a store/product photo with the user's appearance.

    Preserves clothing, pose, background, lighting and the store's photography
    aesthetic exactly. Only the model's face and identity change.
    """
    model_b64, model_mime = _scrub_bytes_b64(model_image_bytes, prefer_jpeg=True)
    user_b64, user_mime = _scrub_bytes_b64(user_photo_bytes, prefer_jpeg=True)

    prompt = (
        "Identity-preserving ecommerce try-on.\n"
        "Image 1 is the source product photoshoot (garment + background + pose + lighting).\n"
        "Image 2 is the customer identity reference.\n"
        "Generate exactly ONE photorealistic image.\n"
        "Keep from Image 1 exactly: garment design and fit, colors, texture, logos, pose, hands, camera angle, "
        "composition, background, shadows, and photography style.\n"
        "Change only the model identity to the person in Image 2: face shape, eyes, nose, mouth, skin tone, hairline, "
        "hair texture, and body proportions must match Image 2.\n"
        "Do NOT preserve any facial features from Image 1.\n"
        "Do NOT output extra faces, inset faces, ghost faces, duplicate people, collage panels, stickers, or text.\n"
        "Output a single full-frame fashion photo with the same aspect ratio as Image 1."
    )

    errors: List[str] = []
    with _GEMINI_IMAGE_GEN_LOCK:
        for model in _image_edit_model_chain():
            try:
                png = _gemini_multimodal_call_two_images(
                    model, prompt, model_b64, model_mime, user_b64, user_mime
                )
                logger.info("[IdentitySwap] Succeeded via %s", model)
                return GeminiImage(png_bytes=png, source_model=model)
            except GeminiImageError as exc:
                errors.append(f"{model}: {exc}")
            except Exception as exc:
                errors.append(f"{model}: unexpected {exc}")

    raise GeminiImageError(
        "Identity swap failed for all models. Last errors: " + " | ".join(errors[-3:])
    )


def generate_synthetic_avatar(
    front_photo_bytes: bytes,
    side_photo_bytes: Optional[bytes] = None,
) -> GeminiImage:
    """Synthesize a neutral full-body model reference from user photos (not a collage)."""
    front_b64, front_mime = _scrub_bytes_b64(front_photo_bytes, prefer_jpeg=True)

    prompt = (
        "Use the reference photo(s) of a real person. "
        "Generate ONE new photorealistic full-body fashion model image of that same person. "
        "Requirements: standing front-facing, neutral light gray studio background, "
        "soft even lighting, arms relaxed at sides, "
        "wearing simple fitted neutral clothes (plain white t-shirt, dark trousers). "
        "Professional e-commerce catalog style. "
        "Do NOT create a collage, diptych, or side-by-side layout. "
        "Single person only, one frame."
    )

    errors: List[str] = []
    with _GEMINI_IMAGE_GEN_LOCK:
        for model in _image_edit_model_chain():
            try:
                if side_photo_bytes:
                    side_b64, side_mime = _scrub_bytes_b64(side_photo_bytes, prefer_jpeg=True)
                    png = _gemini_multimodal_call_two_images(
                        model,
                        prompt + " Image 1: front view. Image 2: side view for identity.",
                        front_b64,
                        front_mime,
                        side_b64,
                        side_mime,
                    )
                else:
                    png = _gemini_multimodal_call(
                        model, prompt, front_b64, front_mime
                    )
                logger.info("[Avatar] Synthesized via %s", model)
                return GeminiImage(png_bytes=png, source_model=model)
            except GeminiImageError as exc:
                errors.append(f"{model}: {exc}")
            except Exception as exc:
                errors.append(f"{model}: unexpected {exc}")

    raise GeminiImageError(
        "Avatar synthesis failed. Last errors: " + " | ".join(errors[-3:])
    )


def probe_gemini_capabilities() -> Dict[str, object]:
    """Quick probe: text works vs image-gen tier (for /api/tryon/gemini-status)."""
    key = _api_key()
    out: Dict[str, object] = {
        "api_key_set": True,
        "text_model": settings.gemini_text_model,
        "text_ok": False,
        "image_models": list(_image_edit_model_chain()),
        "image_gen_ok": False,
        "image_gen_error": None,
        "tier_hint": None,
    }
    text_url = settings.gemini_generate_content_url(key)
    try:
        _post(text_url, {"contents": [{"role": "user", "parts": [{"text": "Say OK"}]}]}, timeout=20)
        out["text_ok"] = True
    except GeminiImageError as exc:
        out["text_error"] = str(exc)

    tiny_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    for model in _image_edit_model_chain():
        url = f"{GEMINI_HOST}/v1beta/models/{model}:generateContent?key={key}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": "red dot"}, {"inlineData": {"mimeType": "image/png", "data": tiny_b64}}]}],
            "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
        }
        try:
            resp = _post(url, payload, timeout=60)
            if _extract_inline_png(resp):
                out["image_gen_ok"] = True
                out["image_gen_model"] = model
                return out
        except GeminiImageError as exc:
            msg = str(exc)
            out["image_gen_error"] = msg
            if "FREE TIER" in msg:
                out["tier_hint"] = "free_tier_image_quota"
            continue
    return out


def quick_health_check() -> Dict[str, object]:
    """Cheap sanity-check for Gemini API connectivity."""
    summary: Dict[str, object] = {"models_tried": [], "ok": False, "elapsed_ms": 0}
    start = time.perf_counter()
    try:
        for model in TEXT_TO_IMAGE_MODELS:
            summary["models_tried"].append(model)
            url = f"{GEMINI_HOST}/v1beta/models/{model}?key={_api_key()}"
            try:
                with urllib.request.urlopen(url, timeout=10) as resp:
                    if resp.status == 200:
                        summary["ok"] = True
                        summary["model"] = model
                        break
            except Exception:
                continue
    finally:
        summary["elapsed_ms"] = int((time.perf_counter() - start) * 1000)
    return summary
