from __future__ import annotations

import base64
import json
import urllib.request
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline_next.analysis.offline_rules import offline_rule_engine
from pipeline_next.config import settings


class GeminiUnavailableError(RuntimeError):
    pass


class GeminiAnalyzer:
    _PROMPT = """You are a fashion metadata extraction expert. Analyze this clothing item image and return ONLY a JSON object with no markdown:
{
"garment_type": string,
"fit": one of ["slim", "regular", "relaxed", "oversized", "tailored"],
"material": string,
"pattern": one of ["solid", "stripes", "plaid", "floral", "geometric", "animal_print", "graphic", "other"],
"brand": string or null,
"style": list of strings,
"season": list of strings from ["spring", "summer", "fall", "winter"],
"occasion": list of strings from ["everyday", "work", "formal", "athletic", "outdoor", "evening"],
"dominant_colors": [
{"name": string, "hex": string, "percentage": float}
],
Use precise fashion color names (maroon, burgundy, navy, olive, charcoal, cream, etc.) — avoid generic "brown" when a specific name fits better.
"color_harmony": one of ["monochromatic", "complementary", "analogous", "triadic", "neutral"],
"tags": list of up to 10 descriptive strings,
"embedding_keywords": list of 5-8 keywords for similarity search
}
"""

    _LIVE_SCAN_PROMPT = """You are a professional apparel cataloging assistant for a wardrobe scanning app.

You receive TWO images:
1. SCENE — the full camera view (wardrobe rail, closet, or room)
2. CROP — the isolated garment region the user selected

Task: analyze ONLY the primary garment in the CROP. Use the SCENE to infer context:
- hanging on rack / folded / on mannequin / flat lay / worn by person

IGNORE completely (do not describe):
- hangers, racks, hooks, shelves, mirrors, reflections, shadows
- people, hands, faces, price tags, bags, boxes, walls, curtains, posters
- background clutter

If you are less than 70% confident this is a real isolated garment (not a poster, print, or reflection), set:
"garment_type": "UNKNOWN", "confidence": 0.5

Return ONLY JSON (no markdown):
{
"garment_type": string,
"display_context": one of ["hanging", "folded", "mannequin", "flat_lay", "worn", "unknown"],
"fit": one of ["slim", "regular", "relaxed", "oversized", "tailored"],
"material": string,
"pattern": one of ["solid", "stripes", "plaid", "floral", "geometric", "animal_print", "graphic", "other"],
"brand": string or null,
"style": list of strings,
"season": list of strings,
"occasion": list of strings,
"dominant_colors": [{"name": string, "hex": string, "percentage": float}],
"color_harmony": string,
"tags": list of strings,
"embedding_keywords": list of strings,
"confidence": float 0-1
}
"""

    def _call_gemini(
        self,
        rgba_img: np.ndarray,
        layer_hint: Optional[str],
        parse_context: Optional[Dict[str, Any]],
        *,
        scene_bgr: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if not settings.gemini_api_key:
            raise GeminiUnavailableError("GEMINI_API_KEY not configured")

        is_live_scan = bool(parse_context and parse_context.get("live_scan"))
        prompt = self._LIVE_SCAN_PROMPT if is_live_scan else self._PROMPT

        context_lines: List[str] = []
        if layer_hint:
            context_lines.append(f"Layer hint: {layer_hint}")
        if parse_context:
            context_lines.append(f"Capture metrics: {json.dumps(parse_context)}")
        context_text = "\n".join(context_lines).strip()
        if context_text:
            prompt = f"{prompt}\n\n{context_text}"

        from pipeline_next.services.image_privacy import inline_data_for_gemini

        parts: List[Dict[str, Any]] = [{"text": prompt}]
        if is_live_scan and scene_bgr is not None:
            parts.append({"text": "SCENE image (full camera view):"})
            parts.append(inline_data_for_gemini(scene_bgr, fmt="jpeg"))
            parts.append({"text": "CROP image (selected garment — analyze this):"})
        parts.append(inline_data_for_gemini(rgba_img, fmt="png"))

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            settings.gemini_generate_content_url(settings.gemini_api_key),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                data = json.loads(response.read().decode("utf-8"))
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                return json.loads(text)
        except Exception as exc:  # noqa: BLE001
            raise GeminiUnavailableError(str(exc)) from exc

    @staticmethod
    def _normalize_output(meta: Dict[str, Any], layer_hint: Optional[str], label_type: Optional[str]) -> Dict[str, Any]:
        style = meta.get("style") or []
        season = meta.get("season") or []
        occasion = meta.get("occasion") or []
        colors = meta.get("dominant_colors") or []
        tags = list(meta.get("tags") or [])
        embedding_keywords = list(meta.get("embedding_keywords") or [])

        subtype = meta.get("garment_type", "garment")
        if tags:
            subtype = tags[0]

        out = {
            "garment_type": str(meta.get("garment_type") or "top"),
            "fit": str(meta.get("fit") or "regular"),
            "material": str(meta.get("material") or "cotton"),
            "construction": "woven",
            "pattern": str(meta.get("pattern") or "solid"),
            "subtype": str(subtype),
            "brand": meta.get("brand"),
            "style": ", ".join(str(s) for s in style if s) or "casual",
            "occasion": ", ".join(str(s) for s in occasion if s) or "everyday",
            "season": ", ".join(str(s) for s in season if s) or "all-season",
            "archetype": "minimalist",
            "layering_role": "standalone",
            "pairing_suggestions": [],
            "colors": colors,
            "color_harmony": str(meta.get("color_harmony") or "neutral"),
            "tags": tags[:10],
            "embedding_keywords": embedding_keywords[:8],
            "metadata_source": "gemini",
            "layer_hint": layer_hint,
            "label_type": label_type,
        }
        if meta.get("display_context"):
            out["display_context"] = str(meta.get("display_context"))
        if meta.get("confidence") is not None:
            out["confidence"] = float(meta.get("confidence"))
        return out

    def analyze_garment(
        self,
        rgba_img: np.ndarray,
        *,
        layer_hint: Optional[str] = None,
        label_type: Optional[str] = None,
        parse_context: Optional[Dict[str, Any]] = None,
        scene_bgr: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        try:
            raw = self._call_gemini(
                rgba_img,
                layer_hint=layer_hint,
                parse_context=parse_context,
                scene_bgr=scene_bgr,
            )
            if str(raw.get("garment_type", "")).upper() == "UNKNOWN":
                raise GeminiUnavailableError("low confidence garment")
            return self._normalize_output(raw, layer_hint, label_type)
        except GeminiUnavailableError:
            fallback = offline_rule_engine.analyze_garment(layer_hint=layer_hint, label_type=label_type)
            fallback["metadata_source"] = "offline"
            return fallback


gemini_analyzer = GeminiAnalyzer()
