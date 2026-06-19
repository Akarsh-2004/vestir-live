import json
import logging
import urllib.request
from typing import Dict, Any, List, Optional
from pipeline_next.config import settings

logger = logging.getLogger("VestirAI.GeminiClient")


class GeminiClient:
    def __init__(self):
        self.api_key = settings.gemini_api_key
        self.text_model = settings.gemini_text_model

    def _generate_content_url(self) -> str:
        return settings.gemini_generate_content_url(self.api_key)

    @staticmethod
    def _brand_prompt_line() -> str:
        return (
            '"brand": string | null — retail brand ONLY if a logo, neck label, or tag text is '
            "clearly visible in the image; otherwise null. Never guess or default to a brand."
        )

    @staticmethod
    def _normalize_brand_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
        brand = meta.get("brand")
        if brand is None:
            meta["brand"] = None
            return meta
        text = str(brand).strip()
        if not text or text.lower() in {
            "unknown",
            "n/a",
            "none",
            "null",
            "not visible",
            "not available",
            "no brand",
        }:
            meta["brand"] = None
        else:
            meta["brand"] = text
        return meta

    def analyze_garment(
        self,
        tags: List[str],
        dominant_colors: List[Dict[str, Any]],
        aspect_ratio: float,
        layer_hint: str = None,
        image_bytes: Optional[bytes] = None,
        label_type: Optional[str] = None,
        parse_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Runs garment structural and semantic analysis.
        If image_bytes is provided, sends the actual garment image to Gemini multimodal
        for accurate visual analysis. Otherwise falls back to text-only or offline rule engine.
        """
        hint = layer_hint or label_type
        if self.api_key:
            try:
                if image_bytes:
                    result = self._call_gemini_multimodal(
                        image_bytes, tags, dominant_colors, aspect_ratio, hint, parse_context
                    )
                else:
                    result = self._call_gemini_api(
                        tags, dominant_colors, aspect_ratio, hint, parse_context
                    )
                result["metadata_source"] = "gemini"
                return self._normalize_brand_metadata(result)
            except Exception as e:
                logger.warning(
                    "Gemini garment analysis failed (%s). Using offline rule engine. "
                    "Set GEMINI_API_KEY in .env for per-item metadata.",
                    e,
                )
        else:
            logger.info(
                "GEMINI_API_KEY not configured — offline garment metadata (no retail brand attribution)."
            )
        meta = self._generate_offline_fashion_meta(
            tags, dominant_colors, aspect_ratio, hint, label_type=label_type
        )
        meta["metadata_source"] = "offline"
        return meta

    @staticmethod
    def _primary_color_name(tags: List[str], dominant_colors: List[Dict[str, Any]]) -> str:
        from pipeline_next.analysis.siglip_tagger import ColorNames

        if dominant_colors:
            rgb = dominant_colors[0].get("rgb") or [128, 128, 128]
            oklch = dominant_colors[0].get("oklch")
            name = ColorNames.get_closest_name(rgb, oklch=oklch)
            if name == "navy" and oklch and oklch[0] < 0.32:
                return "black"
            return name
        for tag in tags:
            if tag in ("black", "white", "grey", "green", "brown", "beige"):
                return tag
        for tag in tags:
            if tag in ("blue", "red", "navy"):
                return tag
        return tags[0] if tags else "grey"

    @staticmethod
    def _format_parse_context(parse_context: Optional[Dict[str, Any]]) -> str:
        if not parse_context:
            return ""
        lines = []
        parse_label = parse_context.get("parse_label")
        if parse_label:
            lines.append(f"- Semantic body region: {parse_label}")
        detected = parse_context.get("detected_classes") or parse_context.get("parse_detected_classes")
        if detected:
            lines.append(f"- Human-parse detected classes in this crop: {', '.join(detected)}")
        confidence = parse_context.get("confidence")
        if confidence is not None:
            lines.append(f"- Parse confidence: {confidence:.2f}")
        pixel_area = parse_context.get("pixel_area")
        if pixel_area:
            lines.append(f"- Garment pixel area: {pixel_area}")
        return ("\n" + "\n".join(lines)) if lines else ""

    def _call_gemini_multimodal(
        self,
        image_bytes: bytes,
        tags: List[str],
        dominant_colors: List[Dict[str, Any]],
        aspect_ratio: float,
        layer_hint: str = None,
        parse_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send the actual garment image to Gemini multimodal for visual analysis."""
        url = self._generate_content_url()

        colors_summary = ", ".join([f"{c['rgb']} with weight {c['weight']:.2f}" for c in dominant_colors])
        layer_hint_text = f"\n- Layering hint / Anatomical location: {layer_hint}" if layer_hint else ""
        parse_context_text = self._format_parse_context(parse_context)

        brand_line = self._brand_prompt_line()
        prompt = f"""You are a highly precise fashion AI expert. Analyze the garment in the provided image.
Visual parameters:{layer_hint_text}{parse_context_text}
- Tags: {tags}
- Dominant colors: {colors_summary}

Return ONLY valid JSON:
{{"garment_type": "outerwear"|"top"|"bottom"|"shoes"|"dress"|"accessory",
"fit": "slim"|"oversized"|"regular"|"relaxed",
"material": "cotton"|"wool"|"denim"|"leather"|"knit"|"nylon"|"linen",
"construction": "knit"|"woven"|"canvas"|"jersey",
"pattern": "solid"|"striped"|"checkered"|"graphic"|"textured",
"subtype": "jacket"|"hoodie"|"t-shirt"|"sweater"|"trousers"|"jeans"|"sneakers"|"boots"|"cap"|"tote-bag",
{brand_line},
"style": "casual"|"minimalist"|"gorpcore"|"streetwear"|"smart-casual"|"workwear",
"occasion": "daily"|"formal"|"outdoor"|"nightout"|"sports",
"season": "spring/autumn"|"winter"|"summer"|"all-season",
"archetype": "minimalist"|"utilitarian"|"classic"|"skater"|"outdoor-enthusiast",
"layering_role": "outer"|"mid"|"base"|"standalone",
"pairing_suggestions": ["suggestion1","suggestion2","suggestion3"]}}"""

        import base64
        from pipeline_next.services.image_privacy import scrub_bytes_for_external_api

        clean_bytes, mime = scrub_bytes_for_external_api(image_bytes, prefer_jpeg=False)
        image_b64 = base64.b64encode(clean_bytes).decode("ascii")
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime, "data": image_b64}}
                ]
            }],
            "generationConfig": {"responseMimeType": "application/json"}
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            text_response = res_data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return json.loads(text_response)

    def _call_gemini_api(
        self,
        tags: List[str],
        dominant_colors: List[Dict[str, Any]],
        aspect_ratio: float,
        layer_hint: str = None,
        parse_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Direct, zero-dependency REST call to the Gemini v1beta API."""
        url = self._generate_content_url()

        # Build prompt
        colors_summary = ", ".join([f"{c['rgb']} with weight {c['weight']:.2f}" for c in dominant_colors])
        layer_hint_text = f"\n        - Layering hint / Anatomical location: {layer_hint} (Important: this indicates whether the crop is physically on the upper-body top/outerwear, lower-body bottom, or shoes)." if layer_hint else ""
        parse_context_text = self._format_parse_context(parse_context).replace("\n", "\n        ")
        
        prompt = f"""
        You are a highly precise fashion AI expert.
        Analyze this garment with the following computed visual parameters:
        - Image Aspect Ratio (Height/Width): {aspect_ratio:.2f}{layer_hint_text}{parse_context_text}
        - Visual computer vision tags: {tags}
        - Dominant colors: {colors_summary}

        You must return a strictly valid JSON object matching this schema EXACTLY:
        {{
            "garment_type": "outerwear" | "top" | "bottom" | "shoes" | "dress" | "accessory",
            "fit": "slim" | "oversized" | "regular" | "relaxed",
            "material": "cotton" | "wool" | "denim" | "leather" | "knit" | "nylon" | "linen",
            "construction": "knit" | "woven" | "canvas" | "jersey",
            "pattern": "solid" | "striped" | "checkered" | "graphic" | "textured",
            "subtype": "jacket" | "hoodie" | "t-shirt" | "sweater" | "trousers" | "jeans" | "sneakers" | "boots" | "cap" | "tote-bag",
            {self._brand_prompt_line()},
            "style": "casual" | "minimalist" | "gorpcore" | "streetwear" | "smart-casual" | "workwear",
            "occasion": "daily" | "formal" | "outdoor" | "nightout" | "sports",
            "season": "spring/autumn" | "winter" | "summer" | "all-season",
            "archetype": "minimalist" | "utilitarian" | "classic" | "skater" | "outdoor-enthusiast",
            "layering_role": "outer" | "mid" | "base" | "standalone",
            "pairing_suggestions": ["string of outfit pairing suggestion 1", "string of outfit pairing suggestion 2", "string of outfit pairing suggestion 3"]
        }}

        Do NOT add any markdown formatting, code blocks (like ```json), or conversational text. Return ONLY the JSON object.
        """
        
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json"
            }
        }
        
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        
        with urllib.request.urlopen(req, timeout=8) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            text_response = res_data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return json.loads(text_response)

    def _generate_offline_fashion_meta(
        self,
        tags: List[str],
        dominant_colors: List[Dict[str, Any]],
        aspect_ratio: float,
        layer_hint: str = None,
        label_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Local Smart Fashion Intelligence Rule Engine.
        Synthesizes highly-detailed fashion taxonomies and styling parameters
        without external API dependencies.
        """
        primary_color = self._primary_color_name(tags, dominant_colors)
        tag_blob = " ".join(tags).lower()

        # Normalize layer_hint to supported offline taxonomy categories
        normalized_hint = None
        hint_source = label_type or layer_hint
        if hint_source:
            lh_lower = hint_source.lower()
            if lh_lower in ["upper", "top_garment", "top"]:
                normalized_hint = "upper"
            elif lh_lower in ["outerwear"]:
                normalized_hint = "outerwear"
            elif lh_lower in ["lower", "bottom_garment", "bottom"]:
                normalized_hint = "lower"
            elif lh_lower in ["shoes", "left_shoe", "right_shoe", "footwear"]:
                normalized_hint = "shoes"
            elif lh_lower in ["dress", "dress_piece"]:
                normalized_hint = "dress"
            elif lh_lower == "hat":
                normalized_hint = "hat"
            elif lh_lower == "bag":
                normalized_hint = "bag"

        # Rule 1: Use normalized_hint if provided to bypass aspect ratio errors
        if normalized_hint == "outerwear":
            garment_type = "outerwear"
            subtype = f"{primary_color} jacket"
            material = "nylon" if primary_color in ["black", "blue"] else "wool"
            construction = "woven"
            pattern = "solid"
            fit = "oversized"
            brand = None
            style = "gorpcore" if material == "nylon" else "minimalist"
            occasion = "outdoor" if style == "gorpcore" else "daily"
            season = "winter"
            archetype = "outdoor-enthusiast" if style == "gorpcore" else "minimalist"
            layering_role = "outer"
            pairings = [
                "Relaxed-fit raw denim jeans and chunky black boots.",
                "A beige waffle-knit long sleeve shirt underneath.",
                "A lightweight nylon cross-body bag."
            ]
        elif normalized_hint == "upper":
            garment_type = "top"
            base_subtype = "sweater" if "relaxed-fit" in tag_blob or "knit" in tag_blob else "shirt"
            subtype = f"{primary_color} {base_subtype}"
            material = "knit" if base_subtype == "sweater" else "cotton"
            construction = "knit" if base_subtype == "sweater" else "jersey"
            pattern = "solid"
            fit = "relaxed" if "relaxed-fit" in tag_blob else "regular"
            brand = None
            style = "minimalist" if fit == "regular" else "streetwear"
            occasion = "daily"
            season = "spring/autumn" if subtype == "sweater" else "summer"
            archetype = "minimalist" if style == "minimalist" else "classic"
            layering_role = "mid" if subtype == "sweater" else "base"
            pairings = [
                "Tailored dress trousers and leather chelsea boots.",
                "Layered over an oxford collared white shirt.",
                "An oversized wool trench coat in cold weather."
            ]
        elif normalized_hint == "lower":
            garment_type = "bottom"
            is_denim = (
                primary_color in ("blue", "navy", "black", "grey")
                or "denim" in tag_blob
                or "textured" in tag_blob
            )
            base_subtype = "jeans" if is_denim else "trousers"
            subtype = f"{primary_color} {base_subtype}"
            material = "denim" if base_subtype == "jeans" else "cotton"
            construction = "woven"
            pattern = "solid"
            fit = "relaxed" if "relaxed-fit" in tag_blob else "regular"
            brand = None
            style = "streetwear" if fit == "relaxed" else "minimalist"
            occasion = "daily"
            season = "all-season"
            archetype = "skater" if fit == "relaxed" else "minimalist"
            layering_role = "standalone"
            pairings = [
                f"A white cropped t-shirt and clean {primary_color} sneakers.",
                "An oversized black zip-up hoodie for a comfortable relaxed silhouette.",
                "A vintage knitted knit sweater to contrast textures."
            ]
        elif normalized_hint == "shoes":
            garment_type = "shoes"
            subtype = "sneakers" if "sportswear" in tags or "relaxed" in tags else "boots"
            material = "leather"
            construction = "canvas" if subtype == "sneakers" else "woven"
            pattern = "solid"
            fit = "regular"
            brand = None
            style = "streetwear" if subtype == "sneakers" else "minimalist"
            occasion = "sports" if subtype == "sneakers" else "nightout"
            season = "all-season"
            archetype = "classic"
            layering_role = "standalone"
            pairings = [
                "Baggy utility carpenter pants and an oversized white tee.",
                "Classic ankle-cropped chinos and an active windbreaker.",
                "A clean grey melange sweat suit."
            ]
        elif normalized_hint == "dress":
            garment_type = "dress"
            subtype = f"{primary_color} dress"
            material = "cotton"
            construction = "woven"
            pattern = "solid"
            fit = "regular"
            brand = None
            style = "minimalist"
            occasion = "daily"
            season = "spring/autumn"
            archetype = "classic"
            layering_role = "standalone"
            pairings = [
                "Strappy heeled sandals and a structured leather tote.",
                "White minimal sneakers and a cropped denim jacket.",
                "Gold hoop earrings and a thin chain necklace.",
            ]
        elif normalized_hint == "hat":
            garment_type = "accessory"
            subtype = "cap"
            material = "cotton"
            construction = "woven"
            pattern = "solid"
            fit = "regular"
            brand = None
            style = "streetwear"
            occasion = "daily"
            season = "summer"
            archetype = "skater"
            layering_role = "standalone"
            pairings = [
                "A matching casual t-shirt and light shorts.",
                "An oversized hoodie and high-top sneakers."
            ]
        elif normalized_hint == "bag":
            garment_type = "accessory"
            subtype = "tote-bag"
            material = "cotton"
            construction = "canvas"
            pattern = "solid"
            fit = "regular"
            brand = None
            style = "minimalist"
            occasion = "daily"
            season = "all-season"
            archetype = "minimalist"
            layering_role = "standalone"
            pairings = [
                "A plain white knit sweater and dark blue jeans.",
                "Chunky neutral loafers and a minimalist trench coat."
            ]
        else:
            # Fallback to standard aspect ratio-based classification for flat lays
            if aspect_ratio > 1.4:
                # Bottoms / Pants
                garment_type = "bottom"
                subtype = "jeans" if "blue" in tags else "trousers"
                material = "denim" if "blue" in tags else "cotton"
                construction = "woven"
                pattern = "solid"
                fit = "relaxed" if "relaxed-fit" in tags else "regular"
                brand = None
                style = "streetwear" if "relaxed" in tags else "minimalist"
                occasion = "daily"
                season = "all-season"
                archetype = "skater" if "relaxed" in tags else "minimalist"
                layering_role = "standalone"
                pairings = [
                    f"A white cropped t-shirt and clean {primary_color} sneakers.",
                    "An oversized black zip-up hoodie for a comfortable relaxed silhouette.",
                    "A vintage knitted knit sweater to contrast textures."
                ]
            elif aspect_ratio > 0.95:
                # Tops / Jackets / Hoodies
                if "textured" in tags:
                    garment_type = "outerwear"
                    subtype = "jacket"
                    material = "wool" if primary_color in ["brown", "grey"] else "nylon"
                    construction = "woven"
                    pattern = "textured"
                    fit = "oversized"
                    brand = None
                    style = "gorpcore" if material == "nylon" else "minimalist"
                    occasion = "outdoor" if style == "gorpcore" else "daily"
                    season = "winter"
                    archetype = "outdoor-enthusiast" if style == "gorpcore" else "minimalist"
                    layering_role = "outer"
                    pairings = [
                        "Relaxed-fit raw denim jeans and chunky black boots.",
                        "A beige waffle-knit long sleeve shirt underneath.",
                        "A lightweight nylon cross-body bag."
                    ]
                else:
                    garment_type = "top"
                    subtype = "hoodie" if "relaxed-fit" in tags else "t-shirt"
                    material = "cotton"
                    construction = "jersey"
                    pattern = "solid"
                    fit = "relaxed" if "relaxed-fit" in tags else "regular"
                    brand = None
                    style = "streetwear" if fit == "relaxed" else "casual"
                    occasion = "daily"
                    season = "spring/autumn" if subtype == "hoodie" else "summer"
                    archetype = "classic"
                    layering_role = "mid" if subtype == "hoodie" else "base"
                    pairings = [
                        "Wide-leg pleated trousers and clean leather loafers.",
                        "An unbuttoned flannel shirt over top.",
                        "Dark wash utilitarian cargo pants."
                    ]
            elif aspect_ratio < 0.6:
                # Accessories / Shoes
                garment_type = "shoes"
                subtype = "sneakers"
                material = "leather"
                construction = "canvas"
                pattern = "solid"
                fit = "regular"
                brand = None
                style = "casual"
                occasion = "daily"
                season = "all-season"
                archetype = "classic"
                layering_role = "standalone"
                pairings = [
                    "Baggy utility carpenter pants and an oversized white tee.",
                    "Classic ankle-cropped chinos and an active windbreaker.",
                    "A clean grey melange sweat suit."
                ]
            else:
                # Fallback
                garment_type = "top"
                subtype = "sweater"
                material = "knit"
                construction = "knit"
                pattern = "solid"
                fit = "regular"
                brand = None
                style = "smart-casual"
                occasion = "daily"
                season = "spring/autumn"
                archetype = "minimalist"
                layering_role = "mid"
                pairings = [
                    "Tailored dress trousers and leather chelsea boots.",
                    "Layered over an oxford collared white shirt.",
                    "An oversized wool trench coat in cold weather."
                ]

        return {
            "garment_type": garment_type,
            "fit": fit,
            "material": material,
            "construction": construction,
            "pattern": pattern,
            "subtype": subtype,
            "brand": brand,
            "style": style,
            "occasion": occasion,
            "season": season,
            "archetype": archetype,
            "layering_role": layering_role,
            "pairing_suggestions": pairings
        }

    def generate_perfect_outfit(self, items: List[Dict[str, Any]], style_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Uses Gemini flash API to coordinate a perfect, harmonious outfit from a list of
        available digital closet items and predicts optimal 2D try-on offsets for perfect fitting.

        ``style_prompt`` is an optional free-form aesthetic description (e.g.
        ``"cyberpunk streetwear"``) that biases the AI stylist's selection.
        """
        if not items:
            return {
                "style_name": "Default Minimalist",
                "explanation": "No wardrobe items are available in your digital closet yet. Upload some clothes to start auto-styling!",
                "active_items": {},
                "fitting": {}
            }

        if self.api_key:
            try:
                return self._call_gemini_styling_api(items, style_prompt=style_prompt)
            except Exception as e:
                print(f"Gemini auto-styling API failed: {e}. Falling back to offline rule matching...")

        return self._generate_offline_perfect_outfit(items, style_prompt=style_prompt)

    def _call_gemini_styling_api(self, items: List[Dict[str, Any]], style_prompt: Optional[str] = None) -> Dict[str, Any]:
        url = self._generate_content_url()
        
        # Summarize closet items for Gemini
        closet_summary = []
        for i in items:
            closet_summary.append({
                "id": i["id"],
                "garment_type": i.get("garment_type", "unknown"),
                "subtype": i.get("subtype", "unknown"),
                "brand": i.get("brand", "unknown"),
                "colors": i.get("colors", []),
                "tags": i.get("tags", []),
                "style": i.get("style", "casual"),
                "layering_role": i.get("layering_role", "base")
            })

        style_prompt_block = (
            f"\n        Aesthetic direction from the user (treat as a strong style constraint): {style_prompt!r}\n"
            if style_prompt
            else ""
        )

        prompt = f"""
        You are a world-class high-fashion digital stylist.{style_prompt_block}
        We have a flat 1024x1024 outfit composer (no mannequin, just stacked apparel cutouts) and a digital closet containing the following items:
        {json.dumps(closet_summary, indent=2)}

        Your tasks are:
        1. Select a highly harmonious, premium, and aesthetically cohesive outfit combination from the list.
           - Try to include a 'top', a 'bottom', and 'shoes'.
           - (Optional) Include 'outerwear' and an 'accessory' (especially a hat / cap) if they fit the theme perfectly.
           - You can select AT MOST one item per category (tops, bottoms, shoes, outerwear, accessories).
           - When a user aesthetic is provided above, prioritise items whose tags/style/material align with it.
        2. Predict the **optimal 2D try-on fitting parameters** (scale, x-offset, y-offset) for EACH chosen item ID so that they fit the front-facing mannequin silhouette perfectly.
           - We place clothes using relative overlay boxes. Predict offsets as numbers:
             - scale: percentage scale, standard is 100 (range: 80 to 130).
             - x: horizontal offset in pixels, standard is 0 (range: -30 to 30).
             - y: vertical offset in pixels, standard is 0 (range: -50 to 50).
             - Predict adjustments specifically to correct any visual gaps. For example, if a jacket should be styled oversized, set scale: 110, y: 5.
        3. Formulate a catchy Style Combination name (e.g. "Tokyo Workwear Utility") and a detailed explanation of why these pieces are harmonious (e.g. why their colors, materials, and silhouettes sync up beautifully).

        You must return a strictly valid JSON object matching this schema EXACTLY:
        {{
            "style_name": "String name of outfit style",
            "explanation": "Detailed professional styling advice and explanation",
            "active_items": {{
                "top": "selected_item_id_or_empty_string",
                "bottom": "selected_item_id_or_empty_string",
                "shoes": "selected_item_id_or_empty_string",
                "outerwear": "selected_item_id_or_empty_string",
                "accessory": "selected_item_id_or_empty_string"
            }},
            "fitting": {{
                "selected_item_id_1": {{ "scale": 100, "x": 0, "y": 0 }},
                "selected_item_id_2": {{ "scale": 95, "x": 5, "y": -10 }}
            }}
        }}

        Do NOT add any markdown formatting, code blocks (like ```json), or conversational text. Return ONLY the JSON object.
        """
        
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ]
        }
        
        headers = {
            "Content-Type": "application/json"
        }
        
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )
        
        with urllib.request.urlopen(req, timeout=12) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            text = res_data["contents"][0]["parts"][0]["text"]
            
            # Clean up potential markdown formatting block wrappers
            text_cleaned = text.strip()
            if text_cleaned.startswith("```"):
                lines = text_cleaned.split("\n")
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].strip() == "```":
                    lines = lines[:-1]
                text_cleaned = "\n".join(lines).strip()
                
            return json.loads(text_cleaned)

    def _generate_offline_perfect_outfit(self, items: List[Dict[str, Any]], style_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Local fallback rule engine to style a neat coordinate with standard fitting values.

        When a ``style_prompt`` is provided we bias the per-category pick toward
        items whose tags/style/material overlap with the prompt keywords.
        """
        prompt_terms: List[str] = []
        if style_prompt:
            prompt_terms = [t.strip().lower() for t in style_prompt.replace(",", " ").split() if t.strip()]

        def _score(item: Dict[str, Any]) -> int:
            if not prompt_terms:
                return 0
            haystack = " ".join(
                str(v).lower()
                for v in (
                    item.get("style"),
                    item.get("material"),
                    item.get("archetype"),
                    item.get("occasion"),
                    " ".join(item.get("tags") or []),
                )
                if v
            )
            return sum(1 for term in prompt_terms if term in haystack)

        def _best(pool: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if not pool:
                return None
            return sorted(pool, key=_score, reverse=True)[0]

        tops = [i for i in items if i.get("garment_type", "").lower() == "top"]
        bottoms = [i for i in items if i.get("garment_type", "").lower() == "bottom"]
        shoes = [i for i in items if i.get("garment_type", "").lower() == "shoes"]
        outerwear = [i for i in items if i.get("garment_type", "").lower() == "outerwear"]
        accessories = [i for i in items if i.get("garment_type", "").lower() == "accessory"]

        active_items: Dict[str, str] = {}
        fitting: Dict[str, Dict[str, int]] = {}

        for label, pool in (("top", tops), ("bottom", bottoms), ("shoes", shoes), ("outerwear", outerwear), ("accessory", accessories)):
            pick = _best(pool)
            if pick is not None:
                active_items[label] = pick["id"]
                fitting[pick["id"]] = {"scale": 100, "x": 0, "y": 0}

        if style_prompt:
            style_name = f"{style_prompt.title()} Capsule"
            explanation = (
                f"Offline rule engine selected the closet items whose tags best match '{style_prompt}'. "
                "Connect a Gemini API key in .env to unlock the full AI stylist for richer aesthetic reasoning."
            )
        else:
            style_name = "Standard Studio Coordination (Offline Fallback)"
            explanation = (
                "We composed a sleek, balanced base profile using your first closet items. "
                "Connect your Gemini API Key in .env to unlock AI-assisted aesthetic recommendations and spatial try-on positioning!"
            )

        return {
            "style_name": style_name,
            "explanation": explanation,
            "active_items": active_items,
            "fitting": fitting,
        }

    def classify_garment_crop_for_review(
        self,
        image_bytes: bytes,
        *,
        parse_label: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        Lightweight review-time classifier: category + subtype + confidence.
        Returns None on missing API key or any failure (caller uses heuristics).
        """
        if not self.api_key or not image_bytes:
            return None

        url = self._generate_content_url()
        hint = f" Parser hint: {parse_label}." if parse_label else ""
        prompt = f"""You are a fashion garment classifier. Look at this clothing crop image.{hint}

Return ONLY valid JSON:
{{
  "category": "top" | "bottom" | "outerwear" | "dress" | "shoes" | "hat" | "accessory",
  "subtype": "shirt" | "button-down shirt" | "sweater" | "hoodie" | "t-shirt" | "blouse" | "jeans" | "trousers" | "shorts" | "skirt" | "sneakers" | "boots" | "jacket" | "dress" | "cap",
  "confidence": 0.0,
  "reasons": ["short reason"]
}}

Rules:
- Patterned woven shirts are "shirt" or "button-down shirt", NOT sweater.
- Sweater requires visible knit/wool/fleece construction.
- confidence is 0.0-1.0 for your category+subtype together."""

        import base64
        from pipeline_next.services.image_privacy import scrub_bytes_for_external_api

        clean_bytes, mime = scrub_bytes_for_external_api(image_bytes, prefer_jpeg=False)
        image_b64 = base64.b64encode(clean_bytes).decode("ascii")
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime, "data": image_b64}},
                ],
            }],
            "generationConfig": {"responseMimeType": "application/json"},
        }

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=12) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                text_response = res_data["candidates"][0]["content"]["parts"][0]["text"].strip()
                parsed = json.loads(text_response)
                if not isinstance(parsed, dict):
                    return None
                parsed["metadata_source"] = "gemini_review"
                return parsed
        except Exception as exc:
            logger.warning("Gemini review classification failed: %s", exc)
            return None


gemini_client = GeminiClient()
