import base64
import json
import logging
import urllib.request
from typing import Any, Dict, Tuple

import numpy as np
import cv2

from pipeline_next.config import settings
from pipeline_next.detectors.face_blur import face_blurrer
from pipeline_next.detectors.yolo_detector import yolo_detector

logger = logging.getLogger("VestirAI.SceneClassifier")

class SceneClassifier:
    _SCENE_PROMPT = """You are a fashion wardrobe assistant. Analyze this image and return ONLY a JSON object with no markdown, no explanation:
{
"scene": one of ["flat_single", "flat_multi", "worn_single", "worn_group"],
"person_count": integer,
"garment_count": integer,
"confidence": float 0-1
}
scene rules:

flat_single: 0 people, 1 garment laid flat
flat_multi: 0 people, 2+ garments laid flat
worn_single: exactly 1 person wearing clothes
worn_group: 2+ people visible
"""

    _SCENE_MAP = {
        "flat_single": "flat_single",
        "flat_multi": "flat_multi",
        "worn_single": "single_person",
        "worn_group": "group_photo",
    }

    def _classify_with_gemini(self, img: np.ndarray) -> Tuple[str, Dict[str, Any]]:
        if not settings.gemini_api_key:
            raise RuntimeError("Gemini API key unavailable")

        from pipeline_next.services.image_privacy import inline_data_for_gemini

        image_part = inline_data_for_gemini(img, fmt="png")
        payload = {
            "contents": [{
                "parts": [
                    {"text": self._SCENE_PROMPT},
                    image_part,
                ]
            }],
            "generationConfig": {"responseMimeType": "application/json"},
        }

        req = urllib.request.Request(
            settings.gemini_generate_content_url(settings.gemini_api_key, model="gemini-1.5-flash"),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            parsed = json.loads(text)

        raw_scene = str(parsed.get("scene", "")).strip()
        if raw_scene not in self._SCENE_MAP:
            raise ValueError(f"Unexpected Gemini scene value: {raw_scene!r}")

        return self._SCENE_MAP[raw_scene], {
            "face_count": 0,
            "person_count": int(parsed.get("person_count", 0)),
            "garment_count": int(parsed.get("garment_count", 0)),
            "confidence": float(parsed.get("confidence", 0.0)),
            "detected_people": [],
            "detected_garments": [],
            "classification_source": "gemini",
        }

    def _classify_with_yolo(self, img: np.ndarray) -> Tuple[str, Dict[str, Any]]:
        people_dets = yolo_detector.detect_people(img)
        person_count = len(people_dets)

        garment_count = 0
        garment_dets = []
        if person_count == 0:
            garment_dets = yolo_detector.detect_flat_lay_garments(img)
            garment_count = len(garment_dets)

        scene_type = "flat_single"
        if person_count > 1:
            scene_type = "group_photo"
        elif person_count == 1:
            scene_type = "single_person"
        elif garment_count > 1:
            scene_type = "flat_multi"

        return scene_type, {
            "face_count": 0,
            "person_count": person_count,
            "garment_count": garment_count,
            "detected_people": people_dets,
            "detected_garments": garment_dets,
            "classification_source": "yolo_fallback",
        }

    def classify_scene(self, img: np.ndarray) -> Tuple[str, Dict[str, Any], np.ndarray]:
        """
        Classifies an uploaded image and applies face blurring if it's a worn outfit.
        Returns:
          - scene_type: 'flat_single', 'flat_multi', 'single_person', 'group_photo'
          - metadata: dict of counts (faces, people, garments)
          - processed_img: face-blurred image (if people are present), otherwise original
        """
        try:
            scene_type, metadata = self._classify_with_gemini(img)
        except Exception as exc:  # noqa: BLE001
            logger.info("Gemini scene classification unavailable, using YOLO fallback: %s", exc)
            scene_type, metadata = self._classify_with_yolo(img)

        if scene_type in {"single_person", "group_photo"}:
            yolo_scene, yolo_meta = self._classify_with_yolo(img)
            if yolo_meta.get("person_count", 0) == 0:
                logger.info(
                    "Gemini routed to %s but YOLO found no person — using %s",
                    scene_type,
                    yolo_scene,
                )
                scene_type = yolo_scene
                metadata = yolo_meta

        face_count = 0
        final_img = img
        if scene_type in {"single_person", "group_photo"}:
            blurred_img, face_count = face_blurrer.blur_faces(img)
            final_img = blurred_img
        metadata["face_count"] = int(face_count)

        return scene_type, metadata, final_img

scene_classifier = SceneClassifier()
