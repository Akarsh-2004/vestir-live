"""CLIP zero-shot garment validation and embeddings (lazy-loaded)."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("VestirAI.LiveScanCLIP")

GARMENT_PROMPTS: tuple[str, ...] = (
    "a shirt",
    "a t-shirt",
    "a pair of pants",
    "a dress",
    "a jacket",
    "a hoodie",
    "a sweater",
    "a skirt",
    "a coat",
    "a blouse",
    "hanging clothes on a rack",
)

NON_GARMENT_PROMPTS: tuple[str, ...] = (
    "a wall",
    "a mirror",
    "a wooden table",
    "a chair",
    "a person's face",
    "a clothing hanger without clothes",
    "a carpet",
    "a poster",
    "a window",
    "a door",
)


class CLIPEngine:
    _instance: Optional["CLIPEngine"] = None

    def __init__(self) -> None:
        self._model = None
        self._processor = None
        self._failed = False

    @classmethod
    def get(cls) -> "CLIPEngine":
        if cls._instance is None:
            cls._instance = CLIPEngine()
        return cls._instance

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if self._failed:
            return False
        try:
            from transformers import CLIPModel, CLIPProcessor
            import torch

            self._processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self._model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self._model.eval()
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device)
            self._torch = torch
            logger.info("CLIP loaded for live scan validation")
            return True
        except Exception as exc:
            logger.warning("CLIP unavailable for live scan: %s", exc)
            self._failed = True
            return False

    @staticmethod
    def _to_pil(bgr_or_rgba: np.ndarray):
        from PIL import Image

        if bgr_or_rgba.shape[2] == 4:
            rgb = cv2.cvtColor(bgr_or_rgba, cv2.COLOR_BGRA2RGB)
            alpha = bgr_or_rgba[:, :, 3]
            rgb[alpha < 40] = 255
        else:
            rgb = cv2.cvtColor(bgr_or_rgba, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def classify(
        self,
        image_bgr: np.ndarray,
        *,
        garment_prompts: tuple[str, ...] = GARMENT_PROMPTS,
        non_garment_prompts: tuple[str, ...] = NON_GARMENT_PROMPTS,
    ) -> Tuple[str, float, float, Dict[str, float]]:
        """Return (best_label, garment_score, non_garment_score, all_probs)."""
        if not self._load():
            return "unknown", 0.5, 0.5, {}

        labels = list(garment_prompts) + list(non_garment_prompts)
        try:
            pil = self._to_pil(image_bgr)
            inputs = self._processor(text=labels, images=pil, return_tensors="pt", padding=True)
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with self._torch.no_grad():
                outputs = self._model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1)[0].cpu().numpy()

            n_g = len(garment_prompts)
            garment_score = float(probs[:n_g].sum())
            non_garment_score = float(probs[n_g:].sum())
            best_idx = int(probs.argmax())
            best_label = labels[best_idx]
            prob_map = {labels[i]: float(probs[i]) for i in range(len(labels))}
            return best_label, garment_score, non_garment_score, prob_map
        except Exception as exc:
            logger.warning("CLIP classify failed: %s", exc)
            return "unknown", 0.5, 0.5, {}

    def embedding(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        if not self._load():
            return None
        try:
            pil = self._to_pil(image_bgr)
            inputs = self._processor(images=pil, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with self._torch.no_grad():
                feats = self._model.get_image_features(**inputs)
                vec = feats[0].cpu().numpy().astype(np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            return vec
        except Exception as exc:
            logger.warning("CLIP embedding failed: %s", exc)
            return None


clip_engine = CLIPEngine.get()
