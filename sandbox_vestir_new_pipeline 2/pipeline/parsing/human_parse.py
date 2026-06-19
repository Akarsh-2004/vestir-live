"""Unified human parsing entry — SCHP CE2P (default), optional FASHN via env."""

import logging
from typing import Tuple

import numpy as np

from pipeline_next.config import settings
from pipeline_next.parsing.schp.inference import ParsingResult, run_schp_inference

logger = logging.getLogger("VestirAI.HumanParse")


def run_human_parse(img_rgb: np.ndarray) -> Tuple[ParsingResult, str]:
    """
    Run semantic human parsing on an RGB image crop.

    Default stack for Vestir addon / worn-outfit flows:
      - SCHP CE2P for anatomical garment regions (structure, waist/legs/feet)
      - SegFormer-B2 clothing parser runs separately in addon parse for slot
        evidence and cleaner RGBA crops (see vestir_addon.stages.parse)

    Set HUMAN_PARSER_PRIMARY=fashn only if you explicitly want the FASHN model
    instead of SCHP (not the default product path).
    """
    primary = getattr(settings, "human_parser_primary", "schp").lower()

    if primary == "fashn":
        try:
            from pipeline_next.parsing.fashn.inference import run_fashn_inference

            return run_fashn_inference(img_rgb), "fashn"
        except Exception as exc:
            logger.warning("FASHN human parser unavailable (%s). Falling back to SCHP.", exc)

    return run_schp_inference(img_rgb), "schp"
