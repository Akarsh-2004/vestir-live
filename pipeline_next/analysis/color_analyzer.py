from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from pipeline_next.analysis.gemini_analyzer import gemini_analyzer


def extract_colors_with_gemini(rgba_img: np.ndarray) -> List[Dict[str, Any]]:
    meta = gemini_analyzer.analyze_garment(rgba_img)
    return list(meta.get("colors", []))
