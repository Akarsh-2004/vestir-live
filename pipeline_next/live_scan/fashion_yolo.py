"""Fine-tuned fashion YOLO detector (Roboflow garment-classifier weights)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
from ultralytics import YOLO

from pipeline_next.config import settings
from pipeline_next.detectors.duplicate_filter import suppress_duplicates
from pipeline_next.live_scan.fashion_taxonomy import parse_roboflow_label
from pipeline_next.live_scan.types import Detection

logger = logging.getLogger("VestirAI.FashionYOLO")

_model: Optional[YOLO] = None
_model_path: Optional[str] = None


def fashion_yolo_weights_path() -> Optional[Path]:
    raw = (settings.live_scan_fashion_yolo_path or "").strip()
    if not raw:
        default = settings.base_dir / "data" / "models" / "garment-classifier" / "weights" / "best.pt"
        if default.is_file():
            return default
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = settings.base_dir / path
    return path if path.is_file() else None


def fashion_yolo_available() -> bool:
    return fashion_yolo_weights_path() is not None


def get_fashion_yolo() -> YOLO:
    global _model, _model_path
    path = fashion_yolo_weights_path()
    if path is None:
        raise FileNotFoundError(
            "Fashion YOLO weights not found. Run: python scripts/train_garment_yolo.py"
        )
    resolved = str(path.resolve())
    if _model is None or _model_path != resolved:
        logger.info("Loading fashion YOLO from %s", resolved)
        _model = YOLO(resolved)
        _model_path = resolved
    return _model


def detect_fashion_garments(
    frame: np.ndarray,
    *,
    conf_threshold: float = 0.35,
) -> list[Detection]:
    model = get_fashion_yolo()
    results = model.predict(frame, conf=conf_threshold, verbose=False)
    result = results[0]
    out: list[Detection] = []

    if result.boxes is None or len(result.boxes) == 0:
        return out

    raw_dets: list[dict[str, Any]] = []
    for i in range(len(result.boxes)):
        box = result.boxes[i]
        class_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].cpu().numpy().tolist()
        raw_name = str(result.names.get(class_id, "garment"))
        if raw_name.strip() in ("-", ""):
            continue
        _base, display, _cat = parse_roboflow_label(raw_name)
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        raw_dets.append({
            "confidence": conf,
            "box": xyxy,
            "polygon": poly,
            "label": display,
            "class_id": class_id,
            "class_name": display,
            "raw_class_name": raw_name,
            "source": "fashion-yolo",
        })

    for g in suppress_duplicates(raw_dets, iou_threshold=0.4):
        box = g.get("box") or []
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        out.append(
            Detection(
                track_id=-1,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=float(g.get("confidence", 0.0)),
                class_name=str(g.get("class_name") or "garment"),
                class_id=int(g.get("class_id", 0)),
                polygon=g.get("polygon") if isinstance(g.get("polygon"), list) else None,
            )
        )
    return out
