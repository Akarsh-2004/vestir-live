"""Async background processing for captured garment crops."""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock

import cv2
import numpy as np


class ProcessStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


@dataclass
class CapturedItem:
    item_id: str
    track_id: int
    crop: np.ndarray
    class_name: str
    confidence: float
    blur_score: float
    quality_score: float
    status: ProcessStatus = ProcessStatus.QUEUED
    attributes: dict = field(default_factory=dict)
    selected: bool = True
    error: str | None = None


def _dominant_color_name(crop: np.ndarray) -> str:
    """Lightweight color label from crop (prototype stand-in for Gemini)."""
    if crop.size == 0:
        return "unknown"
    small = cv2.resize(crop, (32, 32))
    pixels = small.reshape(-1, 3).astype(np.float32)
    mean_bgr = pixels.mean(axis=0)
    b, g, r = mean_bgr
    if r > 180 and g > 180 and b > 180:
        return "white"
    if r < 60 and g < 60 and b < 60:
        return "black"
    if r > g and r > b:
        return "red" if r > 120 else "brown"
    if g > r and g > b:
        return "green"
    if b > r and b > g:
        return "blue"
    if abs(r - g) < 30 and r > b:
        return "beige"
    return "neutral"


def _map_category(class_name: str) -> str:
    name = class_name.lower()
    if any(k in name for k in ("shirt", "top", "tee", "blouse")):
        return "top"
    if any(k in name for k in ("pant", "jean", "trouser", "short")):
        return "bottom"
    if "dress" in name:
        return "dress"
    if any(k in name for k in ("jacket", "coat", "outer")):
        return "outerwear"
    return "top"


def process_crop(item: CapturedItem) -> CapturedItem:
    """Simulate cloud enrichment (Gemini) with local heuristics."""
    time.sleep(0.4 + np.random.uniform(0, 0.3))
    try:
        color = _dominant_color_name(item.crop)
        category = _map_category(item.class_name)
        item.attributes = {
            "category": category,
            "subcategory": item.class_name.replace("_", " "),
            "primaryColor": color,
            "pattern": "solid",
            "confidence": round(min(item.confidence + 0.1, 0.95), 2),
            "detectionClass": item.class_name,
        }
        item.status = ProcessStatus.DONE
    except Exception as exc:
        item.status = ProcessStatus.FAILED
        item.error = str(exc)
    return item


class AsyncProcessor:
    """Processes all captured snapshots in parallel (not sequentially)."""

    def __init__(self, max_workers: int = 4):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._items: dict[str, CapturedItem] = {}
        self._lock = Lock()

    def submit(self, crop: np.ndarray, track_id: int, class_name: str, confidence: float,
               blur_score: float, quality_score: float) -> str:
        item_id = str(uuid.uuid4())
        item = CapturedItem(
            item_id=item_id,
            track_id=track_id,
            crop=crop.copy(),
            class_name=class_name,
            confidence=confidence,
            blur_score=blur_score,
            quality_score=quality_score,
        )
        with self._lock:
            self._items[item_id] = item

        def _on_done(future):
            result = future.result()
            with self._lock:
                self._items[result.item_id] = result

        item.status = ProcessStatus.PROCESSING
        future = self._executor.submit(process_crop, item)
        future.add_done_callback(_on_done)
        return item_id

    def get_items(self) -> list[CapturedItem]:
        with self._lock:
            return list(self._items.values())

    def get_item(self, item_id: str) -> CapturedItem | None:
        with self._lock:
            return self._items.get(item_id)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return sum(
                1 for i in self._items.values()
                if i.status in (ProcessStatus.QUEUED, ProcessStatus.PROCESSING)
            )

    @property
    def done_count(self) -> int:
        with self._lock:
            return sum(1 for i in self._items.values() if i.status == ProcessStatus.DONE)

    def shutdown(self):
        self._executor.shutdown(wait=True)
