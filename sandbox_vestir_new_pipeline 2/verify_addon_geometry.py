"""Verify addon part geometry post-processing."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_next.vestir_addon.part_geometry import (
    correct_label_by_geometry,
    deduplicate_parts,
    is_valid_part,
    postprocess_parse_parts,
)
from pipeline_next.vestir_addon.taxonomy import _classify_preview


def _assert(name: str, cond: bool) -> None:
    if not cond:
        raise AssertionError(name)


def run() -> None:
    person = [100, 50, 300, 450]  # xyxy

    low_top = {
        "label": "top_garment",
        "bbox": [140, 280, 120, 140],
        "confidence": 0.9,
        "pixel_area": 12000,
        "ingest": True,
    }
    corrected = correct_label_by_geometry(dict(low_top), person)
    _assert("low top relabeled", corrected["label"] == "bottom_garment")
    _assert(
        "low top reason",
        "lower-body" in corrected.get("label_correction_reason", "")
        or "too low" in corrected.get("label_correction_reason", ""),
    )

    tiny = {
        "label": "top_garment",
        "bbox": [150, 60, 20, 20],
        "confidence": 0.8,
        "pixel_area": 200,
        "ingest": True,
    }
    _assert("tiny part rejected", not is_valid_part(tiny, person))

    a = {
        "label": "top_garment",
        "bbox": [130, 250, 140, 150],
        "confidence": 0.92,
        "pixel_area": 15000,
        "ingest": True,
    }
    b = {
        "label": "bottom_garment",
        "bbox": [135, 255, 130, 140],
        "confidence": 0.88,
        "label_evidence": {"top_label": "pants", "top_share": 1.0},
        "pixel_area": 14500,
        "ingest": True,
    }
    deduped = deduplicate_parts([a, b])
    _assert("dedup keeps one", len(deduped) == 1)
    _assert("dedup prefers bottom evidence", deduped[0]["label"] == "bottom_garment")

    pipeline = postprocess_parse_parts([low_top, tiny, a, b], person)
    _assert("pipeline drops tiny", len(pipeline) == 1)
    _assert("pipeline single bottom", pipeline[0]["label"] == "bottom_garment")

    ev_top = {
        "label": "top_garment",
        "bbox": [140, 200, 100, 80],
        "confidence": 0.91,
        "pixel_area": 8000,
        "label_evidence": {"top_label": "pants", "top_share": 0.82},
        "ingest": True,
    }
    ev_corrected = correct_label_by_geometry(dict(ev_top), person)
    _assert("segformer evidence relabel", ev_corrected["label"] == "bottom_garment")
    _assert("segformer evidence reason", "SegFormer" in ev_corrected.get("label_correction_reason", ""))

    wide_upper_top = {
        "label": "top_garment",
        "bbox": [130, 120, 160, 90],
        "confidence": 0.88,
        "pixel_area": 10000,
        "ingest": True,
    }
    wide_upper_corrected = correct_label_by_geometry(dict(wide_upper_top), person)
    _assert("wide upper top stays top", wide_upper_corrected["label"] == "top_garment")

    wide_low_top = {
        "label": "top_garment",
        "bbox": [130, 260, 160, 90],
        "confidence": 0.88,
        "pixel_area": 10000,
        "ingest": True,
    }
    wide_low_corrected = correct_label_by_geometry(dict(wide_low_top), person)
    _assert("wide low top relabeled", wide_low_corrected["label"] == "bottom_garment")

    long_shirt = {
        "label": "top_garment",
        "bbox": [140, 210, 110, 112],
        "confidence": 0.9,
        "pixel_area": 11000,
        "label_evidence": {"top_label": "shirt", "top_share": 0.78},
        "ingest": True,
    }
    px, py, pw, ph = 100, 50, 200, 400
    cx, cy, cw, ch = 140, 210, 110, 112
    rel_y = (cy + ch / 2.0 - py) / ph
    aspect = ch / cw
    _assert("long shirt fixture rel_y", 0.5 < rel_y < 0.58)
    _assert("long shirt fixture aspect", aspect > 1.0)
    shirt_corrected = correct_label_by_geometry(dict(long_shirt), person)
    _assert("long shirt stays top", shirt_corrected["label"] == "top_garment")

    jeans_in_top_slot = {
        "label": "top_garment",
        "bbox": [150, 280, 80, 200],
        "confidence": 0.9,
        "pixel_area": 12000,
        "label_evidence": {"top_label": "upper-clothes", "top_share": 0.88},
        "ingest": True,
    }
    jeans_corrected = correct_label_by_geometry(dict(jeans_in_top_slot), person)
    _assert("jeans in top slot relabeled", jeans_corrected["label"] == "bottom_garment")

    wide_jacket = {
        "label": "top_garment",
        "bbox": [140, 254, 160, 80],
        "confidence": 0.9,
        "pixel_area": 10000,
        "label_evidence": {"top_label": "upper-clothes", "top_share": 0.85},
        "ingest": True,
    }
    jacket_corrected = correct_label_by_geometry(dict(wide_jacket), person)
    _assert("wide jacket stays top", jacket_corrected["label"] == "top_garment")
    _assert(
        "jeans relabel reason",
        "lower-body silhouette" in jeans_corrected.get("label_correction_reason", ""),
    )

    guarded = _classify_preview(
        "top_garment",
        tags=["black", "textured"],
        aspect_ratio=1.2,
        parse_confidence=0.9,
        pixel_area=10000,
        label_correction_reason="geometry: crop center too low for top",
    )
    _assert("corrected top blocked", guarded.get("is_uncertain"))
    _assert("corrected top no sweater", guarded.get("subtype") is None)

    print("verify_addon_geometry: OK")


if __name__ == "__main__":
    run()
