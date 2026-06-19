"""Verify addon crop payload embed/load round-trip."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipeline_next.config import settings
from pipeline_next.vestir_addon.crop_payload import (
    CROP_B64_KEY,
    embed_crop_payloads,
    load_part_crop_rgba,
)


def main() -> None:
    rgba = np.zeros((32, 24, 4), dtype=np.uint8)
    rgba[:, :, :3] = 180
    rgba[:, :, 3] = 255

    with tempfile.TemporaryDirectory() as tmp:
        crops_dir = Path(tmp) / "crops"
        crops_dir.mkdir()
        crop_path = crops_dir / "test_part.png"
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        cv2.imwrite(str(crop_path), bgra)

        old_storage = settings.storage_dir
        settings.storage_dir = Path(tmp)
        try:
            rel = f"data/storage/crops/{crop_path.name}"
            part = {"rgba_crop_path": rel, "label": "top_garment"}
            embed_crop_payloads([part])
            assert CROP_B64_KEY in part, "embed should attach base64 payload"

            loaded = load_part_crop_rgba(part)
            assert loaded is not None, "load should decode embedded bytes"
            assert loaded.shape == rgba.shape, "shape must match source crop"

            part_disk_only = {"rgba_crop_path": rel, "label": "bottom_garment"}
            loaded_disk = load_part_crop_rgba(part_disk_only)
            assert loaded_disk is not None, "load should fall back to disk path"
        finally:
            settings.storage_dir = old_storage

    print("verify_addon_crop_payload: OK")


if __name__ == "__main__":
    main()
