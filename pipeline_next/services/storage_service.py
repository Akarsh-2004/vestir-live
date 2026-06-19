import os
import cv2
import uuid
import numpy as np
from pathlib import Path
from typing import Tuple, Union
from pipeline_next.config import settings

# Upload guardrails (reject oversized / non-image / empty payloads early).
MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MB
ALLOWED_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif", ".bmp"}


class StorageService:
    def __init__(self):
        self.storage_dir = settings.storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        # Subdirectories for organized storage
        self.uploads_dir = self.storage_dir / "uploads"
        self.crops_dir = self.storage_dir / "crops"
        
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)

    def save_upload(self, file_bytes: bytes, original_filename: str) -> Path:
        """Saves an uploaded raw image to the uploads folder with a unique name.

        Validates payload size and extension, and never trusts the user-supplied
        filename for the on-disk path (a UUID is always used).
        """
        if not file_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Uploaded file is too large ({len(file_bytes)} bytes; "
                f"limit {MAX_UPLOAD_BYTES} bytes)."
            )

        # Extension is sanitized to a known image type; default to .jpg otherwise.
        ext = Path(original_filename or "").suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTENSIONS:
            ext = ".jpg"

        unique_name = f"{uuid.uuid4()}{ext}"
        target_path = self.uploads_dir / unique_name

        from pipeline_next.services.image_privacy import scrub_upload_bytes

        clean_bytes = scrub_upload_bytes(file_bytes)
        # Scrubbed uploads are always JPEG pixels (no EXIF).
        if clean_bytes is not file_bytes and ext not in {".jpg", ".jpeg"}:
            target_path = self.uploads_dir / f"{uuid.uuid4()}.jpg"

        with open(target_path, "wb") as f:
            f.write(clean_bytes)
            
        return target_path

    def save_crop_rgba(self, image_rgba: np.ndarray, item_id: str) -> Path:
        """Saves a 4-channel RGBA numpy image as a transparent PNG crop."""
        from pipeline_next.parsing.garment_cleanup import sanitize_rgba_transparency

        filename = f"{item_id}.png"
        target_path = self.crops_dir / filename

        image_rgba = sanitize_rgba_transparency(image_rgba)
        image_bgra = cv2.cvtColor(image_rgba, cv2.COLOR_RGBA2BGRA)
        cv2.imwrite(str(target_path), image_bgra)
        
        return target_path

    def load_image(self, path: Union[str, Path]) -> np.ndarray:
        """Read an image file. Tries OpenCV first, falls back to PIL for formats OpenCV can't read (e.g. AVIF)."""
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is not None:
            return img
        # Fallback: use PIL for exotic formats (AVIF, WebP, etc.)
        try:
            from PIL import Image

            pil_img = Image.open(str(path)).convert("RGB")
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            raise ValueError(f"Could not load image at path: {path} (OpenCV failed, PIL: {e})")

    def get_relative_path(self, absolute_path: Union[str, Path]) -> str:
        """Map an on-disk path to a web-relative URL (``data/storage/...``).

        On Render ``DATA_DIR=/var/data`` files live under ``/var/data/data/storage/``
        which is outside ``settings.base_dir`` (``/app``). Those must become
        ``data/storage/crops/foo.png`` for the ``/data/storage/*`` static mounts.
        """
        path = Path(absolute_path)
        try:
            rel = path.resolve().relative_to(self.storage_dir.resolve())
            return f"data/storage/{rel.as_posix()}"
        except ValueError:
            pass
        try:
            return path.relative_to(settings.base_dir).as_posix()
        except ValueError:
            pass
        normalized = path.as_posix().replace("\\", "/")
        if "data/storage/" in normalized:
            return normalized[normalized.index("data/storage/") :]
        return normalized

storage_service = StorageService()
