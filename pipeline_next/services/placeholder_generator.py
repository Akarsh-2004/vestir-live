import io

import cv2
import numpy as np


def generate_placeholder(color: str = "cccccc", size: int = 512) -> bytes:
    """Generate a solid-color placeholder garment image as PNG bytes.

    ``color`` is an RRGGBB hex string (e.g. ``"ff0000"`` for red).
    """
    img = np.zeros((size, size, 4), dtype=np.uint8)
    r = int(color[0:2], 16)
    g = int(color[2:4], 16)
    b = int(color[4:6], 16)
    # OpenCV uses BGR
    img[:, :] = [b, g, r, 255]

    # Centered garment silhouette (~35-45% of canvas) so composer crop checks pass.
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.rectangle(
        mask,
        (int(size * 0.22), int(size * 0.18)),
        (int(size * 0.78), int(size * 0.82)),
        255,
        -1,
    )
    img[:, :, 3] = mask

    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()
