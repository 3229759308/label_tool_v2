"""Unicode/Chinese-path-safe image reading across Windows 10/11 and Linux."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image_bgr(path: str | Path) -> np.ndarray:
    """Read an HxWx3 BGR uint8 image safely even when path contains CJK characters or spaces."""
    file_path = Path(path)
    raw = np.fromfile(str(file_path), dtype=np.uint8)
    if raw.size == 0:
        raise RuntimeError(f"Failed to read image bytes (empty or unreadable): {file_path}")
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise RuntimeError(f"Failed to decode BGR image: {file_path}")
    return img


def read_image_size(path: str | Path) -> tuple[int, int]:
    """Return (width, height) of an image safely across Unicode paths."""
    img = read_image_bgr(path)
    h, w = img.shape[:2]
    return int(w), int(h)
