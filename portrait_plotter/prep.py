"""Stage 3: tone preparation -> grayscale image where 255 = bare paper."""
from __future__ import annotations

import cv2
import numpy as np

from .config import ToneSettings


def prepare(rgb: np.ndarray, mask: np.ndarray, t: ToneSettings) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if t.clahe > 0:
        gray = cv2.createCLAHE(clipLimit=float(t.clahe), tileGridSize=(8, 8)).apply(gray)
    g = gray.astype(np.float32) / 255.0
    g = np.power(np.clip(g, 0, 1), max(t.gamma, 0.05))
    g = (g - 0.5) * t.contrast + 0.5 + t.brightness / 100.0
    g = np.clip(g, 0, 1)
    if t.blur_px > 0:
        g = cv2.GaussianBlur(g, (0, 0), t.blur_px)
    if t.invert:
        g = 1.0 - g
    out = (g * 255).astype(np.uint8)
    out[~mask] = 255   # background = blank paper
    return out
