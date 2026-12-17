from __future__ import annotations

import cv2
import numpy as np

from .base import Context, Param, Style, register

_ANGLES = [45.0, 135.0, 0.0, 90.0]


def hatch_region(region: np.ndarray, angle_deg: float, pitch_px: float,
                 min_len_px: float = 2.0) -> list[np.ndarray]:
    """Parallel lines at `angle_deg` clipped to a boolean region."""
    h, w = region.shape
    diag = int(np.ceil(np.hypot(h, w)))
    cx, cy = w / 2.0, h / 2.0
    # rotate region into a canvas where hatch lines are horizontal
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    M[0, 2] += diag / 2 - cx
    M[1, 2] += diag / 2 - cy
    rot = cv2.warpAffine(region.astype(np.uint8), M, (diag, diag), flags=cv2.INTER_NEAREST)
    Minv = cv2.invertAffineTransform(M)
    out = []
    ys = np.arange(diag / 2 - diag / 2, diag, pitch_px)
    for yf in ys:
        y = int(round(yf))
        if y >= diag:
            break
        row = rot[y]
        if not row.any():
            continue
        d = np.diff(np.concatenate(([0], row, [0])).astype(np.int8))
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
        for a, b in zip(starts, ends):
            if b - a < min_len_px:
                continue
            pts = np.array([[a, y], [b, y]], np.float32)
            out.append((pts @ Minv[:, :2].T + Minv[:, 2]).astype(np.float32))
    return out


class Hatching(Style):
    name = "hatching"
    label = "Hatching / cross-hatching"
    description = ("Parallel pen lines whose number of layers follows the darkness of the "
                   "image - light areas get one pass, dark areas get cross-hatched. "
                   "On a machine without pen lift the lines are joined into a zigzag.")
    params = [
        Param("spacing_mm", "Line spacing (mm)", "float", 1.2, 0.2, 6.0, 0.1,
              help="Never goes below the pen width."),
        Param("levels", "Tone layers", "int", 3, 1, 4, 1),
        Param("angle", "Base angle (°)", "float", 45.0, 0.0, 180.0, 5.0),
        Param("bias", "Darkness bias", "float", 0.0, -0.4, 0.4, 0.02,
              help="Positive = more hatching overall."),
        Param("smooth", "Smooth tone (px)", "float", 3.0, 0.0, 12.0, 0.5),
    ]

    def render(self, ctx: Context, p: dict):
        dark = 1.0 - ctx.gray.astype(np.float32) / 255.0
        if p["smooth"] > 0:
            dark = cv2.GaussianBlur(dark, (0, 0), p["smooth"])
        dark = np.clip(dark + p["bias"], 0, 1)
        L = p["levels"]
        pitch = max(p["spacing_mm"], ctx.pen_width_mm) / ctx.mm_per_px
        out = []
        for k in range(L):
            thr = (k + 0.6) / (L + 0.6) * 0.85
            region = (dark > thr) & ctx.mask
            if k > 0:  # tidy up the regions of the denser layers
                region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN,
                                          np.ones((3, 3), np.uint8)).astype(bool)
            ang = p["angle"] + (_ANGLES[k % 4] - 45.0)
            out += hatch_region(region, ang, pitch, min_len_px=max(2.0, pitch * 0.8))
        return out


register(Hatching())
