from __future__ import annotations

import cv2
import numpy as np
from skimage import measure

from .base import Context, Param, Style, register
from .tracing import outline_strokes


class Contours(Style):
    name = "contours"
    label = "Contour map"
    jawline = True
    description = ("Iso-tone contour lines, like a topographic map of the face. "
                   "Closed loops draw well on a machine with no pen lift.")
    params = [
        Param("levels", "Contour levels", "int", 5, 2, 12, 1),
        Param("smooth", "Smoothing (px)", "float", 4.0, 0.0, 15.0, 0.5),
        Param("min_len_mm", "Drop loops shorter than (mm)", "float", 4.0, 0.0, 40.0, 0.5),
        Param("outline", "Draw subject outline", "bool", True),
    ]

    def render(self, ctx: Context, p: dict):
        g = ctx.gray.astype(np.float32) / 255.0
        if p["smooth"] > 0:
            g = cv2.GaussianBlur(g, (0, 0), p["smooth"])
        g = np.where(ctx.mask, g, 1.0)
        # edge-pad so contours run off the image instead of closing along its border
        gp = np.pad(g, 1, mode="edge")
        out = []
        lo = max(float(g[ctx.mask].min()) if ctx.mask.any() else 0.0, 0.0)
        for lvl in np.linspace(lo + 0.05, 0.92, p["levels"]):
            for c in measure.find_contours(gp, lvl):
                pts = c[:, ::-1] - 1.0   # (row,col)->(x,y), undo pad
                length = np.sum(np.hypot(*np.diff(pts, axis=0).T)) * ctx.mm_per_px
                if length >= p["min_len_mm"]:
                    out.append(pts.astype(np.float32))
        if p["outline"] and not ctx.mask.all():
            out += outline_strokes(ctx.mask)
        return out


register(Contours())
