from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .base import Context, Param, Style, register
from .tracing import outline_strokes, trace_skeleton


class EdgeSketch(Style):
    name = "edge_sketch"
    label = "Edge sketch"
    jawline = True
    description = ("Line drawing of the dark features (eyes, brows, lips, hair, shadows) "
                   "using a difference-of-Gaussians edge filter, thinned to single lines.")
    params = [
        Param("detail", "Detail (fine ← → coarse)", "float", 1.4, 0.6, 5.0, 0.1,
              help="Blur scale of the edge filter. Small = lots of fine lines."),
        Param("threshold", "Line threshold", "float", 0.012, 0.002, 0.1, 0.002,
              help="Higher = fewer, stronger lines."),
        Param("min_blob_mm", "Drop specks smaller than (mm)", "float", 2.0, 0.0, 20.0, 0.5),
        Param("outline", "Draw subject outline", "bool", True,
              help="Trace the silhouette where the background was removed."),
    ]

    def render(self, ctx: Context, p: dict):
        g = ctx.gray.astype(np.float32) / 255.0
        s = p["detail"]
        dog = cv2.GaussianBlur(g, (0, 0), s) - cv2.GaussianBlur(g, (0, 0), s * 1.6)
        lines = (dog < -p["threshold"] * (s / 1.6) ** 0.5).astype(np.uint8)
        lines[~ctx.mask] = 0
        # drop specks
        min_area = (p["min_blob_mm"] / ctx.mm_per_px) ** 2
        n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(min_area, 4)
        lines = keep[lab].astype(np.uint8)
        strokes = trace_skeleton(skeletonize(lines.astype(bool)))
        if p["outline"] and not ctx.mask.all():
            strokes += outline_strokes(ctx.mask)
        return strokes


register(EdgeSketch())
