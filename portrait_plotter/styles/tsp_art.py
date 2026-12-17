from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .base import Context, Param, Style, register
from . import tsp


def weighted_stipple(density: np.ndarray, n_points: int, iters: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Density-weighted Lloyd relaxation. Returns (n,2) points in density coords."""
    h, w = density.shape
    flat = density.ravel().astype(np.float64)
    if flat.sum() <= 0:
        return np.zeros((0, 2))
    idx = rng.choice(flat.size, size=n_points, p=flat / flat.sum())
    pts = np.stack([idx % w, idx // w], 1).astype(np.float64)
    pts += rng.uniform(-0.5, 0.5, pts.shape)
    gy, gx = np.mgrid[0:h, 0:w]
    sel = flat > 1e-4
    px = np.stack([gx.ravel()[sel], gy.ravel()[sel]], 1).astype(np.float64)
    wt = flat[sel]
    for _ in range(iters):
        _, owner = cKDTree(pts).query(px)
        m = np.bincount(owner, weights=wt, minlength=n_points)
        cx = np.bincount(owner, weights=wt * px[:, 0], minlength=n_points)
        cy = np.bincount(owner, weights=wt * px[:, 1], minlength=n_points)
        ok = m > 0
        pts[ok, 0], pts[ok, 1] = cx[ok] / m[ok], cy[ok] / m[ok]
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts


def feature_points(gray: np.ndarray, mask: np.ndarray, detail: float, threshold: float,
                   spacing_px: float) -> np.ndarray:
    """Points spaced along the dark line features (eyes, brows, mouth, nostrils).
    A point cloud alone only conveys tone; points *on* the features make the
    single line follow them, which is what makes a face readable."""
    g = gray.astype(np.float32) / 255.0
    dog = cv2.GaussianBlur(g, (0, 0), detail) - cv2.GaussianBlur(g, (0, 0), detail * 1.6)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    lines = ((dog < -threshold) & inner).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 12
    ys, xs = np.nonzero(skeletonize(keep[lab]))
    if len(xs) == 0:
        return np.zeros((0, 2))
    cell = max(1, int(round(spacing_px)))
    _, first = np.unique((ys // cell) * 100000 + (xs // cell), return_index=True)
    return np.stack([xs[first], ys[first]], 1).astype(np.float64)


def tone_density(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Darkness 0..1, stretched so the subject uses the whole range (a pale face
    would otherwise get almost no points)."""
    dark = 1.0 - gray.astype(np.float32) / 255.0
    if mask.any():
        lo, hi = np.percentile(dark[mask], (3, 97))
        dark = np.clip((dark - lo) / max(hi - lo, 1e-3), 0, 1)
    return np.where(mask, dark, 0.0)


class TspArt(Style):
    name = "tsp_art"
    label = "Single-line TSP art"
    description = ("One unbroken line wandering through thousands of points that are "
                   "denser where the image is dark. Ideal for machines with no pen lift "
                   "(or a ball in sand).")
    params = [
        Param("points", "Number of points", "int", 3000, 300, 12000, 100,
              help="More points = more detail, longer plot."),
        Param("gamma", "Contrast of density", "float", 2.0, 0.5, 3.0, 0.1,
              help="Higher = fewer points in light areas, so features stand out."),
        Param("features", "Follow facial features", "bool", True,
              help="Adds points along eyes, brows, mouth etc. so the line traces them."),
        Param("feature_threshold", "Feature threshold", "float", 0.012, 0.004, 0.05, 0.002,
              help="Higher = only the strongest features."),
        Param("feature_spacing_mm", "Feature point spacing (mm)", "float", 1.5, 0.6, 4.0, 0.1,
              help="Smaller = the line hugs the features more closely."),
        Param("relax", "Relaxation passes", "int", 10, 0, 40, 1,
              help="Evens out the point spacing."),
        Param("seed", "Random seed", "int", 1, 0, 9999, 1),
        Param("budget_s", "Optimise time limit (s)", "float", 6.0, 0.5, 60.0, 0.5),
    ]

    def render(self, ctx: Context, p: dict):
        # work on a reduced density map: fast and plenty for stippling
        h, w = ctx.gray.shape
        s = min(1.0, 360.0 / max(h, w))
        dark = tone_density(ctx.gray, ctx.mask)
        small = cv2.resize(dark, (max(2, int(w * s)), max(2, int(h * s))), interpolation=cv2.INTER_AREA)
        dens = np.power(np.clip(small, 0, 1), p["gamma"])
        rng = np.random.default_rng(p["seed"])
        pts = weighted_stipple(dens, p["points"], p["relax"], rng) / s
        if p["features"]:
            feat = feature_points(ctx.gray, ctx.mask, 1.4, p["feature_threshold"],
                                  p["feature_spacing_mm"] / ctx.mm_per_px)
            pts = np.vstack([pts.reshape(-1, 2), feat])
        if len(pts) < 3:
            return []
        path = tsp.solve(pts, p["budget_s"])
        return [path.astype(np.float32)]


register(TspArt())
