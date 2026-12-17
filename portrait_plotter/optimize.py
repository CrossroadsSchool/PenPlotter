"""Stage 5: clean up and order strokes.

* simplify each polyline, drop tiny strokes
* order strokes greedily (nearest endpoint, flipping direction as needed) so the
  head travels as little as possible
* glue strokes whose ends already (nearly) touch

On a machine without pen lift (`continuous`) the ordering decides where the
unavoidable connector lines go, so the same pass minimises their total length.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import OptimizeSettings


@dataclass
class Plan:
    strokes: list[np.ndarray]     # ordered + oriented polylines, pixel coords
    continuous: bool              # True: pen can't lift; gaps are drawn as connectors


def _length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def simplify(p: np.ndarray, eps_px: float) -> np.ndarray:
    if len(p) < 3 or eps_px <= 0:
        return p
    q = cv2.approxPolyDP(p.reshape(-1, 1, 2).astype(np.float32), eps_px, False)
    return q.reshape(-1, 2)


def order_strokes(strokes: list[np.ndarray], origin: np.ndarray) -> list[np.ndarray]:
    n = len(strokes)
    if n <= 1:
        return strokes
    starts = np.array([s[0] for s in strokes], np.float64)
    ends = np.array([s[-1] for s in strokes], np.float64)
    used = np.zeros(n, bool)
    out = []
    cur = origin.astype(np.float64)
    for _ in range(n):
        ds = np.hypot(*(starts - cur).T)
        de = np.hypot(*(ends - cur).T)
        ds[used] = np.inf
        de[used] = np.inf
        i, j = int(np.argmin(ds)), int(np.argmin(de))
        if ds[i] <= de[j]:
            used[i] = True
            out.append(strokes[i])
            cur = ends[i]
        else:
            used[j] = True
            out.append(strokes[j][::-1])
            cur = starts[j]
    return out


def _d(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.hypot(p[..., 0] - q[..., 0], p[..., 1] - q[..., 1])


def improve_order(strokes: list[np.ndarray], origin: np.ndarray,
                  budget_s: float = 4.0) -> list[np.ndarray]:
    """Shorten the total gap length between consecutive strokes. Starts from the
    greedy order and applies two moves until nothing improves: 2-opt (reverse a
    run of strokes, which also flips each one's direction) and or-opt (move one
    stroke elsewhere, in either direction). Each stroke's own geometry is never
    changed, only where it sits in the sequence and which end comes first."""
    n = len(strokes)
    if n < 3:
        return strokes
    ids = np.arange(n)
    flip = np.zeros(n, bool)
    # index 0 is the machine's start position; strokes occupy 1..n
    A = np.vstack([origin, [s[0] for s in strokes]]).astype(np.float64)
    B = np.vstack([origin, [s[-1] for s in strokes]]).astype(np.float64)
    ids = np.concatenate([[-1], ids])
    flip = np.concatenate([[False], flip])
    t_end = time.time() + budget_s
    eps = 1e-7
    improved = True
    while improved and time.time() < t_end:
        improved = False
        # ---- 2-opt: reverse strokes i..j
        for i in range(1, n + 1):
            j = np.arange(i, n + 1)
            old = _d(B[i - 1], A[i]) + np.where(j < n, _d(B[j], A[np.minimum(j + 1, n)]), 0.0)
            new = _d(B[i - 1], B[j]) + np.where(j < n, _d(A[i], A[np.minimum(j + 1, n)]), 0.0)
            gain = old - new
            k = int(np.argmax(gain))
            if gain[k] > eps:
                jj = i + k
                A[i:jj + 1], B[i:jj + 1] = B[i:jj + 1][::-1].copy(), A[i:jj + 1][::-1].copy()
                ids[i:jj + 1] = ids[i:jj + 1][::-1].copy()
                flip[i:jj + 1] = ~flip[i:jj + 1][::-1]
                improved = True
            if time.time() > t_end:
                break
        # ---- or-opt: move one stroke to its best gap
        for k in range(1, n + 1):
            has_next = k < n
            removal = _d(B[k - 1], A[k])
            if has_next:
                removal += _d(B[k], A[k + 1]) - _d(B[k - 1], A[k + 1])
            Am, Bm = np.delete(A, k, axis=0), np.delete(B, k, axis=0)   # k removed
            m = len(Bm)                       # gaps g = after Bm[g], before Am[g+1]
            nxt = np.minimum(np.arange(m) + 1, m - 1)
            last = np.arange(m) == m - 1
            base = np.where(last, 0.0, _d(Bm, Am[nxt]))
            fwd = _d(Bm, A[k]) + np.where(last, 0.0, _d(B[k], Am[nxt])) - base
            rev = _d(Bm, B[k]) + np.where(last, 0.0, _d(A[k], Am[nxt])) - base
            cost = np.minimum(fwd, rev)
            cost[k - 1] = np.inf              # putting it back where it was
            g = int(np.argmin(cost))
            if removal - cost[g] > eps:
                use_rev = rev[g] < fwd[g]
                a_k, b_k = (B[k].copy(), A[k].copy()) if use_rev else (A[k].copy(), B[k].copy())
                id_k, fl_k = ids[k], flip[k] ^ use_rev
                ids, flip = np.delete(ids, k), np.delete(flip, k)
                A, B = np.insert(Am, g + 1, a_k, axis=0), np.insert(Bm, g + 1, b_k, axis=0)
                ids, flip = np.insert(ids, g + 1, id_k), np.insert(flip, g + 1, fl_k)
                improved = True
            if time.time() > t_end:
                break
    return [strokes[i][::-1] if f else strokes[i] for i, f in zip(ids[1:], flip[1:])]


def prune_detours(strokes: list[np.ndarray], origin: np.ndarray, max_ratio: float,
                  budget_s: float = 1.0) -> list[np.ndarray]:
    """With no pen lift every gap is drawn, so a speck far from everything else
    costs far more ink than it adds. Drop strokes whose detour (extra connector
    length caused by visiting them) exceeds `max_ratio` x their own length,
    re-optimising the order between rounds."""
    for _ in range(4):
        if len(strokes) < 3:
            break
        A = np.array([s[0] for s in strokes], np.float64)
        B = np.array([s[-1] for s in strokes], np.float64)
        prev = np.vstack([origin, B[:-1]])
        detour = _d(prev, A)
        detour[:-1] += _d(B[:-1], A[1:]) - _d(prev[:-1], A[1:])
        length = np.array([_length(s) for s in strokes])
        drop = detour > max_ratio * np.maximum(length, 1e-6)
        if not drop.any() or drop.all():
            break
        strokes = [s for s, dr in zip(strokes, drop) if not dr]
        strokes = improve_order(strokes, origin, budget_s)
    return strokes


def merge_touching(strokes: list[np.ndarray], tol_px: float) -> list[np.ndarray]:
    if not strokes:
        return strokes
    out = [strokes[0]]
    for s in strokes[1:]:
        if np.hypot(*(out[-1][-1] - s[0])) <= tol_px:
            out[-1] = np.vstack([out[-1], s[1:]]) if len(s) > 1 else out[-1]
        else:
            out.append(s)
    return out


def optimize(polys: list[np.ndarray], o: OptimizeSettings, mm_per_px: float,
             continuous: bool) -> Plan:
    eps = o.simplify_mm / mm_per_px
    min_len = o.min_stroke_mm / mm_per_px
    strokes = []
    for p in polys:
        p = simplify(np.asarray(p, np.float32), eps)
        if len(p) >= 2 and _length(p) >= min_len:
            strokes.append(p)
    if not strokes:
        return Plan([], continuous)
    if o.reorder:
        allpts = np.vstack(strokes)
        origin = np.array([0.0, allpts[:, 1].max()])   # plotter home = lower-left
        strokes = improve_order(order_strokes(strokes, origin), origin)
        if continuous and o.max_detour > 0:
            strokes = prune_detours(strokes, origin, o.max_detour)
    strokes = merge_touching(strokes, max(o.join_mm / mm_per_px, 1e-6))
    return Plan(strokes, continuous)


def plan_stats(plan: Plan, mm_per_px: float, feed: float, travel_feed: float,
               lift_delay_s: float = 0.0) -> dict:
    draw = sum(_length(s) for s in plan.strokes) * mm_per_px
    gaps = 0.0
    for a, b in zip(plan.strokes[:-1], plan.strokes[1:]):
        gaps += float(np.hypot(*(b[0] - a[-1]))) * mm_per_px
    if plan.continuous:
        secs = (draw + gaps) / max(feed, 1) * 60
        lifts = 0
    else:
        lifts = len(plan.strokes)
        secs = draw / max(feed, 1) * 60 + gaps / max(travel_feed, 1) * 60 + lifts * 2 * lift_delay_s
    return dict(strokes=len(plan.strokes), draw_mm=round(draw, 1),
                connector_mm=round(gaps, 1) if plan.continuous else 0.0,
                travel_mm=0.0 if plan.continuous else round(gaps, 1),
                pen_lifts=lifts, est_seconds=round(secs),
                points=int(sum(len(s) for s in plan.strokes)))
