"""Small TSP solver (nearest-neighbour + neighbour-list 2-opt), numpy/scipy only
so it stays usable on a Raspberry Pi."""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial import cKDTree


def nearest_neighbour_tour(pts: np.ndarray) -> list[int]:
    n = len(pts)
    tree = cKDTree(pts)
    k = min(12, n)
    _, nbr = tree.query(pts, k=k)
    nbr = nbr.reshape(n, -1)
    visited = np.zeros(n, bool)
    cur = int(np.argmin(pts[:, 0] + pts[:, 1]))
    tour = [cur]
    visited[cur] = True
    for _ in range(n - 1):
        nxt = -1
        for c in nbr[cur]:
            if not visited[c]:
                nxt = int(c)
                break
        if nxt < 0:  # all near neighbours used: brute force over the rest
            idx = np.nonzero(~visited)[0]
            d = np.hypot(pts[idx, 0] - pts[cur, 0], pts[idx, 1] - pts[cur, 1])
            nxt = int(idx[int(np.argmin(d))])
        visited[nxt] = True
        tour.append(nxt)
        cur = nxt
    return tour


def two_opt(pts: np.ndarray, tour: list[int], budget_s: float = 6.0, k: int = 8) -> list[int]:
    n = len(tour)
    if n < 8:
        return tour
    xs, ys = pts[:, 0].tolist(), pts[:, 1].tolist()
    _, nbr = cKDTree(pts).query(pts, k=min(k + 1, n))
    nbr = nbr[:, 1:].tolist()
    pos = [0] * n
    for i, c in enumerate(tour):
        pos[c] = i

    def d(a, b):
        return math.hypot(xs[a] - xs[b], ys[a] - ys[b])

    t_end = time.time() + budget_s
    improved = True
    while improved and time.time() < t_end:
        improved = False
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            dab = d(a, b)
            for c in nbr[a]:
                dac = d(a, c)
                if dac >= dab:
                    break
                j = pos[c]
                if j >= n - 1 or c == b or c == a:
                    continue
                e = tour[j + 1]
                if e == a:
                    continue
                if dac + d(b, e) - dab - d(c, e) < -1e-9:
                    lo, hi = (i + 1, j) if j > i else (j + 1, i)
                    seg = tour[lo:hi + 1]
                    seg.reverse()
                    tour[lo:hi + 1] = seg
                    for idx in range(lo, hi + 1):
                        pos[tour[idx]] = idx
                    improved = True
                    a, b = tour[i], tour[i + 1]
                    dab = d(a, b)
            if time.time() > t_end:
                break
        # same move seen from the other side: join a to a neighbour c, replacing
        # a's *incoming* edge. Without this, long edges left by the greedy start
        # (cluster to cluster jumps) are never repaired.
        for i in range(1, n):
            a, p = tour[i], tour[i - 1]
            dpa = d(p, a)
            for c in nbr[a]:
                dac = d(a, c)
                if dac >= dpa:
                    break
                j = pos[c]
                if j <= 0 or c == p or c == a:
                    continue
                q = tour[j - 1]
                if q == a:
                    continue
                if dac + d(p, q) - dpa - d(q, c) < -1e-9:
                    lo, hi = (i, j - 1) if j > i else (j, i - 1)
                    seg = tour[lo:hi + 1]
                    seg.reverse()
                    tour[lo:hi + 1] = seg
                    for idx in range(lo, hi + 1):
                        pos[tour[idx]] = idx
                    improved = True
                    a, p = tour[i], tour[i - 1]
                    dpa = d(p, a)
            if time.time() > t_end:
                break
    return tour


def fix_long_edges(pts: np.ndarray, tour: list[int], rounds: int = 200, top: int = 12) -> list[int]:
    """Neighbour-list 2-opt can't repair a long edge that joins two distant
    clusters (the partner edge isn't in anyone's neighbour list). For the longest
    edges, try *every* other edge as the 2-opt partner (vectorised) and apply the
    best improving move."""
    t = np.array(tour)
    n = len(t)
    for _ in range(rounds):
        p = pts[t]
        el = np.hypot(*np.diff(p, axis=0).T)            # edge i = t[i] -> t[i+1]
        moved = False
        for i in np.argsort(el)[::-1][:top]:
            a, b = p[i], p[i + 1]
            j = np.arange(n - 1)
            c, e = p[j], p[j + 1]
            gain = (el[i] + el[j] - np.hypot(*(a - c).T) - np.hypot(*(b - e).T))
            gain[np.abs(j - i) < 2] = -1
            k = int(np.argmax(gain))
            if gain[k] > 1e-6:
                lo, hi = (i + 1, k) if k > i else (k + 1, i)
                t[lo:hi + 1] = t[lo:hi + 1][::-1].copy()
                moved = True
                break
        if not moved:
            break
    return t.tolist()


def solve(pts: np.ndarray, budget_s: float = 6.0) -> np.ndarray:
    """Return an open path through pts (the longest edge of the tour is cut)."""
    if len(pts) < 3:
        return pts
    tour = two_opt(pts, nearest_neighbour_tour(pts), budget_s)
    tour = two_opt(pts, fix_long_edges(pts, tour), budget_s)
    p = pts[tour]
    # open the cycle at its longest edge
    closed = np.vstack([p, p[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    cut = int(np.argmax(seg))
    return np.roll(p, -(cut + 1), axis=0)
