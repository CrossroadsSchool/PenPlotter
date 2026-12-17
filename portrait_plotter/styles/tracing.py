"""Helpers: turn thin binary masks into polylines."""
from __future__ import annotations

import numpy as np

_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(sk: np.ndarray, min_pixels: int = 3) -> list[np.ndarray]:
    """Cover a 1-px skeleton with polylines (x,y). Walks from endpoints first,
    always continuing in the straightest direction; branches become new strokes
    that start next to the pixel they split from."""
    ys, xs = np.nonzero(sk)
    if len(ys) == 0:
        return []
    pix = set(zip(ys.tolist(), xs.tolist()))
    nb = {p: [(p[0] + dy, p[1] + dx) for dy, dx in _N8 if (p[0] + dy, p[1] + dx) in pix]
          for p in pix}
    visited: set = set()
    strokes: list[list] = []

    def walk(start, first_dir=None):
        path = [start]
        visited.add(start)
        cur = start
        last = first_dir
        while True:
            cands = [q for q in nb[cur] if q not in visited]
            if not cands:
                break
            if last is None or len(path) < 2:
                nxt = cands[0]
            else:
                # direction over the last few pixels, pick the straightest candidate
                ref = path[max(0, len(path) - 4)]
                d0 = np.array([cur[0] - ref[0], cur[1] - ref[1]], float)
                n0 = np.linalg.norm(d0) or 1.0

                def score(q):
                    d = np.array([q[0] - cur[0], q[1] - cur[1]], float)
                    return (d @ d0) / (np.linalg.norm(d) * n0)
                nxt = max(cands, key=score)
            visited.add(nxt)
            path.append(nxt)
            last = (nxt[0] - cur[0], nxt[1] - cur[1])
            cur = nxt
        return path

    # endpoints first, then whatever is left (loops, leftovers)
    order = sorted(pix, key=lambda p: (len(nb[p]) > 1, p))
    for p in order:
        if p in visited:
            continue
        a = walk(p)
        if len(a) > 3 and a[0] in nb[a[-1]]:   # closed loop: close it
            a.append(a[0])
        strokes.append(a)

    out = []
    for path in strokes:
        if len(path) >= min_pixels:
            arr = np.array([(x, y) for y, x in path], np.float32)
            out.append(arr)
    return out


def outline_strokes(mask: np.ndarray, border: int = 2, min_pts: int = 20) -> list[np.ndarray]:
    """Silhouette of the subject mask. Parts that merely run along the image
    border (where the crop cut the subject off) are not drawn."""
    import cv2
    h, w = mask.shape
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        c = c[:, 0, :].astype(np.float32)
        on_edge = ((c[:, 0] < border) | (c[:, 0] > w - 1 - border) |
                   (c[:, 1] < border) | (c[:, 1] > h - 1 - border))
        if not on_edge.any():
            out.append(np.vstack([c, c[:1]]))
            continue
        # rotate so the contour starts on an edge point, then split into free runs
        start = int(np.argmax(on_edge))
        c, on_edge = np.roll(c, -start, axis=0), np.roll(on_edge, -start)
        run = []
        for pt, e in zip(c, on_edge):
            if e:
                if len(run) >= min_pts:
                    out.append(np.array(run, np.float32))
                run = []
            else:
                run.append(pt)
        if len(run) >= min_pts:
            out.append(np.array(run, np.float32))
    return out
