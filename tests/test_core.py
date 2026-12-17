import re

import cv2
import numpy as np
import pytest

from portrait_plotter import gcode as gc
from portrait_plotter import optimize as opt
from portrait_plotter import styles
from portrait_plotter import subject
from portrait_plotter.config import (MachineConfig, OptimizeSettings, PEN_PRESETS,
                                     SubjectSettings)
from portrait_plotter.styles.hatching import hatch_region
from portrait_plotter.styles.tracing import outline_strokes, trace_skeleton
from portrait_plotter.styles import tsp


def test_trace_skeleton_line_and_loop():
    sk = np.zeros((20, 20), bool)
    sk[5, 2:15] = True                      # horizontal line
    out = trace_skeleton(sk)
    assert len(out) == 1 and len(out[0]) == 13
    ring = np.zeros((30, 30), bool)
    ring[10, 10:20] = ring[19, 10:20] = ring[10:20, 10] = ring[10:20, 19] = True
    loops = trace_skeleton(ring)
    assert len(loops) == 1 and np.allclose(loops[0][0], loops[0][-1])   # closed


def test_outline_ignores_image_border():
    m = np.zeros((60, 60), bool)
    m[20:60, 10:50] = True                  # subject cut off by the bottom edge
    for s in outline_strokes(m):
        assert not np.any(s[:, 1] > 57)     # nothing drawn along the bottom border


def test_hatch_region_covers_only_region():
    reg = np.zeros((100, 100), bool)
    reg[30:70, 30:70] = True
    lines = hatch_region(reg, 45, 4.0)
    assert lines
    pts = np.vstack(lines)
    assert pts.min() >= 28 and pts.max() <= 72


def test_order_strokes_reduces_travel_and_keeps_all():
    rng = np.random.default_rng(0)
    strokes = [np.array([p, p + [3, 0]], np.float32) for p in rng.uniform(0, 100, (60, 2))]
    ordered = opt.order_strokes(strokes, np.array([0, 100.0]))
    assert len(ordered) == len(strokes)

    def travel(ss):
        return sum(np.hypot(*(b[0] - a[-1])) for a, b in zip(ss[:-1], ss[1:]))
    assert travel(ordered) < travel(strokes) * 0.5


def test_tsp_is_a_permutation_and_beats_random():
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 100, (300, 2))
    path = tsp.solve(pts, budget_s=2)
    assert len(path) == 300
    assert {tuple(p) for p in path} == {tuple(p) for p in pts}
    length = np.hypot(*np.diff(path, axis=0).T).sum()
    rand = np.hypot(*np.diff(pts, axis=0).T).sum()
    assert length < rand * 0.2


def _plan(continuous):
    return opt.Plan([np.array([[0, 0], [10, 0], [10, 10]], np.float32),
                     np.array([[20, 20], [30, 20]], np.float32)], continuous)


def _moves(text):
    return [(float(m.group(1)), float(m.group(2))) for m in
            (re.match(r"G[01] X(-?[\d.]+) Y(-?[\d.]+)", ln) for ln in text.splitlines()) if m]


def test_layout_fits_and_flips_y():
    m = MachineConfig(work_width_mm=250, work_height_mm=250, margin_mm=10)
    lay = gc.make_layout(400, 500, m)
    x0, y0, x1, y1 = lay.bounds_mm()
    assert x0 >= 10 - 1e-6 and y0 >= 10 - 1e-6 and x1 <= 240 + 1e-6 and y1 <= 240 + 1e-6
    top = lay.to_mm(np.array([[200, 0.0]]))[0]       # top of image -> highest Y
    bot = lay.to_mm(np.array([[200, 500.0]]))[0]
    assert top[1] > bot[1]
    assert gc.check_bounds(lay, m) == []


def test_scale_option_and_out_of_bounds_warning():
    m = MachineConfig(scale_pct=300)
    lay = gc.make_layout(400, 500, m)
    assert gc.check_bounds(lay, m)                    # warns instead of silently clipping
    m2 = MachineConfig(work_width_mm=1000, work_height_mm=1000, scale_pct=100)
    assert gc.make_layout(400, 500, m2).scale > gc.make_layout(400, 500, MachineConfig()).scale


def test_gcode_continuous_has_no_pen_commands_and_one_rapid():
    m = MachineConfig(pen_control="none")
    text = gc.generate(_plan(True), gc.make_layout(40, 40, m), m)
    assert "M3" not in text and "M5" not in text and "Z" not in text
    assert sum(1 for ln in text.splitlines() if ln.startswith("G0 X") and "X0 Y0" not in ln) == 1
    assert text.rstrip().endswith("M2")


@pytest.mark.parametrize("mode", ["servo", "z"])
def test_gcode_pen_lift_modes(mode):
    m = MachineConfig(pen_control=mode, **PEN_PRESETS[mode])
    text = gc.generate(_plan(False), gc.make_layout(40, 40, m), m)
    lines = text.splitlines()
    assert lines.count(m.pen_down_cmd.splitlines()[0]) == 2     # one per stroke
    # every drawing G1 happens with the pen down: first G1 after a G0 must follow pen-down
    first_g0 = next(i for i, ln in enumerate(lines) if ln.startswith("G0 X"))
    assert lines[first_g0 + 1].startswith(m.pen_down_cmd.splitlines()[0])


def test_gcode_stays_inside_work_area():
    m = MachineConfig()
    lay = gc.make_layout(40, 40, m)
    for x, y in _moves(gc.generate(_plan(True), lay, m)):
        assert 0 <= x <= m.work_width_mm and 0 <= y <= m.work_height_mm


def test_all_styles_return_polylines_on_synthetic_face():
    yy, xx = np.mgrid[0:300, 0:240]
    gray = np.full((300, 240), 255, np.uint8)
    mask = ((xx - 120) / 90) ** 2 + ((yy - 150) / 120) ** 2 < 1
    gray[mask] = 170
    gray[(((xx - 90) ** 2 + (yy - 120) ** 2) < 100)] = 40
    gray[(((xx - 150) ** 2 + (yy - 120) ** 2) < 100)] = 40
    from portrait_plotter.styles.base import Context
    for name in styles.REGISTRY:
        st = styles.get(name)
        polys = st.render(Context(gray, mask, 0.3, 0.5, True), st.defaults())
        assert polys, name
        assert all(p.ndim == 2 and p.shape[1] == 2 and len(p) >= 2 for p in polys), name


def test_style_param_clamping():
    st = styles.get("hatching")
    assert st.resolve({"levels": 99})["levels"] == 4
    assert st.resolve({"levels": "junk"})["levels"] == st.defaults()["levels"]


def test_face_only_keeps_head_and_drops_shoulders():
    rgb = np.full((600, 480, 3), 128, np.uint8)
    s = SubjectSettings(remove_background=False, face_only=True)
    face = (140, 140, 200, 200)
    mask = subject.isolate(rgb, s, faces=[face]).mask
    ys, xs = np.nonzero(mask)
    assert mask[mask.shape[0] * 2 // 5, mask.shape[1] // 2]    # face kept
    assert not mask[-1].any() and not mask[:, 0].any()          # shoulders gone
    assert xs.max() - xs.min() < ys.max() - ys.min()            # upright oval


def test_jawline_follows_a_faint_jaw_edge():
    rgb = np.full((600, 480, 3), 150, np.uint8)
    fx, fy, fw, fh = face = (140, 140, 200, 200)
    centre = (fx + fw // 2, int(fy + 0.45 * fh))
    axes = (int(0.5 * fw), int(0.72 * fh))       # a bit bigger than the prior
    cv2.ellipse(rgb, centre, axes, 0, 0, 360, (165, 165, 165), -1)
    jaw = subject.find_jawline(rgb, face)
    r = np.hypot((jaw[:, 0] - centre[0]) / axes[0], (jaw[:, 1] - centre[1]) / axes[1])
    assert np.abs(r - 1).mean() < 0.04
    assert jaw[:, 1].max() > fy + fh                # reaches under the chin


def test_only_outline_styles_take_the_jawline():
    assert {s["name"] for s in styles.specs() if s["jawline"]} == {"edge_sketch", "contours"}


def test_tsp_repair_keeps_a_permutation_and_never_lengthens():
    from portrait_plotter.styles.tsp import fix_long_edges, nearest_neighbour_tour
    rng = np.random.default_rng(3)
    pts = np.vstack([rng.normal(0, 4, (150, 2)), rng.normal(100, 4, (150, 2)),
                     rng.normal((0, 100), 4, (150, 2))])
    tour = nearest_neighbour_tour(pts)
    fixed = fix_long_edges(pts, list(tour))
    length = lambda t: np.hypot(*np.diff(pts[t], axis=0).T).sum()
    assert sorted(fixed) == list(range(len(pts)))
    assert length(fixed) <= length(tour) + 1e-6


def test_improve_order_keeps_every_stroke_and_never_adds_travel():
    rng = np.random.default_rng(5)
    strokes = []
    for _ in range(60):
        a = rng.uniform(0, 200, 2)
        strokes.append(np.array([a, a + rng.uniform(-15, 15, 2), a + rng.uniform(-30, 30, 2)]))
    origin = np.array([0.0, 200.0])
    greedy = opt.order_strokes(strokes, origin)
    better = opt.improve_order(greedy, origin)

    def gaps(seq):
        pts = [origin] + [p for s in seq for p in (s[0], s[-1])]
        return sum(np.hypot(*(pts[i + 1] - pts[i])) for i in range(0, len(pts) - 1, 2))
    assert len(better) == len(strokes)
    key = lambda s: tuple(sorted(map(tuple, s.round(6).tolist())))
    assert sorted(map(key, better)) == sorted(map(key, strokes))   # same geometry
    assert gaps(better) <= gaps(greedy) + 1e-6


def test_prune_detours_drops_far_specks_only():
    line = np.array([[0.0, 0], [100, 0]])
    near = np.array([[101.0, 2], [103, 2]])        # tiny but right beside the line's end
    far = np.array([[50.0, 300], [52, 300]])       # tiny and far away
    origin = np.array([0.0, 0.0])
    kept = opt.prune_detours([line, near, far], origin, 5.0)
    assert len(kept) == 2 and not any(s[0][1] == 300 for s in kept)
    assert len(opt.prune_detours([line, near, far], origin, 1e6)) == 3
