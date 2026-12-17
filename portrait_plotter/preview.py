"""SVG preview of a plan, in machine millimetres (what the plotter will do)."""
from __future__ import annotations

import numpy as np

from .config import MachineConfig
from .gcode import Layout
from .optimize import Plan


def _path(pts: np.ndarray) -> str:
    return "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in pts)


def render_svg(plan: Plan, layout: Layout, m: MachineConfig, show_travel: bool = True) -> str:
    W, H = m.work_width_mm, m.work_height_mm
    # SVG y points down; machine Y points up -> flip with a transform on the group
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:g} {H:g}" '
           f'preserveAspectRatio="xMidYMid meet">',
           f'<rect x="0" y="0" width="{W:g}" height="{H:g}" fill="#fff" stroke="#999" stroke-width="0.4"/>',
           f'<rect x="{m.margin_mm:g}" y="{m.margin_mm:g}" width="{W - 2 * m.margin_mm:g}" '
           f'height="{H - 2 * m.margin_mm:g}" fill="none" stroke="#bbb" stroke-width="0.3" '
           f'stroke-dasharray="2 2"/>',
           f'<g transform="translate(0 {H:g}) scale(1 -1)" fill="none" stroke-linecap="round" '
           f'stroke-linejoin="round">']
    mm = [layout.to_mm(s) for s in plan.strokes]
    if show_travel and len(mm) > 1:
        colour = "#e0457b" if plan.continuous else "#7aa7d9"
        dash = "" if plan.continuous else ' stroke-dasharray="1 1.2"'
        d = "".join(f"M{a[-1][0]:.2f} {a[-1][1]:.2f}L{b[0][0]:.2f} {b[0][1]:.2f}"
                    for a, b in zip(mm[:-1], mm[1:]))
        out.append(f'<path d="{d}" stroke="{colour}" stroke-width="{max(m.pen_width_mm * 0.5, 0.15):.2f}"'
                   f'{dash} opacity="0.8"/>')
    if mm:
        d = "".join(_path(p) for p in mm)
        out.append(f'<path d="{d}" stroke="#111" stroke-width="{max(m.pen_width_mm, 0.1):.2f}"/>')
    out.append("</g></svg>")
    return "\n".join(out)
