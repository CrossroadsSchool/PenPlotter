"""Layout (image pixels -> machine mm) and GRBL G-code generation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MachineConfig
from .optimize import Plan


@dataclass
class Layout:
    scale: float            # mm per image pixel
    cx: float               # machine X of the image centre
    cy: float               # machine Y of the image centre
    img_w: int
    img_h: int

    def to_mm(self, pts: np.ndarray) -> np.ndarray:
        out = np.empty_like(pts, dtype=np.float64)
        out[:, 0] = self.cx + (pts[:, 0] - self.img_w / 2) * self.scale
        out[:, 1] = self.cy + (self.img_h / 2 - pts[:, 1]) * self.scale   # flip Y
        return out

    def bounds_mm(self):
        w, h = self.img_w * self.scale, self.img_h * self.scale
        return (self.cx - w / 2, self.cy - h / 2, self.cx + w / 2, self.cy + h / 2)


def make_layout(img_w: int, img_h: int, m: MachineConfig) -> Layout:
    box_w = max(1.0, m.work_width_mm - 2 * m.margin_mm)
    box_h = max(1.0, m.work_height_mm - 2 * m.margin_mm)
    s = min(box_w / img_w, box_h / img_h) * m.scale_pct / 100.0
    return Layout(s, m.work_width_mm / 2 + m.offset_x_mm,
                  m.work_height_mm / 2 + m.offset_y_mm, img_w, img_h)


def check_bounds(layout: Layout, m: MachineConfig) -> list[str]:
    x0, y0, x1, y1 = layout.bounds_mm()
    if x0 < -1e-6 or y0 < -1e-6 or x1 > m.work_width_mm + 1e-6 or y1 > m.work_height_mm + 1e-6:
        return [f"Drawing ({x1 - x0:.0f}x{y1 - y0:.0f} mm at X{x0:.0f}..{x1:.0f}, "
                f"Y{y0:.0f}..{y1:.0f}) extends outside the {m.work_width_mm:.0f}x"
                f"{m.work_height_mm:.0f} mm work area."]
    return []


def _f(v: float) -> str:
    t = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if t in ("", "-0") else t


def generate(plan: Plan, layout: Layout, m: MachineConfig, label: str = "") -> str:
    lines: list[str] = ["; portrait-plotter"]
    if label:
        lines.append(f"; {label}")
    lines.append(f"; work area {m.work_width_mm:g} x {m.work_height_mm:g} mm, "
                 f"origin lower-left (set work zero there before running)")
    lines += [ln.strip() for ln in m.header.splitlines() if ln.strip()]

    lift = (not plan.continuous) and m.pen_control != "none"

    def pen(cmd: str, up: bool):
        if cmd.strip():
            lines.extend(ln.strip() for ln in cmd.splitlines() if ln.strip())
        if m.pen_delay_s > 0:
            lines.append(f"G4 P{_f(m.pen_delay_s)}")

    if lift:
        pen(m.pen_up_cmd, True)

    first_feed = True
    for k, s in enumerate(plan.strokes):
        pts = layout.to_mm(s)
        x, y = pts[0]
        if plan.continuous and k > 0:
            # no pen lift: the gap to the next stroke is drawn
            lines.append(f"G1 X{_f(x)} Y{_f(y)}")
        else:
            lines.append(f"G0 X{_f(x)} Y{_f(y)}")
        if lift:
            pen(m.pen_down_cmd, False)
        for (x, y) in pts[1:]:
            if first_feed:
                lines.append(f"G1 X{_f(x)} Y{_f(y)} F{_f(m.feed_mm_min)}")
                first_feed = False
            else:
                lines.append(f"G1 X{_f(x)} Y{_f(y)}")
        if lift:
            pen(m.pen_up_cmd, True)
    if m.pen_control != "none" and not plan.continuous and not plan.strokes:
        pen(m.pen_up_cmd, True)
    if m.return_home:
        lines.append("G0 X0 Y0")
    lines += [ln.strip() for ln in m.footer.splitlines() if ln.strip()]
    lines.append("M2")
    return "\n".join(lines) + "\n"
