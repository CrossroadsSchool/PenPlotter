"""Settings dataclasses. All of them tolerate unknown/missing keys so saved
configs keep working as fields are added."""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from typing import Any


class _Base:
    @classmethod
    def from_dict(cls, d: dict | None):
        d = d or {}
        names = {f.name: f for f in fields(cls)}
        kw = {}
        for k, v in d.items():
            if k not in names:
                continue
            t = type(getattr(cls(), k))
            try:
                if t is bool:
                    v = bool(v)
                elif t in (int, float):
                    v = t(v)
                elif t is str:
                    v = str(v)
            except (TypeError, ValueError):
                continue
            kw[k] = v
        return cls(**kw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Pen mechanism presets. GRBL 1.1 drives a hobby servo from the spindle PWM
# (M3 S<n>), or a Z axis can be used. Values are placeholders to be tuned.
PEN_PRESETS = {
    "none": dict(pen_up_cmd="", pen_down_cmd="", pen_delay_s=0.0),
    "servo": dict(pen_up_cmd="M3 S300", pen_down_cmd="M3 S600", pen_delay_s=0.3),
    "z": dict(pen_up_cmd="G0 Z3", pen_down_cmd="G1 Z0 F800", pen_delay_s=0.0),
}


@dataclass
class MachineConfig(_Base):
    # Work area / paper (mm). Plotter origin (0,0) = lower-left corner.
    work_width_mm: float = 350.0
    work_height_mm: float = 350.0
    margin_mm: float = 10.0
    scale_pct: float = 100.0       # scale the drawing relative to "fit in area"
    offset_x_mm: float = 0.0
    offset_y_mm: float = 0.0
    pen_width_mm: float = 0.5      # preview width + minimum line pitch
    # Motion
    feed_mm_min: float = 3000.0
    travel_feed_mm_min: float = 6000.0  # only used for time estimates (G0 uses $110)
    # Pen mechanism: none | servo | z
    pen_control: str = "none"
    pen_up_cmd: str = ""
    pen_down_cmd: str = ""
    pen_delay_s: float = 0.0
    header: str = "G21\nG90\nG94"
    footer: str = ""
    return_home: bool = True


@dataclass
class SubjectSettings(_Base):
    face_index: int = 0            # which detected face (sorted by size); -1 = no crop
    crop_aspect: float = 0.8       # crop width / height
    face_width_ratio: float = 0.42 # face width as a fraction of crop width
    face_center_y: float = 0.40    # face centre, fraction from top of crop
    remove_background: bool = True
    face_only: bool = False        # keep the head, drop shoulders/clothing
    jawline: bool = True           # trace the jaw as its own line, in any style
    mask_threshold: float = 0.5
    mask_grow_px: int = 0          # + grow / - shrink the subject mask
    work_px: int = 900             # long side of the working image


@dataclass
class ToneSettings(_Base):
    clahe: float = 2.0             # local contrast (0 = off)
    gamma: float = 1.0
    contrast: float = 1.0
    brightness: float = 0.0        # -100..100
    blur_px: float = 1.0
    invert: bool = False


@dataclass
class OptimizeSettings(_Base):
    simplify_mm: float = 0.15
    min_stroke_mm: float = 1.0
    join_mm: float = 0.6           # merge strokes whose ends are this close
    reorder: bool = True
    max_detour: float = 5.0        # no-lift: skip strokes that cost more than this x their length in connectors (0 = off)
