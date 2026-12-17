"""Style plug-in interface.

A style turns the prepared tone image into polylines (pixel coordinates,
y down). Parameters are declared so the GUI can build its controls
automatically - to add a style, drop a module in this package, subclass
`Style` and call `register()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable

import numpy as np


@dataclass
class Param:
    key: str
    label: str
    type: str                 # float | int | bool | choice
    default: object
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list | None = None
    help: str = ""


@dataclass
class Context:
    gray: np.ndarray          # uint8 HxW, 255 = paper
    mask: np.ndarray          # bool HxW, subject
    mm_per_px: float          # physical size of one pixel on the plot
    pen_width_mm: float
    continuous: bool          # machine cannot lift the pen


class Style:
    name = ""
    label = ""
    description = ""
    params: list[Param] = []
    jawline = False           # True: an outline style that takes the traced jaw

    def defaults(self) -> dict:
        return {p.key: p.default for p in self.params}

    def resolve(self, given: dict | None) -> dict:
        out = self.defaults()
        for p in self.params:
            if given and p.key in given:
                v = given[p.key]
                try:
                    if p.type == "int":
                        v = int(v)
                    elif p.type == "float":
                        v = float(v)
                    elif p.type == "bool":
                        v = bool(v)
                except (TypeError, ValueError):
                    continue
                if p.min is not None and p.type in ("int", "float"):
                    v = max(p.min, v)
                if p.max is not None and p.type in ("int", "float"):
                    v = min(p.max, v)
                out[p.key] = v
        return out

    def render(self, ctx: Context, p: dict) -> list[np.ndarray]:  # pragma: no cover
        raise NotImplementedError

    def spec(self) -> dict:
        return dict(name=self.name, label=self.label, description=self.description,
                    jawline=self.jawline,
                    params=[asdict(x) for x in self.params])


REGISTRY: dict[str, Style] = {}


def register(style: Style) -> Style:
    REGISTRY[style.name] = style
    return style
