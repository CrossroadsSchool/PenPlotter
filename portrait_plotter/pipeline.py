"""Staged, cached pipeline. Changing a late-stage setting (e.g. a hatch spacing
slider) only re-runs that stage and the ones after it."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import gcode as gc
from . import optimize as opt
from . import prep, styles, subject
from .config import (MachineConfig, OptimizeSettings, SubjectSettings, ToneSettings)
from .styles.base import Context

MAX_SOURCE_PX = 1600


@dataclass
class Result:
    subject: subject.SubjectResult
    gray: np.ndarray
    plan: opt.Plan
    layout: gc.Layout
    machine: MachineConfig
    stats: dict
    warnings: list[str]
    timings: dict
    style: str


def _key(*objs) -> str:
    return json.dumps(objs, sort_keys=True, default=str)


class Pipeline:
    def __init__(self):
        self.photo: np.ndarray | None = None      # RGB uint8
        self.photo_id = 0
        self.faces: list = []
        self._c: dict[str, tuple[str, object]] = {}
        self.last: Result | None = None

    # -- input ----------------------------------------------------------
    def set_photo(self, bgr_or_rgb: np.ndarray, is_bgr: bool = True):
        img = cv2.cvtColor(bgr_or_rgb, cv2.COLOR_BGR2RGB) if is_bgr else bgr_or_rgb
        h, w = img.shape[:2]
        if max(h, w) > MAX_SOURCE_PX:
            s = MAX_SOURCE_PX / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self.photo = np.ascontiguousarray(img)
        self.photo_id += 1
        self._c.clear()
        self.last = None
        self.faces = subject.detect_faces(cv2.cvtColor(self.photo, cv2.COLOR_RGB2BGR))

    # -- stages ---------------------------------------------------------
    def _stage(self, name: str, key: str, fn, timings: dict):
        hit = self._c.get(name)
        if hit and hit[0] == key:
            return hit[1]
        t = time.time()
        val = fn()
        timings[name] = round(time.time() - t, 3)
        self._c[name] = (key, val)
        # invalidate later stages implicitly: their keys embed this key
        return val

    def run(self, settings: dict) -> Result:
        if self.photo is None:
            raise ValueError("no photo loaded")
        sub_s = SubjectSettings.from_dict(settings.get("subject"))
        tone_s = ToneSettings.from_dict(settings.get("tone"))
        opt_s = OptimizeSettings.from_dict(settings.get("optimize"))
        mach = MachineConfig.from_dict(settings.get("machine"))
        st = settings.get("style") or {}
        style = styles.get(st.get("name") or "edge_sketch")
        sparams = style.resolve(st.get("params"))
        timings: dict = {}

        k1 = _key(self.photo_id, sub_s.to_dict())
        subj = self._stage("subject", k1,
                           lambda: subject.isolate(self.photo, sub_s, self.faces), timings)
        k2 = _key(k1, tone_s.to_dict())
        gray = self._stage("tone", k2, lambda: prep.prepare(subj.rgb, subj.mask, tone_s), timings)

        h, w = gray.shape
        layout = gc.make_layout(w, h, mach)
        continuous = mach.pen_control == "none"
        k3 = _key(k2, style.name, sparams, round(layout.scale, 6), mach.pen_width_mm, continuous)
        polys = self._stage("style", k3, lambda: style.render(
            Context(gray, subj.mask, layout.scale, mach.pen_width_mm, continuous), sparams),
            timings)
        if style.jawline and subj.jaw is not None:
            polys = list(polys) + [subj.jaw]    # not in place: polys is cached
        k4 = _key(k3, opt_s.to_dict())
        plan = self._stage("optimize", k4,
                           lambda: opt.optimize(polys, opt_s, layout.scale, continuous), timings)

        stats = opt.plan_stats(plan, layout.scale, mach.feed_mm_min, mach.travel_feed_mm_min,
                               mach.pen_delay_s)
        stats["size_mm"] = [round(w * layout.scale, 1), round(h * layout.scale, 1)]
        warnings = list(subj.warnings) + gc.check_bounds(layout, mach)
        if not plan.strokes:
            warnings.append("The style produced no lines - try lowering the threshold or detail.")
        self.last = Result(subj, gray, plan, layout, mach, stats, warnings, timings, style.name)
        return self.last

    def gcode(self) -> str:
        r = self.last
        if r is None:
            raise ValueError("nothing processed yet")
        return gc.generate(r.plan, r.layout, r.machine, label=f"style: {r.style}")
