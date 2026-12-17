"""Local web GUI + API.  Run:  python -m portrait_plotter"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import capture, styles
from .config import (PEN_PRESETS, MachineConfig, OptimizeSettings, SubjectSettings,
                     ToneSettings)
from .pipeline import Pipeline
from .preview import render_svg

STATIC = Path(__file__).parent / "static"
DATA_DIR = Path(os.environ.get("PP_DATA", Path(__file__).resolve().parent.parent / "data"))
SETTINGS_FILE = DATA_DIR / "settings.json"

app = FastAPI(title="Portrait Plotter")
pipe = Pipeline()
lock = threading.Lock()
_rev = {"n": 0}


def _defaults() -> dict:
    return dict(subject=SubjectSettings().to_dict(), tone=ToneSettings().to_dict(),
                optimize=OptimizeSettings().to_dict(), machine=MachineConfig().to_dict(),
                style=dict(name="edge_sketch", params={}))


def _load_saved() -> dict:
    d = _defaults()
    try:
        saved = json.loads(SETTINGS_FILE.read_text())
        for k in ("subject", "tone", "optimize", "machine"):
            d[k].update({a: b for a, b in saved.get(k, {}).items() if a in d[k]})
        if isinstance(saved.get("style"), dict):
            d["style"] = saved["style"]
    except (OSError, ValueError):
        pass
    return d


def _save(settings: dict) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(settings, indent=1))
    except OSError:
        pass


def _jpeg(img_rgb: np.ndarray, q: int = 88) -> Response:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, q])
    return Response(buf.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------- API
@app.get("/api/defaults")
def api_defaults():
    return dict(settings=_load_saved(), defaults=_defaults(), styles=styles.specs(), pen_presets=PEN_PRESETS,
                has_photo=pipe.photo is not None)


@app.put("/api/settings")
def api_settings(settings: dict = Body(...)):
    _save(settings)
    return dict(ok=True)


@app.get("/api/cameras")
def api_cameras():
    with lock:
        return dict(cameras=capture.list_cameras())


def _set_photo(bgr: np.ndarray):
    with lock:
        pipe.set_photo(bgr, is_bgr=True)
    h, w = pipe.photo.shape[:2]
    return dict(width=w, height=h, faces=len(pipe.faces))


@app.post("/api/photo")
async def api_photo(file: UploadFile = File(...)):
    data = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)     # honours EXIF rotation
    if img is None:
        raise HTTPException(400, "not a readable image")
    return _set_photo(img)


@app.post("/api/capture")
def api_capture(index: int = Body(0, embed=True)):
    try:
        return _set_photo(capture.grab_frame(index))
    except RuntimeError as e:
        raise HTTPException(400, str(e))


@app.post("/api/sample")
def api_sample():
    import skimage.data
    return _set_photo(cv2.cvtColor(skimage.data.astronaut(), cv2.COLOR_RGB2BGR))


@app.post("/api/process")
def api_process(settings: dict = Body(...)):
    if pipe.photo is None:
        raise HTTPException(409, "no photo yet - capture or upload one first")
    with lock:
        try:
            r = pipe.run(settings)
        except KeyError as e:
            raise HTTPException(400, str(e))
        _rev["n"] += 1
        rev = _rev["n"]
    _save(settings)
    return dict(rev=rev, stats=r.stats, warnings=r.warnings, timings=r.timings,
                faces=len(pipe.faces), segmentation=r.subject.segmentation,
                face_index=r.subject.face_index,
                img_size=[r.gray.shape[1], r.gray.shape[0]])


@app.get("/api/image/{stage}.jpg")
def api_image(stage: str):
    if pipe.photo is None:
        raise HTTPException(404)
    if stage == "source":
        img = pipe.photo.copy()
        for i, (x, y, w, h) in enumerate(pipe.faces):
            sel = pipe.last is not None and i == pipe.last.subject.face_index
            col = (40, 200, 90) if sel else (230, 160, 40)
            t = max(2, img.shape[1] // 300)
            cv2.rectangle(img, (x, y), (x + w, y + h), col, t)
            cv2.putText(img, str(i + 1), (x + 4, y + h - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.6, img.shape[1] / 1200), col, t)
        return _jpeg(img)
    if pipe.last is None:
        raise HTTPException(404)
    r = pipe.last
    if stage == "subject":
        img = r.subject.rgb.copy()
        img[~r.subject.mask] = (img[~r.subject.mask] * 0.25 + 255 * 0.75).astype(np.uint8)
        return _jpeg(img)
    if stage == "tone":
        return _jpeg(cv2.cvtColor(r.gray, cv2.COLOR_GRAY2RGB))
    raise HTTPException(404)


@app.get("/api/preview.svg")
def api_preview(travel: int = 1, download: int = 0):
    if pipe.last is None:
        raise HTTPException(404)
    r = pipe.last
    svg = render_svg(r.plan, r.layout, r.machine, show_travel=bool(travel))
    headers = {"Cache-Control": "no-store"}
    if download:
        headers["Content-Disposition"] = 'attachment; filename="portrait.svg"'
    return Response(svg, media_type="image/svg+xml", headers=headers)


@app.get("/api/gcode")
def api_gcode():
    if pipe.last is None:
        raise HTTPException(409, "nothing processed yet")
    with lock:
        g = pipe.gcode()
    return Response(g, media_type="text/plain",
                    headers={"Content-Disposition": 'attachment; filename="portrait.gcode"'})


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")
