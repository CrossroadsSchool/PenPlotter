"""Image sources. The browser camera is handled in the GUI (getUserMedia); this
module covers cameras attached to the machine running the server (e.g. a Pi
camera / USB webcam on the plotter's computer) and is the place to add other
sources later."""
from __future__ import annotations

import time

import cv2
import numpy as np


def list_cameras(max_index: int = 4) -> list[dict]:
    """Probe OpenCV camera indices. Slow, and on macOS may trigger a permission
    prompt, so it only runs when asked."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        try:
            if cap.isOpened():
                found.append(dict(index=i, name=f"Camera {i}",
                                  width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                  height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        finally:
            cap.release()
    return found


def grab_frame(index: int = 0, warmup: int = 8, size: tuple[int, int] | None = (1920, 1080)) -> np.ndarray:
    """Capture one BGR frame. A few frames are discarded so auto-exposure settles."""
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        if size:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        frame = None
        for _ in range(max(1, warmup)):
            ok, f = cap.read()
            if ok:
                frame = f
            time.sleep(0.03)
        if frame is None:
            raise RuntimeError(f"camera {index} returned no frames")
        return frame
    finally:
        cap.release()
