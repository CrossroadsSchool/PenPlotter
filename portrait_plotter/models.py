"""Locate and (if missing) download the ML model files.

* Face detector: YuNet (~0.2 MB). Without it we fall back to OpenCV's much weaker
  Haar cascade, which ships inside opencv.
* Background removal: U2-Net human segmentation (~170 MB). Without it we fall back
  to GrabCut seeded from the face box, which struggles with busy backgrounds.

`ensure_all()` runs at start-up, so a fresh checkout just works; a failed
download is reported but never stops the app. Downloads are checked against a
pinned SHA-256 so a corrupt or tampered file is rejected.
"""
from __future__ import annotations

import hashlib
import os
import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("PP_MODELS", ROOT / "models"))

CASCADE = "haarcascade_frontalface_default.xml"
SEG = "u2net_human_seg.onnx"
YUNET = "face_detection_yunet_2023mar.onnx"

# name -> (url, sha256, approx size for messages)
DOWNLOADS = {
    YUNET: ("https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/" + YUNET,
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", "0.2 MB"),
    SEG: ("https://github.com/danielgatis/rembg/releases/download/v0.0.0/" + SEG,
          "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c", "170 MB"),
}


def cascade_path() -> Path | None:
    try:
        import cv2
        p = Path(cv2.data.haarcascades) / CASCADE
        if p.exists():
            return p
    except Exception:
        pass
    p = MODEL_DIR / CASCADE
    return p if p.exists() else None


def seg_path() -> Path | None:
    p = MODEL_DIR / SEG
    return p if p.exists() else None


def yunet_path() -> Path | None:
    p = MODEL_DIR / YUNET
    return p if p.exists() else None


def _ssl_context() -> ssl.SSLContext:
    """python.org builds of Python on macOS have no certificate store of their own,
    which makes every https download fail; certifi's bundle avoids that."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download(name: str) -> Path:
    url, sha256, size = DOWNLOADS[name]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODEL_DIR / name
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {name} ({size}) ...", flush=True)
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as r, \
                open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got, shown = 0, -10
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                got += len(chunk)
                if total and got * 100 // total >= shown + 10:
                    shown = got * 100 // total
                    print(f"  {shown}%", flush=True)
        if digest.hexdigest() != sha256:
            raise RuntimeError(f"{name}: downloaded file failed its checksum")
        tmp.rename(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def ensure_all() -> list[str]:
    """Download whatever is missing. Returns the names that could not be fetched."""
    failed = []
    for name in DOWNLOADS:
        if (MODEL_DIR / name).exists():
            continue
        try:
            download(name)
        except Exception as e:  # offline, blocked, bad checksum: carry on with fallbacks
            print(f"  could not download {name}: {e}", file=sys.stderr, flush=True)
            failed.append(name)
    return failed


if __name__ == "__main__":
    bad = ensure_all()
    print("models ready in", MODEL_DIR if not bad else f"{MODEL_DIR} (missing: {', '.join(bad)})")
    sys.exit(1 if bad else 0)
