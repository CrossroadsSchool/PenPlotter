"""Stage 2: find the face, crop to a portrait frame, remove the background."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import models
from .config import SubjectSettings

_cascade = None
_seg_session = None


@dataclass
class SubjectResult:
    rgb: np.ndarray                 # cropped working image (H,W,3) uint8, RGB
    mask: np.ndarray                # bool (H,W) True = subject
    faces: list[tuple[int, int, int, int]]
    face_index: int
    warnings: list[str] = field(default_factory=list)
    segmentation: str = "none"
    jaw: np.ndarray | None = None   # (N,2) jawline in crop pixels


def _yunet_faces(bgr: np.ndarray, path) -> list[tuple[int, int, int, int]]:
    h, w = bgr.shape[:2]
    k = min(1.0, 640 / max(h, w))
    small = cv2.resize(bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    det = cv2.FaceDetectorYN.create(str(path), "", (small.shape[1], small.shape[0]), 0.7)
    _, found = det.detect(small)
    boxes = []
    for x, y, bw, bh in ([] if found is None else found[:, :4] / k):
        # YuNet's box runs forehead to chin. Framing, the face-only oval and the
        # jawline are tuned to the Haar cascade's squarer box, so convert to that.
        side = 0.83 * bh
        boxes.append((int(x + bw / 2 - side / 2), int(y + 0.45 * bh - side / 2),
                      int(side), int(side)))
    return sorted(boxes, key=lambda f: f[2], reverse=True)


def detect_faces(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return face boxes (x,y,w,h), largest first."""
    global _cascade
    if models.yunet_path() is not None:
        return _yunet_faces(bgr, models.yunet_path())
    if _cascade is None:
        p = models.cascade_path()
        if p is None:
            p = models.download(models.CASCADE)
        _cascade = cv2.CascadeClassifier(str(p))
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    m = min(gray.shape)
    faces = _cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(max(30, m // 14),) * 2)
    faces = sorted((tuple(int(v) for v in f) for f in faces),
                   key=lambda f: f[2] * f[3], reverse=True)
    return faces


def _u2net_mask(rgb: np.ndarray) -> np.ndarray:
    global _seg_session
    import onnxruntime as ort
    if _seg_session is None:
        _seg_session = ort.InferenceSession(
            str(models.seg_path()), providers=["CPUExecutionProvider"])
    h, w = rgb.shape[:2]
    im = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
    im /= max(float(im.max()), 1e-6)
    im = (im - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32)
    x = im.transpose(2, 0, 1)[None].astype(np.float32)
    out = _seg_session.run(None, {_seg_session.get_inputs()[0].name: x})[0][0, 0]
    out = (out - out.min()) / (out.max() - out.min() + 1e-8)
    return np.clip(cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)


def _grabcut_mask(rgb: np.ndarray, face_box) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = 400.0 / max(h, w)
    small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    gc = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    fx, fy, fw, fh = [int(v * s) for v in face_box]
    gc[max(0, fy - fh // 2):, max(0, fx - fw):min(sw, fx + 2 * fw)] = cv2.GC_PR_FGD
    gc[fy + fh // 4:fy + 3 * fh // 4, fx + fw // 4:fx + 3 * fw // 4] = cv2.GC_FGD
    gc[:, :max(1, sw // 20)] = cv2.GC_BGD
    gc[:, -max(1, sw // 20):] = cv2.GC_BGD
    gc[:max(1, sh // 30), :] = cv2.GC_BGD
    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), gc, None, bg, fg, 3,
                cv2.GC_INIT_WITH_MASK)
    m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def _clean_mask(prob: np.ndarray, s: SubjectSettings, seed_xy) -> np.ndarray:
    m = (prob >= s.mask_threshold).astype(np.uint8)
    # keep the connected blob containing the face centre (else the largest)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        x, y = seed_xy
        keep = lab[min(max(y, 0), lab.shape[0] - 1), min(max(x, 0), lab.shape[1] - 1)]
        if keep == 0:
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == keep).astype(np.uint8)
    # close small holes / gaps
    k = max(3, (min(m.shape) // 100) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if s.mask_grow_px:
        r = abs(int(s.mask_grow_px))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        m = cv2.dilate(m, ker) if s.mask_grow_px > 0 else cv2.erode(m, ker)
    return m.astype(bool)


def _head_mask(shape, face_box) -> np.ndarray:
    """Oval around the head, from a face box in crop pixels. Sized to take in
    hair and chin; intersected with the subject mask it drops the shoulders."""
    fx, fy, fw, fh = face_box
    oval = np.zeros(shape, np.uint8)
    cv2.ellipse(oval, (int(fx + fw / 2), int(fy + 0.36 * fh)),
                (int(0.7 * fw), int(0.9 * fh)), 0, 0, 360, 1, -1)
    return oval.astype(bool)


def find_jawline(rgb: np.ndarray, face_box, mask: np.ndarray | None = None) -> np.ndarray:
    """Trace the jaw from ear to chin to ear. The edge is often faint (skin on
    skin), so instead of thresholding, search for the smooth curve with the most
    edge strength in a band around where a jaw should be."""
    fx, fy, fw, fh = face_box
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32),
                            (0, 0), max(1.0, fw / 120))
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    # polar grid: angle runs right ear -> chin -> left ear, radius 1 = expected jaw
    ang = np.radians(np.linspace(-5, 185, 100))
    rad = np.linspace(0.75, 1.3, 60)
    ex, ey = 0.47 * fw, 0.68 * fh
    X = (fx + fw / 2 + np.outer(np.cos(ang), rad) * ex).astype(np.float32)
    Y = (fy + 0.45 * fh + np.outer(np.sin(ang), rad) * ey).astype(np.float32)
    nx, ny = np.cos(ang)[:, None] / ex, np.sin(ang)[:, None] / ey
    edge = np.abs(cv2.remap(gx, X, Y, cv2.INTER_LINEAR) * nx +
                  cv2.remap(gy, X, Y, cv2.INTER_LINEAR) * ny) / np.hypot(nx, ny)
    edge = np.minimum(edge / max(float(np.percentile(edge, 90)), 1e-6), 1)
    cost = -edge + ((rad - 1.0) / 0.3) ** 2
    if mask is not None:
        # a jaw is never out in the background: forbid points off the subject
        # (with a little slack, since the jaw can be the silhouette itself)
        r = max(1, int(fw / 60))
        near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        on = cv2.remap(near, X, Y, cv2.INTER_NEAREST)
        cost = cost + 10.0 * (on == 0)
    # dynamic programming: cheapest path with small radius steps between angles
    j = np.arange(len(rad))
    step = j[:, None] - j[None, :]
    penalty = np.where(np.abs(step) <= 3, 0.15 * step ** 2, np.inf)
    acc, back = cost[0], []
    for i in range(1, len(ang)):
        total = acc[None, :] + penalty
        back.append(total.argmin(1))
        acc = total.min(1) + cost[i]
    path = [int(acc.argmin())]
    for b in back[::-1]:
        path.append(int(b[path[-1]]))
    rows = np.arange(len(ang))
    cols = np.array(path[::-1])
    return np.stack([X[rows, cols], Y[rows, cols]], axis=1)


def isolate(rgb: np.ndarray, s: SubjectSettings, faces=None) -> SubjectResult:
    """rgb: full photo (RGB uint8)."""
    H, W = rgb.shape[:2]
    warnings: list[str] = []
    if faces is None:
        faces = detect_faces(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    idx = s.face_index
    face = None
    if idx >= 0:
        if not faces:
            warnings.append("No face detected - using the whole image.")
        else:
            idx = min(idx, len(faces) - 1)
            face = faces[idx]

    # ---- crop window (in source pixels) --------------------------------
    if face is not None:
        fx, fy, fw, fh = face
        crop_w = fw / max(s.face_width_ratio, 0.05)
        crop_h = crop_w / s.crop_aspect
        left = fx + fw / 2 - crop_w / 2
        top = fy + fh / 2 - s.face_center_y * crop_h
    else:
        crop_w, crop_h = float(W), float(H)
        left = top = 0.0
        if s.crop_aspect and idx >= 0:  # fit aspect inside the image
            if W / H > s.crop_aspect:
                crop_w = H * s.crop_aspect
                left = (W - crop_w) / 2
            else:
                crop_h = W / s.crop_aspect
                top = (H - crop_h) / 2
    # output size: long side = work_px
    if crop_w >= crop_h:
        ow, oh = s.work_px, max(1, round(s.work_px * crop_h / crop_w))
    else:
        oh, ow = s.work_px, max(1, round(s.work_px * crop_w / crop_h))
    k = ow / crop_w
    M = np.array([[k, 0, -k * left], [0, k, -k * top]], np.float32)
    crop = cv2.warpAffine(rgb, M, (ow, oh), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

    # ---- background removal --------------------------------------------
    mask = np.ones((oh, ow), bool)
    seg = "off"
    fbox_crop = None
    if face is not None:
        fbox_crop = tuple(int(v * k) for v in (face[0] - left, face[1] - top, face[2], face[3]))
    if s.remove_background:
        seed = (ow // 2, oh // 2)
        if fbox_crop is not None:
            seed = (fbox_crop[0] + fbox_crop[2] // 2, fbox_crop[1] + fbox_crop[3] // 2)
        try:
            if models.seg_path() is not None:
                # segment only real photo pixels: the white padding around a
                # crop that overruns the photo confuses the model
                x0, y0 = max(0, int(np.ceil(-k * left))), max(0, int(np.ceil(-k * top)))
                x1 = min(ow, int(k * (W - left)))
                y1 = min(oh, int(k * (H - top)))
                prob, seg = np.zeros((oh, ow), np.float32), "u2net"
                prob[y0:y1, x0:x1] = _u2net_mask(crop[y0:y1, x0:x1])
            elif fbox_crop is not None:
                prob, seg = _grabcut_mask(crop, fbox_crop), "grabcut"
                warnings.append("Segmentation model missing - using GrabCut "
                                "(run: python -m portrait_plotter.models).")
            else:
                prob, seg = None, "none"
                warnings.append("Background removal needs a detected face or the segmentation model.")
            if prob is not None:
                mask = _clean_mask(prob, s, seed)
        except Exception as e:  # never kill the pipeline over segmentation
            warnings.append(f"Background removal failed: {e}")
            seg = "failed"
    jaw = None
    if s.jawline and fbox_crop is not None:     # before face_only trims the mask
        jaw = find_jawline(crop, fbox_crop, mask)
    if s.face_only:
        if fbox_crop is not None:
            mask &= _head_mask(mask.shape, fbox_crop)
        else:
            warnings.append("Face only needs a detected face.")
    return SubjectResult(crop, mask, faces, idx, warnings, seg, jaw)
