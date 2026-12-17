"""Deterministic framing: camera-cut detection + face boxes -> a layout for every shot.

The LLM only says which person matters (x hints) and where burned-in text sits.
All geometry comes from pixels.
"""
from __future__ import annotations

import os
import statistics
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
YUNET = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
_download_lock = threading.Lock()


class FaceDetector:
    """YuNet (accurate) with Haar fallback. One instance per thread."""

    def __init__(self):
        self.yunet = self.haar = None
        with _download_lock:
            if not YUNET.exists() and not os.getenv("NO_MODEL_DOWNLOAD"):
                try:
                    MODEL_DIR.mkdir(exist_ok=True)
                    part = YUNET.with_suffix(".part")
                    with urllib.request.urlopen(YUNET_URL, timeout=30) as resp:
                        part.write_bytes(resp.read())
                    if part.stat().st_size < 100_000:
                        raise RuntimeError("download is not the model file")
                    os.replace(part, YUNET)
                except Exception as e:
                    print(f"[Framing] YuNet download failed ({e}); using Haar.", flush=True)
        if YUNET.exists() and hasattr(cv2, "FaceDetectorYN"):
            self.yunet = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.7)
        else:
            xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if not xml.exists():
                raise RuntimeError("No face detector available: install opencv-python<5.")
            self.haar = cv2.CascadeClassifier(str(xml))

    def detect(self, frame) -> list[tuple[float, float, float, float]]:
        """Boxes as (center_x, center_y, width, height), normalised 0..1."""
        h, w = frame.shape[:2]
        scale = min(1.0, 960 / w)
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        sh, sw = small.shape[:2]
        if self.yunet is not None:
            self.yunet.setInputSize((sw, sh))
            found = self.yunet.detect(small)[1]
            boxes = [] if found is None else [f[:4] for f in found]
        else:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            boxes = self.haar.detectMultiScale(gray, 1.1, 6, minSize=(sh // 14, sh // 14))
        return [((x + bw / 2) / sw, (y + bh / 2) / sh, bw / sw, bh / sh) for x, y, bw, bh in boxes]


def analyze_shots(video: str, start: float, end: float, detector: FaceDetector | None = None) -> list[dict]:
    """[{start, end (seconds relative to `start`), faces:[boxes]}], one entry per camera shot."""
    detector = detector or FaceDetector()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    shots = [{"start": 0.0, "frames": []}]
    prev, next_sample = None, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - start  # timestamps, so VFR is fine
            if t > end - start:
                break
            tiny = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
            cut = prev is not None and float(np.abs(tiny - prev).mean()) > 28
            prev = tiny
            if cut and t - shots[-1]["start"] >= 0.8:
                shots.append({"start": max(0.0, t), "frames": []})
                next_sample = t
            if t >= next_sample:
                shots[-1]["frames"].append(detector.detect(frame))
                next_sample = t + 0.5
    finally:
        cap.release()

    for i, shot in enumerate(shots):
        shot["end"] = shots[i + 1]["start"] if i + 1 < len(shots) else end - start
        shot["faces"] = _stable_faces(shot.pop("frames"))
    return [s for s in shots if s["end"] - s["start"] > 0.05]


def _stable_faces(frames: list[list]) -> list[tuple]:
    """Cluster detections by x position; drop flickering false positives."""
    clusters: list[list] = []
    for i, boxes in enumerate(frames):
        for box in boxes:
            for c in clusters:
                if abs(box[0] - statistics.median(b[1][0] for b in c)) < 0.1:
                    c.append((i, box))
                    break
            else:
                clusters.append([(i, box)])
    need = max(1, round(len(frames) * 0.4))
    faces = [tuple(statistics.median(b[1][k] for b in c) for k in range(4))
             for c in clusters if len({i for i, _ in c}) >= need]
    biggest = max((f[3] for f in faces), default=0)
    return sorted((f for f in faces if f[3] >= biggest * 0.45), key=lambda f: f[0])


def _even(v: float) -> int:
    return max(2, int(v) // 2 * 2)


def _panel_rect(face, others, W, H, bottom_cut, zoom) -> tuple[int, int, int, int]:
    """Head-and-shoulders rectangle for a 1080x960 panel that never bleeds into a neighbour."""
    cx, cy, fw, fh = face[0] * W, face[1] * H, face[2] * W, face[3] * H
    usable = H * (1 - bottom_cut)
    ch = min(max(usable, cy + fh * 0.8), max(fh * 2.6 * zoom, H * 0.45))
    cw = ch * 1.125
    gaps = [abs(o[0] * W - cx) for o in others]
    if gaps:
        cw = min(cw, max(fw * 1.5, min(gaps) * zoom))
    cw = min(cw, W)
    x = min(max(0, cx - cw / 2), W - cw)
    y = min(max(0, cy - ch * 0.42), max(0, max(usable, cy + fh * 0.8) - ch))
    return _even(cw), _even(min(ch, H - y)), int(x), int(y)


def _nearest(faces, hint):
    return min(faces, key=lambda f: abs(f[0] - hint))


def layout_for_shot(faces: list, W: int, H: int, d: dict) -> dict:
    """{'kind': 'fit'} | {'kind': 'single', 'rect'} | {'kind': 'split', 'rects': [top, bottom]}."""
    mode = d.get("layout_mode", "single_center")
    zoom = float(d.get("zoom_out", 1.0))
    bottom_cut = float(d.get("bottom_cut", 0.0))
    if H > W or mode == "full_frame_blur_bg" or not faces:
        return {"kind": "fit"}
    top_hint = float(d.get("top_x_pct", 0.5))
    ch = H * (1 - bottom_cut)
    cw = ch * 9 / 16
    spread = (faces[-1][0] - faces[0][0]) * W if len(faces) > 1 else 0
    if len(faces) >= 2 and (mode == "split_screen_2person" or spread > cw * 0.8):
        top = _nearest(faces, top_hint)
        bottom = _nearest([f for f in faces if f is not top], float(d.get("bottom_x_pct", 0.2)))
        return {"kind": "split", "rects": [
            _panel_rect(f, [o for o in faces if o is not f], W, H, bottom_cut, zoom) for f in (top, bottom)]}
    face = _nearest(faces, top_hint)
    x = min(max(0, face[0] * W - cw / 2), W - cw)
    return {"kind": "single", "rect": (_even(cw), _even(ch), int(x), 0)}
