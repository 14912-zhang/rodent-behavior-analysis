# -*- coding: utf-8 -*-
"""Camera enumeration and opening helpers for a single USB/webcam.

On Windows we prefer the DirectShow backend (``cv2.CAP_DSHOW``) for
enumeration and opening: it is more reliable than MSMF for unplug/replug and
probing it does not hang on dead devices. Everything here is a pure function
over OpenCV captures so it can be smoke-tested headless.
"""

from __future__ import annotations

import cv2
from typing import List, Optional, Dict


def enumerate_cameras(max_index: int = 8) -> List[Dict]:
    """Probe device indices ``0..max_index-1`` and return available cameras.

    Each entry: ``{'index', 'name', 'native_w', 'native_h', 'native_fps'}``.
    Probing is best-effort; failures for a given index are skipped silently
    (a device can be in use by another app, or simply absent).
    """
    cameras: List[Dict] = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                continue
            ok, _ = cap.read()
            if not ok:
                continue
            cameras.append({
                "index": i,
                "name": f"Camera {i}",
                "native_w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "native_h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "native_fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            })
        finally:
            cap.release()
    return cameras


def open_camera(index: int, width: int = 0, height: int = 0,
                fps: float = 0.0) -> Optional[cv2.VideoCapture]:
    """Open camera ``index`` with optional requested size/fps.

    ``width``/``height``/``fps`` of 0 mean "do not request" (keep native).
    Returns an opened capture, or ``None`` if the device cannot be opened.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps > 0:
        cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def get_native_props(cap: cv2.VideoCapture) -> Dict:
    """Return the capture's effective frame size/fps after opening."""
    return {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
    }
