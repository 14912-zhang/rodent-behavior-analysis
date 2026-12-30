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
        cap = None
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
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
        except Exception:
            # A half-initialized or vanishing device can raise from open/read
            # ("Unknown C++ exception from OpenCV code"); skip that index.
            continue
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return cameras


def open_camera(index: int, width: int = 0, height: int = 0,
                fps: float = 0.0) -> Optional[cv2.VideoCapture]:
    """Open camera ``index`` with optional requested size/fps.

    ``width``/``height``/``fps`` of 0 mean "do not request" (keep native).
    Returns an opened capture, or ``None`` if the device cannot be opened.

    The mode requests are **best-effort**: some DirectShow devices raise an
    OpenCV exception (``Unknown C++ exception from OpenCV code``) from
    ``cap.set`` when the mode is unsupported, the device is busy, or it is a
    virtual camera — instead of returning ``False``. A failed property set
    must not turn a usable camera into a crash, so it is ignored and the
    caller falls back to whatever mode the device delivers (callers use
    ``get_native_props`` for the effective size/fps).
    """
    try:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    except Exception:
        return None
    if not cap.isOpened():
        try:
            cap.release()
        except Exception:
            pass
        return None
    try:
        # Ask for MJPG before resolution/fps: uncompressed YUY2 at 1280x720
        # often tops out at 10 fps over USB bandwidth, whereas MJPG lets the
        # same sensor stream at 30 fps.  Best-effort like every mode request.
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, width),
                            (cv2.CAP_PROP_FRAME_HEIGHT, height),
                            (cv2.CAP_PROP_FPS, fps)):
            if value <= 0:
                continue
            try:
                cap.set(prop, value)
            except Exception:
                pass
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            return None
        return cap
    except Exception:
        try:
            cap.release()
        except Exception:
            pass
        return None


def get_native_props(cap: cv2.VideoCapture) -> Dict:
    """Return the capture's effective frame size/fps/fourcc after opening."""
    try:
        code = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        fourcc = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)) \
            if code > 0 else ""
        return {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "fourcc": fourcc.strip(),
        }
    except Exception:
        return {"width": 0, "height": 0, "fps": 0.0, "fourcc": ""}
