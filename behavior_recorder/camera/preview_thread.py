# -*- coding: utf-8 -*-
"""Background camera preview thread (no writing).

Lets the user see the live camera feed **before** recording starts — to frame
the arena and check ROI alignment — and keeps showing it until recording takes
over the camera. Never writes anything. Accepts the same ``frame_source``
injection as RecordingThread (synthetic ``--test-source`` mode).
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal


class PreviewThread(QThread):
    """Reads frames from a camera (or source) and emits them throttled."""

    preview_frame = pyqtSignal(np.ndarray)   # BGR frame, throttled
    error = pyqtSignal(str)

    PREVIEW_INTERVAL = 0.05   # ~20 previews/sec max

    def __init__(self, video_capture=None,
                 frame_source: Optional[Callable[[], Optional[np.ndarray]]] = None,
                 parent=None) -> None:
        super().__init__(parent)
        self._cap = video_capture
        self._frame_source = frame_source
        self._running = False

    def _read_frame(self):
        if self._frame_source is not None:
            return self._frame_source()
        ok, frame = self._cap.read()
        return frame if ok else None

    def run(self) -> None:
        self._running = True
        last = 0.0
        try:
            while self._running:
                frame = self._read_frame()
                if frame is None:
                    self.error.emit(
                        "Preview ended: no frame (camera in use or disconnected).")
                    break
                now = time.monotonic()
                if now - last >= self.PREVIEW_INTERVAL:
                    last = now
                    self.preview_frame.emit(frame)
                self.msleep(5)
        finally:
            if self._cap is not None and self._frame_source is None:
                try:
                    self._cap.release()
                except Exception:
                    pass

    def stop(self) -> None:
        self._running = False
