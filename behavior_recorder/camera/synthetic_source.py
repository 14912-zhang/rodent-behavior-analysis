# -*- coding: utf-8 -*-
"""A synthetic camera source for testing without hardware.

Produces frames of a bright blob that moves in a loop across a dark arena,
mimicking a rodent moving inside a behavioral box. Used by ``--test-source``
mode so recording, library registration, and even downstream analysis can be
exercised end-to-end on any machine.
"""

from __future__ import annotations

import cv2
import numpy as np


class SyntheticFrameSource:
    """Callable that yields consecutive BGR frames of a moving blob."""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 30.0) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._cx, self._cy = width * 0.3, height * 0.3
        self._vx, self._vy = 1.0, 0.6

    def __call__(self) -> np.ndarray:
        cx = self._cx + self._vx
        cy = self._cy + self._vy
        # Bounce off margins so the blob stays visible.
        if not (0.15 * self.width < cx < 0.85 * self.width):
            self._vx = -self._vx
            cx = self._cx
        if not (0.15 * self.height < cy < 0.85 * self.height):
            self._vy = -self._vy
            cy = self._cy
        self._cx, self._cy = cx, cy

        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = (40, 40, 45)  # dark grey arena background
        cv2.circle(frame, (int(cx), int(cy)), radius=14,
                   color=(245, 245, 245), thickness=-1)
        return frame

    def get(self, prop: int) -> float:
        """Minimal ``cv2.VideoCapture``-style property accessor.

        Supports the frame-size/FPS properties so the recording thread can
        treat a synthetic source almost like a real capture.
        """
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0
