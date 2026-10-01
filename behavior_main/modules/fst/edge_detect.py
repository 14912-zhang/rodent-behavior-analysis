# -*- coding: utf-8 -*-
"""Edge detection for the FST module (port of ``detect_edge``).

Faithful port of ``fst/SwimStruggleTracker-master/edge_detect.py``'s
``detect_edge`` — the only function the FST analysis path needs (the
``rm_background_edge`` / ``optical_flow`` / ``track_drift`` helpers belong to
the drift-cancelling TST variant, which is not ported). The Canny thresholds
are lifted from the source's hardcoded 32/128 into parameters so the UI can
tune them (the "edge-detection threshold" the user adjusts).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def detect_edge(img: np.ndarray, ksize: int = 3, method: str = "scharr",
                blur: int = 0, canny_low: int = 32,
                canny_high: int = 128) -> np.ndarray:
    """Detect edges in ``img`` (BGR or gray) and return a grayscale edge map.

    ``method``: ``'sobel'`` / ``'scharr'`` / ``'laplacian'`` / ``'canny'``.
    ``blur`` > 0 applies a Gaussian blur kernel of that (odd) size first.
    ``canny_low`` / ``canny_high`` are only used for the Canny method.
    """
    if blur > 0:
        blur = int(blur)
        if blur % 2 == 0:
            blur += 1  # Gaussian kernel must be odd; snap even values up
        img = cv2.GaussianBlur(img, (blur, blur), 0)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    m = str(method).lower()
    if m == "sobel":
        sobelx = cv2.Sobel(img, -1, 1, 0, ksize=ksize)
        sobely = cv2.Sobel(img, -1, 0, 1, ksize=ksize)
        sobel_x = cv2.convertScaleAbs(sobelx)
        sobel_y = cv2.convertScaleAbs(sobely)
        edge = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)
    elif m == "scharr":
        scharrx = cv2.Scharr(img, -1, 1, 0)
        scharry = cv2.Scharr(img, -1, 0, 1)
        scharr_x = cv2.convertScaleAbs(scharrx)
        scharr_y = cv2.convertScaleAbs(scharry)
        edge = cv2.addWeighted(scharr_x, 0.5, scharr_y, 0.5, 0)
    elif m == "laplacian":
        laplacian = cv2.Laplacian(img, cv2.CV_8U, ksize=ksize)
        edge = cv2.convertScaleAbs(laplacian)
    elif m == "canny":
        edge = cv2.Canny(img, int(canny_low), int(canny_high),
                         apertureSize=ksize, L2gradient=True)
    else:
        raise ValueError(f"no such edge detection method: {method}")
    return edge
