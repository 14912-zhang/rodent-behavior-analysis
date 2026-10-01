# -*- coding: utf-8 -*-
"""Background-subtraction segmentation for the TST trackers.

This is a faithful port of MouseScope's threshold-segmentation pipeline
(``core/vision_tracker.py`` + the frame cache from ``services/analysis_runtime.py``).
It supplies the exact ``bg_subtractor`` / ``morphology_processor`` / ``detector``
interface the frozen trackers consume, replacing the earlier YOLO-segmentation
seam. GPU wrappers come from ``gpu_backend`` (CPU fallback), so numerics match
MouseScope on CPU.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .gpu_backend import (
    gpu_cvt_color,
    gpu_absdiff,
    gpu_threshold,
    gpu_erode,
    gpu_dilate,
    gpu_morphology_ex,
    should_use_gpu,
)


class BackgroundSubtractor:
    """Foreground detector with several methods.

    - ``threshold``: single grayscale threshold (fastest). ``invert=False``
      (light background) keeps pixels darker than ``threshold`` via
      ``THRESH_BINARY_INV``; ``invert=True`` (dark background) keeps brighter.
    - ``static``: absdiff against a fixed background, thresholded at 25.
    - ``MOG2`` / ``KNN``: OpenCV adaptive background subtraction (CPU only).
    """

    def __init__(self, method='threshold', threshold=127, invert=False, static_bg=None):
        self.method = method
        self.threshold = threshold
        self.invert = invert
        self.static_bg = static_bg

        if method == 'threshold':
            pass
        elif method == 'MOG2':
            self.subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=16, detectShadows=False)
        elif method == 'KNN':
            self.subtractor = cv2.createBackgroundSubtractorKNN(
                history=500, dist2Threshold=400, detectShadows=False)
        elif method == 'static':
            if static_bg is None:
                raise ValueError("Static background image required for static method")
            self.static_bg = cv2.cvtColor(static_bg, cv2.COLOR_BGR2GRAY) if len(static_bg.shape) == 3 else static_bg
        else:
            raise ValueError(f"Unknown method: {method}")

    def apply(self, frame, learning_rate=-1, gray=None):
        """Return a binary foreground mask (0/255)."""
        if gray is None:
            if len(frame.shape) == 3:
                if should_use_gpu(frame.shape[1], frame.shape[0]):
                    gray = gpu_cvt_color(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

        if self.method == 'threshold':
            if self.invert:
                # dark background, mouse brighter -> keep bright
                _, fg_mask = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY)
            else:
                # light background, mouse darker -> keep dark
                _, fg_mask = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY_INV)
            return fg_mask
        elif self.method == 'static':
            if should_use_gpu(gray.shape[1], gray.shape[0]):
                diff = gpu_absdiff(gray, self.static_bg)
                _, fg_mask = gpu_threshold(diff, 25, 255, cv2.THRESH_BINARY)
            else:
                diff = cv2.absdiff(gray, self.static_bg)
                _, fg_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            return fg_mask
        else:
            return self.subtractor.apply(gray, learningRate=learning_rate)


class MorphologyProcessor:
    """Clean the binary mask: close -> erode -> dilate (ellipse kernels)."""

    def __init__(self,
                 erosion_kernel=3,
                 erosion_iterations=2,
                 dilation_kernel=5,
                 dilation_iterations=3,
                 use_closing=True,
                 closing_kernel=5):
        self.erosion_kernel = erosion_kernel
        self.erosion_iterations = erosion_iterations
        self.dilation_kernel = dilation_kernel
        self.dilation_iterations = dilation_iterations
        self.use_closing = use_closing
        self.closing_kernel = closing_kernel

        self._kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.closing_kernel, self.closing_kernel)
        ) if use_closing else None
        self._kernel_erode = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.erosion_kernel, self.erosion_kernel)
        ) if erosion_iterations > 0 else None
        self._kernel_dilate = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.dilation_kernel, self.dilation_kernel)
        ) if dilation_iterations > 0 else None

    def process(self, mask, inplace=True):
        result = mask if inplace else mask.copy()
        use_gpu = should_use_gpu(result.shape[1], result.shape[0])

        if self.use_closing and self._kernel_close is not None:
            if use_gpu:
                result = gpu_morphology_ex(result, cv2.MORPH_CLOSE, self._kernel_close)
            else:
                result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, self._kernel_close)

        if self.erosion_iterations > 0 and self._kernel_erode is not None:
            if use_gpu:
                result = gpu_erode(result, self._kernel_erode, iterations=self.erosion_iterations)
            else:
                result = cv2.erode(result, self._kernel_erode, iterations=self.erosion_iterations)

        if self.dilation_iterations > 0 and self._kernel_dilate is not None:
            if use_gpu:
                result = gpu_dilate(result, self._kernel_dilate, iterations=self.dilation_iterations)
            else:
                result = cv2.dilate(result, self._kernel_dilate, iterations=self.dilation_iterations)

        return result


class MouseDetector:
    """Binary mask -> detection dicts: ``{'contour','centroid','area','bbox','solidity'}``."""

    def __init__(self, min_area=100, max_area=50000, min_solidity=0.3):
        self.min_area = min_area
        self.max_area = max_area
        self.min_solidity = min_solidity

    def detect(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area or area > self.max_area:
                continue
            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / hull_area if hull_area > 0 else 0.0
            if solidity < self.min_solidity:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            x, y, w, h = cv2.boundingRect(contour)
            detections.append({
                "contour": contour,
                "centroid": (float(cx), float(cy)),
                "area": area,
                "bbox": (int(x), int(y), int(w), int(h)),
                "solidity": float(solidity),
            })
        return detections


class FrameCachedBackgroundSubtractor:
    """Cache repeated threshold/static masks for the same frame token.

    The cache is keyed by (frame token + cropped-array identity), so multiple
    ROI trackers sharing the same frame each compute their own crop but repeated
    passes over an identical crop within one frame are deduplicated. Cleared when
    the frame token changes via :meth:`begin_frame`.
    """

    CACHEABLE_METHODS = {"threshold", "static"}

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped
        self.method = getattr(wrapped, "method", None)
        self._enabled = self.method in self.CACHEABLE_METHODS
        self._frame_token: Any = None
        self._cache: dict[Any, np.ndarray] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)

    def begin_frame(self, token: Any) -> None:
        if token != self._frame_token:
            self._frame_token = token
            self._cache.clear()

    @staticmethod
    def _array_key(array: Any) -> tuple:
        if array is None or not hasattr(array, "__array_interface__"):
            return (id(array),)
        interface = array.__array_interface__
        data = interface.get("data") or (0, False)
        return (
            id(array),
            int(data[0] or 0),
            tuple(getattr(array, "shape", ())),
            tuple(getattr(array, "strides", ()) or ()),
            str(getattr(array, "dtype", "")),
        )

    def apply(self, frame, learning_rate=-1, gray=None):
        if not self._enabled:
            return self._wrapped.apply(frame, learning_rate=learning_rate, gray=gray)
        key = (
            self._frame_token,
            self._array_key(frame),
            self._array_key(gray),
            float(learning_rate or 0.0),
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached.copy()
        mask = self._wrapped.apply(frame, learning_rate=learning_rate, gray=gray)
        self._cache[key] = mask.copy()
        return mask


def enable_frame_cache(bg_subtractor: Any) -> Any:
    if isinstance(bg_subtractor, FrameCachedBackgroundSubtractor):
        return bg_subtractor
    return FrameCachedBackgroundSubtractor(bg_subtractor)


def begin_frame_cache(bg_subtractor: Any, token: Any) -> None:
    if not hasattr(bg_subtractor, "begin_frame"):
        return
    try:
        bg_subtractor.begin_frame(token)
    except Exception:
        pass


def build_tst_processors(seg_config: Optional[Dict[str, Any]] = None,
                         gray_threshold: Optional[float] = None) -> Tuple[Any, Any, Any]:
    """Build ``(bg_subtractor, morph_processor, detector)`` for the TST pipeline.

    ``seg_config`` keys (defaults match MouseScope's TST calibration):
    ``bg_type`` ('light'/'dark'), ``gray_threshold`` (127),
    ``erosion_kernel`` (3), ``erosion_iter`` (2), ``dilation_kernel`` (5),
    ``dilation_iter`` (3), ``min_area`` (100). Only the ``threshold`` method is
    wired here (like MouseScope's TST GUI); ``max_area`` stays 50000.

    ``gray_threshold`` (optional) overrides ``seg_config['gray_threshold']`` so
    each ROI can use its own tuned threshold (per-ROI segmentation).
    """
    cfg = seg_config or {}
    invert = str(cfg.get("bg_type", "light")).lower() == "dark"
    threshold = float(cfg.get("gray_threshold", 127)) if gray_threshold is None else float(gray_threshold)
    bg_subtractor = BackgroundSubtractor(
        method="threshold",
        threshold=int(threshold),
        invert=invert,
    )
    bg_subtractor = enable_frame_cache(bg_subtractor)
    morph_processor = MorphologyProcessor(
        erosion_kernel=int(cfg.get("erosion_kernel", 3)),
        erosion_iterations=int(cfg.get("erosion_iter", 2)),
        dilation_kernel=int(cfg.get("dilation_kernel", 5)),
        dilation_iterations=int(cfg.get("dilation_iter", 3)),
    )
    detector = MouseDetector(
        min_area=int(cfg.get("min_area", 100)),
        max_area=int(cfg.get("max_area", 50000)),
    )
    return bg_subtractor, morph_processor, detector
