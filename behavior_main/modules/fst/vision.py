# -*- coding: utf-8 -*-
"""FST vision primitives, ported from MouseScope.

Brings the pieces of MouseScope's ``core/vision_tracker.py`` and
``services/analysis_runtime.py`` that the FST ``ForcedSwimTracker`` needs:
``BackgroundSubtractor``, ``MorphologyProcessor``, ``MouseDetector``,
``OpticalFlowAnalyzer``, ``create_static_background``, the per-frame
background cache, and ``build_standard_processors`` (the factory that wires
them together). GPU dispatch uses the shared ``modules.tst.gpu_backend``.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from ..tst.gpu_backend import (
    gpu_absdiff,
    gpu_cvt_color,
    gpu_dilate,
    gpu_erode,
    gpu_farneback_optical_flow,
    gpu_morphology_ex,
    gpu_resize,
    gpu_threshold,
    should_use_gpu,
)

logger = logging.getLogger(__name__)


class BackgroundSubtractor:
    """Foreground detector supporting threshold / static / MOG2 / KNN modes."""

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
            self.static_bg = cv2.cvtColor(static_bg, cv2.COLOR_BGR2GRAY) \
                if len(static_bg.shape) == 3 else static_bg
        else:
            raise ValueError(f"Unknown method: {method}")

    def apply(self, frame, learning_rate=-1, gray=None):
        """Return a binary foreground mask."""
        if gray is None:
            if len(frame.shape) == 3:
                if should_use_gpu(frame.shape[1], frame.shape[0]):
                    gray = gpu_cvt_color(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

        if self.method == 'threshold':
            # Dark mouse on white background -> keep dark pixels (INV).
            if self.invert:
                _, fg_mask = cv2.threshold(gray, self.threshold, 255, cv2.THRESH_BINARY)
            else:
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
    """Morphology filter (close -> erode -> dilate) with pre-built kernels."""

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
                result = gpu_erode(result, self._kernel_erode,
                                   iterations=self.erosion_iterations)
            else:
                result = cv2.erode(result, self._kernel_erode,
                                   iterations=self.erosion_iterations)
        if self.dilation_iterations > 0 and self._kernel_dilate is not None:
            if use_gpu:
                result = gpu_dilate(result, self._kernel_dilate,
                                    iterations=self.dilation_iterations)
            else:
                result = cv2.dilate(result, self._kernel_dilate,
                                    iterations=self.dilation_iterations)
        return result


class MouseDetector:
    """Contour-based mouse detector with area / solidity filtering."""

    def __init__(self, min_area=100, max_area=50000, min_solidity=0.3):
        self.min_area = min_area
        self.max_area = max_area
        self.min_solidity = min_solidity

    def detect(self, mask):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            if solidity < self.min_solidity:
                continue
            M = cv2.moments(contour)
            if M['m00'] == 0:
                continue
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
            x, y, w, h = cv2.boundingRect(contour)
            detections.append({
                'contour': contour,
                'centroid': (cx, cy),
                'area': area,
                'bbox': (x, y, w, h),
                'solidity': solidity,
            })
        return detections


class OpticalFlowAnalyzer:
    """Farneback optical-flow analyzer, cropped to a bbox and downscaled."""

    def __init__(self, fps=30.0, pixel_to_mm=1.0):
        self.fps = fps
        self.pixel_to_mm = pixel_to_mm
        self.prev_gray = None
        self.frame_count = 0

    def analyze(self, curr_frame, mask, curr_gray=None, bbox=None,
                mask_offset=None, dt_s=None):
        self.frame_count += 1

        if curr_gray is None:
            if len(curr_frame.shape) == 3:
                if should_use_gpu(curr_frame.shape[1], curr_frame.shape[0]):
                    curr_gray = gpu_cvt_color(curr_frame, cv2.COLOR_BGR2GRAY)
                else:
                    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            else:
                curr_gray = curr_frame

        if self.prev_gray is None:
            self.prev_gray = curr_gray
            return None

        if bbox is not None:
            x1, y1, x2, y2 = bbox
        else:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) == 0:
                self.prev_gray = curr_gray
                return None
            x_min, y_min = mask.shape[1], mask.shape[0]
            x_max, y_max = 0, 0
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x + w)
                y_max = max(y_max, y + h)
            margin = 10
            x1 = max(0, x_min - margin)
            y1 = max(0, y_min - margin)
            x2 = min(curr_gray.shape[1], x_max + margin)
            y2 = min(curr_gray.shape[0], y_max + margin)

        roi_prev = self.prev_gray[y1:y2, x1:x2]
        roi_curr = curr_gray[y1:y2, x1:x2]

        scale_factor = 1.0
        orig_shape = roi_prev.shape
        if roi_prev.shape[0] > 40 or roi_prev.shape[1] > 40:
            scale_factor = 0.35
            use_gpu_resize = should_use_gpu(roi_prev.shape[1], roi_prev.shape[0])
            if use_gpu_resize:
                roi_prev = gpu_resize(roi_prev, (0, 0), fx=scale_factor,
                                      fy=scale_factor, interpolation=cv2.INTER_AREA)
                roi_curr = gpu_resize(roi_curr, (0, 0), fx=scale_factor,
                                      fy=scale_factor, interpolation=cv2.INTER_AREA)
            else:
                roi_prev = cv2.resize(roi_prev, None, fx=scale_factor, fy=scale_factor,
                                      interpolation=cv2.INTER_AREA)
                roi_curr = cv2.resize(roi_curr, None, fx=scale_factor, fy=scale_factor,
                                      interpolation=cv2.INTER_AREA)

        flow = gpu_farneback_optical_flow(
            roi_prev, roi_curr, None,
            pyr_scale=0.5, levels=2, winsize=15, iterations=2,
            poly_n=5, poly_sigma=1.2, flags=0)

        if mask_offset is not None:
            off_x, off_y = mask_offset
            local_y1 = max(0, y1 - off_y)
            local_y2 = min(mask.shape[0], y2 - off_y)
            local_x1 = max(0, x1 - off_x)
            local_x2 = min(mask.shape[1], x2 - off_x)
            raw_mask = mask[local_y1:local_y2, local_x1:local_x2]
        else:
            raw_mask = mask[y1:y2, x1:x2]

        if scale_factor != 1.0:
            flow = flow / scale_factor
            if raw_mask.size > 0:
                local_mask = cv2.resize(raw_mask, (flow.shape[1], flow.shape[0]),
                                        interpolation=cv2.INTER_NEAREST)
            else:
                local_mask = np.zeros((flow.shape[0], flow.shape[1]), dtype=np.uint8)
        else:
            if raw_mask.size > 0:
                if raw_mask.shape[0] != flow.shape[0] or raw_mask.shape[1] != flow.shape[1]:
                    local_mask = cv2.resize(raw_mask, (flow.shape[1], flow.shape[0]),
                                            interpolation=cv2.INTER_NEAREST)
                else:
                    local_mask = raw_mask
            else:
                local_mask = np.zeros_like(flow[:, :, 0], dtype=np.uint8)

        flow_mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
        flow_ang = np.arctan2(flow[:, :, 1], flow[:, :, 0])

        mouse_flow_mag = flow_mag[local_mask == 255]
        mouse_flow_ang = flow_ang[local_mask == 255]
        u = flow[:, :, 0][local_mask == 255]
        v = flow[:, :, 1][local_mask == 255]

        if len(mouse_flow_mag) == 0:
            self.prev_gray = curr_gray
            return None

        # Direction statistics (entropy / coherence) only on strong flow pixels.
        mag_all = np.sqrt(u ** 2 + v ** 2)
        valid_mag = mag_all > 1e-6
        if int(np.sum(valid_mag)) > 0:
            u_valid = u[valid_mag]
            v_valid = v[valid_mag]
            mag_valid = mag_all[valid_mag]

            n_valid = int(mag_valid.shape[0])
            if n_valid >= 50:
                k = int(0.60 * (n_valid - 1))
                thr = float(np.partition(mag_valid, k)[k])
                strong = mag_valid >= max(1e-6, thr)
            else:
                strong = np.ones_like(mag_valid, dtype=bool)
            if int(np.sum(strong)) < 20:
                strong = np.ones_like(mag_valid, dtype=bool)

            u_s = u_valid[strong]
            v_s = v_valid[strong]
            mag_s = mag_valid[strong]

            u_norm = u_s / mag_s
            v_norm = v_s / mag_s
            r_val = float(np.sqrt(np.mean(u_norm) ** 2 + np.mean(v_norm) ** 2))
            flow_entropy = float(1.0 - r_val)

            mean_u = float(np.mean(u_s))
            mean_v = float(np.mean(v_s))
            mean_flow_mag = float(np.sqrt(mean_u ** 2 + mean_v ** 2))
            avg_individual_mag = float(np.mean(mag_s))
            coherence = float(mean_flow_mag / avg_individual_mag) \
                if avg_individual_mag > 1e-6 else 0.0
        else:
            flow_entropy = 1.0
            coherence = 0.0

        flow_mean_px_frame = float(np.mean(mouse_flow_mag))
        flow_max_px_frame = float(np.max(mouse_flow_mag))

        n = len(mouse_flow_mag)
        if n > 50:
            flow_p50_px_frame = float(np.partition(mouse_flow_mag, n // 2)[n // 2])
            flow_p90_px_frame = float(np.partition(mouse_flow_mag, int(n * 0.9))[int(n * 0.9)])
        else:
            sorted_mag = np.sort(mouse_flow_mag)
            flow_p50_px_frame = float(sorted_mag[n // 2]) if n > 0 else 0.0
            flow_p90_px_frame = float(sorted_mag[int(n * 0.9)]) if n > 0 else 0.0

        flow_std_px_frame = float(np.std(mouse_flow_mag))

        frame_rate = max(float(self.fps), 1e-6)
        flow_mean_mm_s = flow_mean_px_frame * self.pixel_to_mm * frame_rate
        flow_p90_mm_s = flow_p90_px_frame * self.pixel_to_mm * frame_rate
        flow_max_mm_s = flow_max_px_frame * self.pixel_to_mm * frame_rate

        self.prev_gray = curr_gray

        return {
            'flow_mean_px': flow_mean_px_frame,
            'flow_p50_px': flow_p50_px_frame,
            'flow_p90_px': flow_p90_px_frame,
            'flow_max_px': flow_max_px_frame,
            'flow_std_px': flow_std_px_frame,
            'flow_mean_mm_s': flow_mean_mm_s,
            'flow_p90_mm_s': flow_p90_mm_s,
            'flow_max_mm_s': flow_max_mm_s,
            'flow_entropy': float(flow_entropy),
            'coherence': float(coherence),
            'dominant_angle': float(np.mean(mouse_flow_ang)) if len(mouse_flow_ang) > 0 else 0.0,
        }


def create_static_background(video_path, num_frames=10, start_frame=0):
    """Median of ``num_frames`` grayscale frames as a static background."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray)
    cap.release()
    if len(frames) == 0:
        raise ValueError("Failed to read frames from video")
    return np.median(frames, axis=0).astype(np.uint8)


class FrameCachedBackgroundSubtractor:
    """Cache repeated threshold/static masks for the same frame."""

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
    def _array_key(array: Any) -> tuple[Any, ...]:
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
        logger.debug("Frame cache begin_frame failed; continuing without cache.",
                     exc_info=True)


def build_standard_processors(
    video_path,
    vision_config,
    *,
    static_frames=15,
    erosion_default=1,
    dilation_default=2,
    min_area_default=120,
    analysis_size=None,
    area_scale=1.0,
    morphology_scale=1.0,
):
    """Build the (bg_subtractor, morph_processor, detector) triple.

    Faithful port of MouseScope ``analysis_runtime.build_standard_processors``.
    ``vision_config`` keys: bg_method/gray_threshold/invert/static, erosion_*,
    dilation_*, min_area, max_area.
    """

    def _scaled_area(value, default):
        try:
            base = float(value if value is not None else default)
        except Exception:
            base = float(default)
        return max(1, int(round(base * max(float(area_scale or 1.0), 1e-6))))

    def _scaled_kernel(value, default):
        try:
            base = int(value if value is not None else default)
        except Exception:
            base = int(default)
        scaled = max(1, int(round(base * max(float(morphology_scale or 1.0), 1e-6))))
        if scaled > 1 and scaled % 2 == 0:
            scaled += 1
        return scaled

    bg_method = vision_config.get('bg_method', 'threshold')
    if bg_method == 'threshold':
        bg_subtractor = BackgroundSubtractor(
            method='threshold',
            threshold=vision_config.get('gray_threshold', 127),
            invert=vision_config.get('invert', False),
        )
    elif bg_method == 'static':
        bg = create_static_background(video_path, num_frames=static_frames)
        bg_rgb = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR) if len(bg.shape) == 2 else bg
        if analysis_size:
            target_w, target_h = int(analysis_size[0]), int(analysis_size[1])
            if target_w > 0 and target_h > 0 and \
                    (bg_rgb.shape[1], bg_rgb.shape[0]) != (target_w, target_h):
                bg_rgb = cv2.resize(bg_rgb, (target_w, target_h),
                                    interpolation=cv2.INTER_AREA)
        bg_subtractor = BackgroundSubtractor(method='static', static_bg=bg_rgb)
    else:
        bg_subtractor = BackgroundSubtractor(method=bg_method)

    bg_subtractor = enable_frame_cache(bg_subtractor)
    morph_processor = MorphologyProcessor(
        erosion_kernel=_scaled_kernel(vision_config.get('erosion_kernel'), 3),
        erosion_iterations=vision_config.get('erosion_iter', erosion_default),
        dilation_kernel=_scaled_kernel(vision_config.get('dilation_kernel'), 5),
        dilation_iterations=vision_config.get('dilation_iter', dilation_default),
    )
    detector = MouseDetector(
        min_area=_scaled_area(vision_config.get('min_area'), min_area_default),
        max_area=_scaled_area(vision_config.get('max_area'), 50000),
    )
    return bg_subtractor, morph_processor, detector
