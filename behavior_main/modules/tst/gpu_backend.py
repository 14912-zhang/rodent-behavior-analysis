#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU acceleration backend for OpenCV CUDA operations.

Provides wrapper functions that transparently dispatch to GPU (cv2.cuda.*)
when available, falling back to CPU otherwise. Small ROIs skip GPU to avoid
upload/download overhead dominating compute savings.

All cv2.cuda access is confined to this module so that other files never
touch cv2.cuda directly — they only import wrapper functions from here.
"""

import cv2
import numpy as np
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Module-level GPU state
# ---------------------------------------------------------------------------

_cuda_available: bool = False
_cuda_device_count: int = 0
_device_name: Optional[str] = None
_MIN_ROI_AREA_FOR_GPU: int = 5000

# Cache for stateful CUDA objects
_farneback_cache: dict = {}


def _read_min_area_env() -> int:
    """Read MOUSESCOPE_GPU_MIN_AREA from environment, clamped to [1000, 50000]."""
    import os
    raw = os.environ.get('MOUSESCOPE_GPU_MIN_AREA', '')
    if raw:
        try:
            val = int(raw)
            return max(1000, min(50000, val))
        except ValueError:
            pass
    return 5000


_MIN_ROI_AREA_FOR_GPU = _read_min_area_env()


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def init_gpu() -> None:
    """Detect CUDA devices and initialize GPU context. Call once at startup."""
    global _cuda_available, _cuda_device_count, _device_name

    try:
        _cuda_device_count = cv2.cuda.getCudaEnabledDeviceCount()
    except Exception:
        _cuda_device_count = 0

    if _cuda_device_count > 0:
        try:
            cv2.cuda.setDevice(0)
            _cuda_available = True
            try:
                _device_name = cv2.cuda.DeviceInfo().name()
            except Exception:
                _device_name = f"CUDA Device 0"
            print(f"  - CUDA GPU: {_cuda_device_count} device(s) — {_device_name}")
        except Exception:
            _cuda_available = False
            _device_name = None
            print(f"  - CUDA GPU: detected but init failed — CPU-only mode")
    else:
        _cuda_available = False
        _device_name = None
        print(f"  - CUDA GPU: not available — CPU-only mode")


def is_gpu_available() -> bool:
    """Return True if CUDA GPU acceleration is active."""
    return _cuda_available


def should_use_gpu(width: int, height: int) -> bool:
    """Return True if an image of this size should use the GPU path."""
    if not _cuda_available:
        return False
    return (width * height) >= _MIN_ROI_AREA_FOR_GPU


def get_gpu_device_name() -> Optional[str]:
    """Return the detected GPU device name, or None."""
    return _device_name


def cleanup_gpu() -> None:
    """Release cached GPU resources. Call on shutdown or between analyses."""
    global _farneback_cache
    for obj in _farneback_cache.values():
        try:
            del obj
        except Exception:
            pass
    _farneback_cache.clear()
    try:
        cv2.cuda.Stream.Null().waitForCompletion()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# GPU operation wrappers — each falls back to CPU if GPU unavailable
# ---------------------------------------------------------------------------

def gpu_cvt_color(src: np.ndarray, code: int) -> np.ndarray:
    """GPU-accelerated cv2.cvtColor with CPU fallback."""
    if not _cuda_available:
        return cv2.cvtColor(src, code)
    try:
        gpu_src = cv2.cuda.GpuMat()
        gpu_src.upload(src)
        gpu_dst = cv2.cuda.cvtColor(gpu_src, code)
        result = gpu_dst.download()
        return result
    except Exception:
        return cv2.cvtColor(src, code)


def gpu_resize(
    src: np.ndarray,
    dsize: Tuple[int, int],
    fx: float = 0.0,
    fy: float = 0.0,
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """GPU-accelerated cv2.resize with CPU fallback."""
    if not _cuda_available:
        return cv2.resize(src, dsize, fx=fx, fy=fy, interpolation=interpolation)
    try:
        gpu_src = cv2.cuda.GpuMat()
        gpu_src.upload(src)
        gpu_dst = cv2.cuda.resize(gpu_src, dsize, fx=fx, fy=fy, interpolation=interpolation)
        result = gpu_dst.download()
        return result
    except Exception:
        return cv2.resize(src, dsize, fx=fx, fy=fy, interpolation=interpolation)


def gpu_threshold(
    src: np.ndarray, thresh: float, maxval: float, type: int
) -> Tuple[float, np.ndarray]:
    """GPU-accelerated cv2.threshold with CPU fallback."""
    if not _cuda_available:
        return cv2.threshold(src, thresh, maxval, type)
    try:
        gpu_src = cv2.cuda.GpuMat()
        gpu_src.upload(src)
        gpu_dst = cv2.cuda.threshold(gpu_src, thresh, maxval, type)[1]
        retval = gpu_dst.download()
        # Recompute retval on CPU (inexpensive) — CUDA threshold returns only the image
        cpu_ret = float(cv2.threshold(src, thresh, maxval, type)[0])
        return cpu_ret, retval
    except Exception:
        return cv2.threshold(src, thresh, maxval, type)


def gpu_absdiff(src1: np.ndarray, src2: np.ndarray) -> np.ndarray:
    """GPU-accelerated cv2.absdiff with CPU fallback."""
    if not _cuda_available:
        return cv2.absdiff(src1, src2)
    try:
        gpu1 = cv2.cuda.GpuMat()
        gpu1.upload(src1)
        gpu2 = cv2.cuda.GpuMat()
        gpu2.upload(src2)
        gpu_dst = cv2.cuda.absdiff(gpu1, gpu2)
        result = gpu_dst.download()
        return result
    except Exception:
        return cv2.absdiff(src1, src2)


def gpu_erode(
    src: np.ndarray, kernel: np.ndarray, iterations: int = 1
) -> np.ndarray:
    """GPU-accelerated cv2.erode with CPU fallback."""
    if not _cuda_available:
        return cv2.erode(src, kernel, iterations=iterations)
    try:
        gpu_src = cv2.cuda.GpuMat()
        gpu_src.upload(src)
        erode_filter = cv2.cuda.createMorphologyFilter(
            cv2.MORPH_ERODE, src.dtype, kernel, iterations=iterations
        )
        gpu_dst = erode_filter.apply(gpu_src)
        result = gpu_dst.download()
        return result
    except Exception:
        return cv2.erode(src, kernel, iterations=iterations)


def gpu_dilate(
    src: np.ndarray, kernel: np.ndarray, iterations: int = 1
) -> np.ndarray:
    """GPU-accelerated cv2.dilate with CPU fallback."""
    if not _cuda_available:
        return cv2.dilate(src, kernel, iterations=iterations)
    try:
        gpu_src = cv2.cuda.GpuMat()
        gpu_src.upload(src)
        dilate_filter = cv2.cuda.createMorphologyFilter(
            cv2.MORPH_DILATE, src.dtype, kernel, iterations=iterations
        )
        gpu_dst = dilate_filter.apply(gpu_src)
        result = gpu_dst.download()
        return result
    except Exception:
        return cv2.dilate(src, kernel, iterations=iterations)


def gpu_morphology_ex(
    src: np.ndarray, op: int, kernel: np.ndarray, iterations: int = 1
) -> np.ndarray:
    """GPU-accelerated cv2.morphologyEx with CPU fallback."""
    if not _cuda_available:
        return cv2.morphologyEx(src, op, kernel, iterations=iterations)
    try:
        gpu_src = cv2.cuda.GpuMat()
        gpu_src.upload(src)
        morph_filter = cv2.cuda.createMorphologyFilter(
            op, src.dtype, kernel, iterations=iterations
        )
        gpu_dst = morph_filter.apply(gpu_src)
        result = gpu_dst.download()
        return result
    except Exception:
        return cv2.morphologyEx(src, op, kernel, iterations=iterations)


def gpu_bitwise_and(
    src1: np.ndarray, src2: np.ndarray, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """GPU-accelerated cv2.bitwise_and with CPU fallback."""
    if not _cuda_available:
        return cv2.bitwise_and(src1, src2, mask=mask)
    try:
        gpu1 = cv2.cuda.GpuMat()
        gpu1.upload(src1)
        gpu2 = cv2.cuda.GpuMat()
        gpu2.upload(src2)
        gpu_mask = None
        if mask is not None:
            gpu_mask = cv2.cuda.GpuMat()
            gpu_mask.upload(mask)
        gpu_dst = cv2.cuda.bitwise_and(gpu1, gpu2, mask=gpu_mask)
        result = gpu_dst.download()
        return result
    except Exception:
        return cv2.bitwise_and(src1, src2, mask=mask)


def gpu_farneback_optical_flow(
    prev: np.ndarray,
    curr: np.ndarray,
    flow: Optional[np.ndarray],
    pyr_scale: float = 0.5,
    levels: int = 2,
    winsize: int = 15,
    iterations: int = 2,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
    flags: int = 0,
) -> np.ndarray:
    """GPU-accelerated Farneback optical flow with CPU fallback.

    Caches the cv2.cuda.FarnebackOpticalFlow object per parameter set to avoid
    re-creation overhead on every frame.
    """
    if not _cuda_available:
        return cv2.calcOpticalFlowFarneback(
            prev, curr, flow,
            pyr_scale=pyr_scale, levels=levels, winsize=winsize,
            iterations=iterations, poly_n=poly_n, poly_sigma=poly_sigma, flags=flags,
        )

    cache_key = (pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags)
    if cache_key not in _farneback_cache:
        _farneback_cache[cache_key] = cv2.cuda.FarnebackOpticalFlow.create(
            numLevels=levels,
            pyrScale=pyr_scale,
            winSize=winsize,
            numIters=iterations,
            polyN=poly_n,
            polySigma=poly_sigma,
            flags=flags,
        )

    try:
        gpu_prev = cv2.cuda.GpuMat()
        gpu_prev.upload(prev)
        gpu_curr = cv2.cuda.GpuMat()
        gpu_curr.upload(curr)
        gpu_flow = _farneback_cache[cache_key].calc(gpu_prev, gpu_curr, None)
        result = gpu_flow.download()
        return result
    except Exception:
        return cv2.calcOpticalFlowFarneback(
            prev, curr, flow,
            pyr_scale=pyr_scale, levels=levels, winsize=winsize,
            iterations=iterations, poly_n=poly_n, poly_sigma=poly_sigma, flags=flags,
        )
