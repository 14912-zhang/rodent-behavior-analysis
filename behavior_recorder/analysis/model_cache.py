# -*- coding: utf-8 -*-
"""Process-wide YOLO model cache for live analysis.

Loading an ultralytics model takes ~1-3 s, so the Record tab loads it once
(on the GUI thread, before recording starts) and reuses it across consecutive
recordings with the same weights file. Only one recording runs at a time, so a
single shared instance is never used concurrently.
"""

from __future__ import annotations

from typing import Dict

_CACHE: Dict[str, object] = {}  # {model_path: YOLO}
_WARMED = set()                 # ids of models already warmed up once


def get_model(model_path: str):
    """Return a cached YOLO model, loading it once per unique path.

    Raises ``ImportError`` if ultralytics is not installed, or ``OSError`` /
    any ultralytics error if the file cannot be loaded.
    """
    if model_path not in _CACHE:
        from ultralytics import YOLO
        _CACHE[model_path] = YOLO(model_path)
    return _CACHE[model_path]


def warmup_model(model, frame_size=(480, 640), conf: float = 0.25) -> None:
    """Run one throwaway inference so the first *recorded* frame is fast.

    The first YOLO call after loading weights initializes the inference backend
    (CUDA kernels / graph capture) and can take seconds. Live analysis runs
    detection inside the capture loop, so paying that cost after recording
    starts stalls the loop and silently drops the opening frames of a session.
    Doing it once here — while the Record tab still shows "Loading model…" —
    moves the cost before the recording and lets the first preview appear
    immediately.

    Best-effort: any failure (no GPU, unsupported task, empty frame) is
    swallowed; the real analysis call will surface problems later. Each model
    instance is warmed once per process, so repeat recordings pay nothing.
    """
    if id(model) in _WARMED:
        return
    _WARMED.add(id(model))
    try:
        import numpy as np
        h, w = (int(frame_size[0]) or 480), (int(frame_size[1]) or 640)
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        model(frame, conf=float(conf), verbose=False)
    except Exception:
        pass


def clear_model_cache() -> None:
    """Drop all cached models (called on app shutdown)."""
    _CACHE.clear()
    _WARMED.clear()
