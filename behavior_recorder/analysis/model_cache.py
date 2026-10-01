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


def get_model(model_path: str):
    """Return a cached YOLO model, loading it once per unique path.

    Raises ``ImportError`` if ultralytics is not installed, or ``OSError`` /
    any ultralytics error if the file cannot be loaded.
    """
    if model_path not in _CACHE:
        from ultralytics import YOLO
        _CACHE[model_path] = YOLO(model_path)
    return _CACHE[model_path]


def clear_model_cache() -> None:
    """Drop all cached models (called on app shutdown)."""
    _CACHE.clear()
