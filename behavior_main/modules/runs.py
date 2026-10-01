# -*- coding: utf-8 -*-
"""Shared run-length helpers for the behavioral modules.

Both the TST minimum-duration filter (``modules.tst.analyzer``) and the FST
metric derivation (``modules.fst.analyzer``) need the same convention for
splitting a per-frame boolean series into *runs* (contiguous episodes), so the
splitter lives here once, importable as ``from ..runs import split_runs``.
"""

from __future__ import annotations

from typing import Any, Dict, List


def split_runs(rows: List[Dict[str, Any]], fps: float, gap_factor: float = 1.5,
               value_key: str = "is_struggling") -> List[Dict[str, Any]]:
    """Split time-ordered ``rows`` into runs of equal boolean ``value_key``.

    A run boundary occurs when the value flips OR the inter-row time gap
    exceeds ``gap_factor / fps``. The gap rule mirrors the frozen legacy TST
    tracker, which resets its state continuity (``last_state = None``) whenever
    a frame is undetected: consecutive detected rows are ``1/fps`` apart (no
    break), one undetected frame in between makes ``2/fps`` (break).

    ``rows`` must be sorted by time. Each returned run is::

        {'rows': [...], 'value': bool, 'duration_s': len(rows)/fps,
         'start_time': first row time, 'end_time': last row time}

    ``duration_s`` uses the frame-count convention ``len(rows)/fps`` (matches
    how the legacy tracker computes immobility time from frame counts).
    """
    fps = float(fps or 30.0)
    if not rows:
        return []
    gap_threshold = gap_factor / fps
    runs: List[Dict[str, Any]] = []
    current: List[Dict[str, Any]] = []
    current_value: Any = None
    prev_time: float = None
    for row in rows:
        value = bool(row.get(value_key, False))
        t = float(row.get("time", 0.0) or 0.0)
        if (current and value != current_value) or (
            prev_time is not None and (t - prev_time) > gap_threshold
        ):
            runs.append(_make_run(current, value_key, fps))
            current = []
        current.append(row)
        current_value = value
        prev_time = t
    if current:
        runs.append(_make_run(current, value_key, fps))
    return runs


def _make_run(rows: List[Dict[str, Any]], value_key: str,
              fps: float) -> Dict[str, Any]:
    value = bool(rows[0].get(value_key, False)) if rows else False
    return {
        "rows": rows,
        "value": value,
        "duration_s": len(rows) / fps,
        "start_time": float(rows[0].get("time", 0.0) or 0.0),
        "end_time": float(rows[-1].get("time", 0.0) or 0.0),
    }
