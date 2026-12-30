# -*- coding: utf-8 -*-
"""Per-frame recording timestamp log — the video's wall-clock cross-reference.

While a recording runs, :class:`TimestampLog` writes one CSV row per *written*
frame so the resulting video can be aligned with an external acquisition system
(electrophysiology, DAQ, the Arduino TTL pulses) after the fact:

    frame,time_sec,wall_clock,fps
    1,0.033,"2026-09-30 15:30:45.123",30.0
    2,0.067,"2026-09-30 15:30:45.156",30.0

``time_sec`` is the frame's position in the video (``frame / fps``). Frames are
**1-based**: CSV ``frame=1`` is the video file's frame 0, and offline analyzers
are 0-based, so a consumer indexing the video directly must subtract 1.
``wall_clock`` is the host's local time when the frame was *written* (after
capture and encode), not the camera exposure instant. Paused frames are never
read, so they never appear — a pause shows up as a jump in ``wall_clock``
between two adjacent rows, and ``time_sec`` stays continuous with the video's
own timeline. Use ``wall_clock`` (not ``time_sec``) when aligning with an
external acquisition system, because live analysis can drop frames and then the
video timeline runs slower than real time.

Rows are buffered and flushed every ``FLUSH_EVERY`` frames (~2 s at 30 fps) so a
recording that dies mid-session (camera unplugged, disk full, power loss) still
leaves almost all of its timestamps on disk, without paying a disk write inside
the capture loop.

Every method swallows its exceptions, matching the Arduino TTL hooks in
``camera/recording_thread.py``: a CSV problem must never interrupt a recording.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime
from typing import List, Optional

TIMESTAMPS_SUFFIX = ".timestamps.csv"
HEADER = ["frame", "time_sec", "wall_clock", "fps"]
FLUSH_EVERY = 60            # rows buffered before hitting the disk


def timestamp_path_for(video_path: str) -> str:
    """Sidecar path for a video: ``NOR_20260930_153045.mp4`` -> ``..._153045.timestamps.csv``."""
    stem, _ = os.path.splitext(video_path)
    return stem + TIMESTAMPS_SUFFIX


class TimestampLog:
    """Append-only per-frame timestamp CSV for one recording session."""

    def __init__(self, video_path: str, fps: float,
                 flush_every: int = FLUSH_EVERY) -> None:
        self.path = timestamp_path_for(video_path)
        self._fps = float(fps) if fps and fps > 0 else 30.0
        self._flush_every = max(1, int(flush_every))
        self._rows: List[list] = []
        self._file = None
        self._writer: Optional[csv.writer] = None
        self._failed = False
        self._open()

    # -- lifecycle ---------------------------------------------------------

    def _open(self) -> None:
        try:
            self._file = open(self.path, "w", encoding="utf-8", newline="")
            self._writer = csv.writer(self._file)
            self._writer.writerow(HEADER)
            self._file.flush()
        except Exception:
            self._failed = True
            self._file = None
            self._writer = None

    def close(self) -> None:
        """Flush whatever is buffered and close. Safe to call more than once."""
        self._flush()
        try:
            if self._file is not None:
                self._file.close()
        except Exception:
            pass
        self._file = None
        self._writer = None

    # -- writing -----------------------------------------------------------

    def write_frame(self, frame_index: int) -> None:
        """Record one written frame (1-based, matching the video's frame order)."""
        if self._failed or self._writer is None:
            return
        try:
            self._rows.append([
                int(frame_index),
                round(frame_index / self._fps, 4),
                datetime.now().isoformat(sep=" ", timespec="milliseconds"),
                round(self._fps, 3),
            ])
            if len(self._rows) >= self._flush_every:
                self._flush()
        except Exception:
            self._failed = True

    def _flush(self) -> None:
        if not self._rows or self._writer is None:
            return
        try:
            self._writer.writerows(self._rows)
            self._file.flush()
        except Exception:
            self._failed = True
        finally:
            self._rows = []
