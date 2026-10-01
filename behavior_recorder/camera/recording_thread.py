# -*- coding: utf-8 -*-
"""Non-blocking recording thread: capture + write on a QThread.

The camera capture, ``cv2.VideoWriter`` writing, and disk-space checks all run
inside the thread; only throttled preview frames cross into the GUI via a
signal, so the UI never freezes during recording.

A ``frame_source`` callable may be injected instead of a real capture — used
by ``--test-source`` mode (``SyntheticFrameSource``) so the whole pipeline is
testable without hardware.
"""

from __future__ import annotations

import os
import shutil
import time
from typing import Callable, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal


class RecordingThread(QThread):
    """Writes frames from a camera (or synthetic source) to an MP4 file."""

    preview_frame = pyqtSignal(np.ndarray)      # BGR frame, throttled
    frame_written = pyqtSignal(int)             # running frame count
    state_changed = pyqtSignal(str)             # 'recording'|'paused'|'stopped'|'error'
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    low_disk = pyqtSignal(str)                  # fired once when space < threshold

    PREVIEW_INTERVAL = 0.033                    # ~30 previews/sec max
    DISK_CHECK_INTERVAL = 5.0                   # seconds
    HARD_STOP_MB = 50                           # stop below this much free space

    def __init__(self, video_capture, output_path: str,
                 width: int, height: int, fps: float,
                 fourcc: str = "mp4v",
                 low_disk_threshold_mb: int = 500,
                 frame_source: Optional[Callable[[], Optional[np.ndarray]]] = None,
                 arduino: Optional[object] = None,
                 write_timestamps: bool = True, parent=None) -> None:
        super().__init__(parent)
        self._cap = video_capture
        self._output_path = output_path
        self._width = width
        self._height = height
        self._fps = fps
        self._fourcc = fourcc
        self._threshold_mb = low_disk_threshold_mb
        self._frame_source = frame_source
        self._arduino = arduino       # optional ArduinoIO (duck-typed)
        self._write_timestamps = write_timestamps
        self._timestamp_log = None    # TimestampLog, opened inside run()
        self._running = False
        self._recording = True     # False while paused
        self._frames_written = 0
        self._finished_ok = False
        # Public read-only conveniences for callers (library registration).
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)

    # -- control -----------------------------------------------------------
    def stop(self) -> None:
        """Graceful stop: flag the loop to exit; writer is released in run()."""
        self._running = False

    def pause(self) -> None:
        self._recording = False

    def resume(self) -> None:
        self._recording = True

    @property
    def frames_written(self) -> int:
        return self._frames_written

    @property
    def finished_ok(self) -> bool:
        return self._finished_ok

    def _read_frame(self):
        """Return one BGR frame or ``None`` on failure."""
        if self._frame_source is not None:
            return self._frame_source()
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        # Force the writer's expected size (some cameras report odd sizes).
        if frame.shape[1] != self._width or frame.shape[0] != self._height:
            frame = cv2.resize(frame, (self._width, self._height))
        return frame

    # -- Arduino TTL hooks (no-ops when no Arduino is attached) ------------
    # Timing happens on the Arduino (pulse) so these never block; a device
    # that vanishes mid-session never raises out of the recording loop.

    def _ttl_start(self) -> None:
        try:
            if self._arduino is not None:
                self._arduino.recording_started()
        except Exception:
            pass

    def _ttl_stop(self) -> None:
        try:
            if self._arduino is not None:
                self._arduino.recording_stopped()
        except Exception:
            pass

    # -- per-frame timestamp sidecar (no-op when disabled or on failure) ---
    # Writes <video>.timestamps.csv so the recording can be aligned with an
    # external acquisition system afterwards. Like the TTL hooks, a failure
    # here is swallowed: it must never interrupt a recording.

    def _open_timestamp_log(self) -> None:
        if not self._write_timestamps:
            return
        try:
            from camera.session_log import TimestampLog
            self._timestamp_log = TimestampLog(self._output_path, self._fps)
        except Exception:
            self._timestamp_log = None

    def _log_frame_timestamp(self) -> None:
        if self._timestamp_log is None:
            return
        try:
            self._timestamp_log.write_frame(self._frames_written)
        except Exception:
            pass

    def _close_timestamp_log(self) -> None:
        if self._timestamp_log is None:
            return
        try:
            self._timestamp_log.close()
        except Exception:
            pass
        self._timestamp_log = None

    def run(self) -> None:
        writer = None
        try:
            writer = cv2.VideoWriter(
                self._output_path,
                cv2.VideoWriter_fourcc(*self._fourcc),
                self._fps, (self._width, self._height))
            if not writer.isOpened():
                self.error.emit(
                    f"Cannot initialize video writer for {self._output_path}.")
                self.state_changed.emit("error")
                return

            self._running = True
            self.state_changed.emit("recording")
            self.log.emit(f"Recording started -> {os.path.basename(self._output_path)}")
            self._open_timestamp_log()
            self._ttl_start()

            last_preview = 0.0
            last_disk_check = time.monotonic()
            disk_warned = False

            while self._running:
                if not self._recording:
                    self.msleep(30)
                    continue

                frame = self._read_frame()
                if frame is None:
                    self.error.emit(
                        "Camera disconnected or frame read failed — recording stopped. "
                        "Partial file preserved.")
                    break

                # VideoWriter.write() is a void binding (returns None), so a
                # per-frame return code cannot signal disk-full here. Detect a
                # full disk via free-space checks below, and verify the writer
                # still reports open before continuing.
                writer.write(frame)
                if not writer.isOpened():
                    self.error.emit(
                        "Video writer failed (codec/disk error) — recording stopped. "
                        "Partial file preserved.")
                    break

                self._frames_written += 1
                self.frame_written.emit(self._frames_written)
                self._log_frame_timestamp()

                now = time.monotonic()
                if now - last_preview >= self.PREVIEW_INTERVAL:
                    last_preview = now
                    self.preview_frame.emit(frame)

                if now - last_disk_check >= self.DISK_CHECK_INTERVAL:
                    last_disk_check = now
                    try:
                        free = shutil.disk_usage(
                            os.path.dirname(self._output_path)).free
                        free_mb = free // (1024 * 1024)
                        if not disk_warned and free_mb < self._threshold_mb:
                            disk_warned = True
                            self.low_disk.emit(
                                f"Low disk space: {free_mb} MB free. "
                                "Recording continues; ensure enough space.")
                        if free_mb < self.HARD_STOP_MB:
                            self.error.emit(
                                "Disk full — recording stopped. Partial file preserved.")
                            break
                    except OSError:
                        pass

            self._finished_ok = True
        finally:
            if writer is not None:
                writer.release()
            if self._cap is not None and self._frame_source is None:
                try:
                    self._cap.release()
                except Exception:
                    pass
            self._close_timestamp_log()
            self._ttl_stop()
            self.state_changed.emit("stopped")
            self.log.emit(
                f"Recording finished: {self._frames_written} frames written.")
