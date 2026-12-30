# -*- coding: utf-8 -*-
"""Non-blocking recording thread: capture + write on a QThread.

The camera capture, ``cv2.VideoWriter`` writing, and disk-space checks all run
inside the thread; only throttled preview frames cross into the GUI via a
signal, so the UI never freezes during recording.

Key invariants (shared by subclasses via hooks):
- ``stop()`` sets a ``threading.Event`` that ``run()`` never clears, so a stop
  requested before or during startup is never lost.
- Before opening the writer, a short pre-roll measures the camera's *actual*
  delivered fps (for real captures) so the container fps is never blindly 30
  while the sensor only delivers 10 fps.
- Video frames are written on a wall-clock tick grid (``k / fps`` active
  seconds): brief read hiccups repeat the latest frame for missed ticks, so
  video duration equals active wall-clock recording time instead of drifting.
- ``writer.release()`` runs before ``state_changed("stopped")`` and before
  ``_emit_result_hook()`` (and therefore before ``QThread.finished``), so any
  consumer that receives ``session_finished`` or ``finished`` sees a finalized,
  playable MP4.

A ``frame_source`` callable may be injected instead of a real capture — used
by ``--test-source`` mode (``SyntheticFrameSource``) so the whole pipeline is
testable without hardware.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from camera.video_writer import create_video_writer


class RecordingThread(QThread):
    """Writes frames from a camera (or synthetic source) to an MP4 file."""

    preview_frame = pyqtSignal(np.ndarray)      # BGR frame, throttled
    frame_written = pyqtSignal(int)             # running frame count
    state_changed = pyqtSignal(str)             # 'recording'|'paused'|'stopped'|'error'
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    low_disk = pyqtSignal(str)                  # fired when space < threshold

    PREVIEW_INTERVAL = 0.033                    # ~30 previews/sec max
    DISK_CHECK_INTERVAL = 5.0                   # seconds
    HARD_STOP_MB = 50                           # kept for compatibility
    PREROLL_MEASURE_SEC = 0.5                   # camera rate measurement window
    CAMERA_FAIL_TIMEOUT = 2.0                   # consecutive read-failure tolerance (s)

    def __init__(self, video_capture, output_path: str,
                 width: int, height: int, fps: float,
                 fourcc: str = "auto",
                 low_disk_threshold_mb: int = 500,
                 frame_source: Optional[Callable[[], Optional[np.ndarray]]] = None,
                 arduino: Optional[object] = None,
                 write_timestamps: bool = True, parent=None) -> None:
        super().__init__(parent)
        self._cap = video_capture
        self._output_path = output_path
        self._width = int(width or 0)
        self._height = int(height or 0)
        self._fps = float(fps) if fps and float(fps) > 0 else 30.0
        self._fourcc = fourcc or "auto"
        self._threshold_mb = low_disk_threshold_mb
        self._frame_source = frame_source
        self._arduino = arduino       # optional ArduinoIO (duck-typed)
        self._write_timestamps = write_timestamps
        self._timestamp_log = None    # TimestampLog, opened inside run()
        self._stop_event = threading.Event()
        self._running = False
        self._recording = True     # False while paused
        self._stop_requested = False
        self._frames_written = 0
        self._finished_ok = False
        self._had_error = False
        self._session_started = False
        self._writer_opened = False
        self._codec_used = ""
        self._elapsed_sec = 0.0
        self._shutdown_done = False
        self._preroll_last_frame = None
        # Public read-only conveniences for callers (library registration).
        self.width = self._width
        self.height = self._height
        self.fps = self._fps

    # -- control -----------------------------------------------------------
    def stop(self) -> None:
        """Graceful stop: set sticky event; writer is released in run()."""
        self._stop_requested = True
        self._stop_event.set()
        self._running = False

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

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

    @property
    def elapsed_sec(self) -> float:
        """Active recording wall-clock seconds (excludes paused time)."""
        return self._elapsed_sec

    @property
    def codec_used(self) -> str:
        return self._codec_used

    def _read_frame(self):
        """Return one normalized BGR uint8 frame of writer size, or None."""
        if self._frame_source is not None:
            raw = self._frame_source()
        else:
            if self._cap is None:
                return None
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            raw = frame
        if isinstance(raw, tuple) and len(raw) == 2:
            ok, raw = raw
            if not ok:
                return None
        frame = raw
        if frame is None:
            return None
        try:
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            elif frame.ndim != 3 or frame.shape[2] != 3:
                return None
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            if frame.shape[1] != self._width or frame.shape[0] != self._height:
                if self._width <= 0 or self._height <= 0:
                    return None
                frame = cv2.resize(frame, (self._width, self._height))
            return frame
        except Exception:
            return None

    def _safe_read_frame(self):
        try:
            return self._read_frame()
        except Exception:
            return None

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

    # -- subclass extension hooks ------------------------------------------

    def _prepare_session(self) -> bool:
        """Validate geometry and resolve effective capture fps before writer open."""
        if self._width <= 0 or self._height <= 0:
            self._width = self._width if self._width > 0 else 640
            self._height = self._height if self._height > 0 else 480
        # Keep even dimensions (H.264 encoders require even sizes).
        self._width = max(2, self._width - (self._width % 2))
        self._height = max(2, self._height - (self._height % 2))
        self.width = self._width
        self.height = self._height
        self._measure_capture_fps()
        self.fps = self._fps
        return True

    def _measure_capture_fps(self) -> None:
        """Measure real frame delivery rate on real cameras and adjust fps.

        DirectShow ``CAP_PROP_FPS`` is often just the requested value while the
        camera actually streams at 10 fps (e.g. YUY2 bandwidth cap).  Stamping
        10 delivered frames/s into a 30 fps container makes a 3x-too-short
        video.  When measured delivery is far below requested, record at the
        measured fps; when it is close to requested, keep the requested fps —
        the wall-clock tick loop keeps duration exact via catch-up ticks.
        """
        self._preroll_last_frame = None
        if self._frame_source is not None or self._cap is None:
            return
        target_fps = float(self._fps or 30.0)
        try:
            # Flush initial stale/buffered frames from pre-start streaming.
            for _ in range(3):
                if self._stop_event.is_set():
                    return
                f = self._safe_read_frame()
                if f is not None:
                    self._preroll_last_frame = f
            t0 = time.monotonic()
            count = 0
            while (time.monotonic() - t0) < self.PREROLL_MEASURE_SEC \
                    and not self._stop_event.is_set():
                f = self._safe_read_frame()
                if f is not None:
                    count += 1
                    self._preroll_last_frame = f
            dt = time.monotonic() - t0
            measured = (count / dt) if (count > 0 and dt > 0) else 0.0
        except Exception:
            measured = 0.0

        if measured <= 0:
            self.log.emit(
                "Camera pre-roll produced no measurable frames; will keep "
                f"retrying capture at {target_fps:.0f} fps.")
            self._fps = target_fps
            return

        if measured < 0.8 * target_fps:
            eff = float(max(2, min(120, int(round(measured)))))
            self._fps = eff
            self.log.emit(
                f"Warning: camera delivers {measured:.1f} fps (requested "
                f"{target_fps:.0f} fps; negotiated fourcc/fps limit, YUY2 "
                "bandwidth cap, or low-light exposure). Recording at "
                f"{eff:.0f} fps so video duration and playback speed match "
                "real time. Consider 640x480 or brighter lighting.")
        else:
            self._fps = target_fps

    def _on_written_frame(self, frame_index: int, frame) -> None:
        """Hook called after each frame is written (0-based video frame index)."""

    def _preview_frame_for(self, frame) -> np.ndarray:
        """Build the preview image (base: raw frame; live: overlay copy)."""
        return frame

    def _capture_loop_ended(self) -> None:
        """Hook run first in finally to freeze helper analysis side effects."""

    def _close_extra_sidecars(self) -> None:
        """Hook called immediately after capture ends to close extra CSVs."""

    def _teardown_analysis(self) -> None:
        """Hook run AFTER writer release to stop/join analysis and post-process."""

    def _emit_result_hook(self) -> None:
        """Hook run after all teardown, just before QThread.finished is emitted."""

    # -- capture + write loop ----------------------------------------------

    def _capture_write_loop(self, writer) -> None:
        fps = float(self._fps or 30.0)
        tick_dt = 1.0 / fps
        last_frame = self._preroll_last_frame
        start_mono = None       # monotonic origin of active recording time
        paused_since = None
        fail_since = None
        fail_notice_sent = False
        last_preview = 0.0
        last_disk_check = time.monotonic()
        k = self._frames_written

        # Initial disk check (clean stop before writing if already below limit).
        if not self._check_disk_space(initial=True):
            return

        while not self._stop_event.is_set():
            if not self._recording:
                if paused_since is None:
                    paused_since = time.monotonic()
                self._stop_event.wait(0.03)
                continue

            now_m = time.monotonic()
            if paused_since is not None:
                if start_mono is not None:
                    start_mono += (now_m - paused_since)
                paused_since = None

            frame = self._safe_read_frame()
            if frame is not None:
                last_frame = frame
                fail_since = None
                fail_notice_sent = False
                if start_mono is None:
                    start_mono = time.monotonic()
                    # Account for time already spent after first frame read.
            else:
                if fail_since is None:
                    fail_since = time.monotonic()
                    if last_frame is not None:
                        self.log.emit(
                            "Camera read missed a frame; retrying without "
                            "stopping the recording…")
                elif time.monotonic() - fail_since >= self.CAMERA_FAIL_TIMEOUT:
                    self._had_error = True
                    self.error.emit(
                        "Camera disconnected or frame read failed for over "
                        f"{self.CAMERA_FAIL_TIMEOUT:.0f}s — recording stopped. "
                        "Partial file preserved.")
                    break

            if start_mono is None:
                # No frame has ever arrived yet; start_mono begins at first frame.
                self._stop_event.wait(0.02)
                if time.monotonic() - fail_since >= self.CAMERA_FAIL_TIMEOUT:
                    self._had_error = True
                    self.error.emit(
                        "Camera did not deliver a frame — recording stopped.")
                    break
                continue

            # Write every due tick on the wall-clock schedule.  If a read or
            # encode briefly stalled, catch-up writes keep video time == real time.
            write_ok = True
            while not self._stop_event.is_set():
                elapsed = time.monotonic() - start_mono
                if (k * tick_dt) > (elapsed + 1e-6):
                    break
                try:
                    writer.write(last_frame)
                    opened = writer.isOpened()
                except Exception:
                    opened = False
                if not opened:
                    self._had_error = True
                    self.error.emit(
                        "Video writer failed (codec/disk error) — recording "
                        "stopped. Partial file preserved.")
                    write_ok = False
                    break
                frame_index = k
                k += 1
                self._frames_written = k
                self._elapsed_sec = time.monotonic() - start_mono
                self.frame_written.emit(self._frames_written)
                self._log_frame_timestamp()
                try:
                    self._on_written_frame(frame_index, last_frame)
                except Exception:
                    pass
            if not write_ok or self._stop_event.is_set():
                break

            now = time.monotonic()
            if last_frame is not None and now - last_preview >= self.PREVIEW_INTERVAL:
                last_preview = now
                try:
                    disp = self._preview_frame_for(last_frame)
                    if disp is not None:
                        self.preview_frame.emit(disp)
                except Exception:
                    pass

            if now - last_disk_check >= self.DISK_CHECK_INTERVAL:
                last_disk_check = now
                if not self._check_disk_space():
                    break

            # Sleep precisely until the next due tick (or brief yield while
            # catching up).  Event.wait returns immediately on stop().
            next_tick_rel = k * tick_dt
            wait_s = next_tick_rel - (time.monotonic() - start_mono)
            if wait_s > 0:
                self._stop_event.wait(wait_s)

        if start_mono is not None and self._recording:
            self._elapsed_sec = max(self._elapsed_sec, time.monotonic() - start_mono)

    def _check_disk_space(self, initial: bool = False) -> bool:
        """Return True to continue; stop cleanly below free-space threshold."""
        threshold = int(self._threshold_mb or 500)
        try:
            out_dir = os.path.dirname(os.path.abspath(self._output_path)) or "."
            free_mb = shutil.disk_usage(out_dir).free // (1024 * 1024)
        except OSError:
            return True
        if free_mb < threshold:
            self.low_disk.emit(
                f"Low disk space: {free_mb} MB free (threshold {threshold} MB). "
                "Stopping cleanly and keeping the partial file.")
            self._had_error = True
            self.error.emit(
                f"Disk space below {threshold} MB ({free_mb} MB free) — "
                "recording stopped cleanly. Partial file preserved.")
            return False
        return True

    # -- main QThread entry ------------------------------------------------

    def run(self) -> None:
        writer = None
        ttl_started = False
        try:
            if self._stop_event.is_set():
                return
            try:
                prepared = self._prepare_session()
            except Exception as exc:
                self._had_error = True
                self.error.emit(f"Recording setup failed: {exc}")
                self.state_changed.emit("error")
                return
            if not prepared or self._stop_event.is_set():
                if not prepared:
                    self._had_error = True
                    self.state_changed.emit("error")
                return

            writer, codec = create_video_writer(
                self._output_path, self._fps, self._width, self._height,
                fourcc=self._fourcc)
            self._codec_used = codec
            if writer is None:
                self._had_error = True
                self.error.emit(
                    f"Cannot initialize video writer for {self._output_path}.")
                self.state_changed.emit("error")
                return
            self._writer_opened = True
            if codec and codec != "avc1":
                self.log.emit(
                    f"Warning: using fallback codec {codec} because H.264 "
                    "could not be opened; Windows Media Player may not play it.")

            self._open_timestamp_log()
            self._ttl_start()
            ttl_started = True
            self._session_started = True
            self._running = True
            self.state_changed.emit("recording")
            self.log.emit(
                f"Recording started ({self._width}x{self._height} @ "
                f"{self._fps:.2f} fps, {codec}) -> "
                f"{os.path.basename(self._output_path)}")

            self._capture_write_loop(writer)
        except Exception as exc:
            self._had_error = True
            try:
                self.error.emit(f"Recording stopped due to internal error: {exc}")
            except Exception:
                pass
        finally:
            self._running = False
            # Freeze analysis/TTL side effects from worker helpers FIRST so
            # nothing (e.g. NOR D9 level) is set after _ttl_stop() resets it.
            self._safe_step(self._capture_loop_ended)
            # Order matters: writer is released first so MP4 moov is finalized
            # before any slow analysis teardown or result signal.
            self._safe_step(lambda: self._shutdown_writer(writer, ttl_started))
            self._safe_step(self._close_extra_sidecars)
            self._safe_step(self._teardown_analysis)
            self._finished_ok = (not self._had_error and self._frames_written > 0)
            self._safe_step(self._remove_empty_output_if_unused)
            self._safe_step(lambda: self.state_changed.emit("stopped"))
            self._safe_step(lambda: self.log.emit(
                f"Recording finished: {self._frames_written} frames written "
                f"({self._elapsed_sec:.2f}s active, codec {self._codec_used or '-'})."))
            # session_finished (if any) is emitted AFTER writer.release() and
            # before QThread.finished -> UI gets results before finalizing.
            self._safe_step(self._emit_result_hook)

    def _safe_step(self, fn) -> None:
        try:
            fn()
        except Exception:
            pass

    def _shutdown_writer(self, writer, ttl_started: bool) -> None:
        self._close_timestamp_log()
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        if self._cap is not None and self._frame_source is None:
            try:
                self._cap.release()
            except Exception:
                pass
        if ttl_started:
            self._ttl_stop()

    def _remove_empty_output_if_unused(self) -> None:
        if self._frames_written > 0:
            return
        try:
            if os.path.isfile(self._output_path) and os.path.getsize(self._output_path) == 0:
                os.remove(self._output_path)
        except OSError:
            pass
