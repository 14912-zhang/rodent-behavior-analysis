# -*- coding: utf-8 -*-
"""Live-analysis recording thread: capture + write + real-time paradigm analysis.

Subclasses :class:`~camera.recording_thread.RecordingThread` and overrides only
``run()``, so it inherits the frame-source injection (``--test-source``
synthetic mode), pause/resume/stop, frame counting, disk-space checks, and the
writer/capture teardown — then adds the paradigm analysis steps on top:

- the YOLO model is pre-loaded by the caller (``analysis/model_cache``) and
  passed in, so no inference delay happens after recording starts;
- every ``detection_stride``-th captured frame goes through the paradigm's
  ``detect`` -> ``ingest`` glue into its analyzer;
- the throttled preview frame is the paradigm's ``draw_overlay`` (zones +
  current position + recent trail), i.e. the user sees the analysis live;
- every ``metrics_interval`` seconds a ``metrics_ready`` snapshot is emitted;
- when the recording stops, a paradigm ``*VideoResult`` is built and emitted
  via ``session_finished`` so results are ready in-tab without re-analysis.
"""

from __future__ import annotations

import os
import shutil
import time

import cv2
from PyQt5.QtCore import pyqtSignal

from camera.recording_thread import RecordingThread


class LiveAnalysisThread(RecordingThread):
    """Capture + write + live paradigm analysis in one QThread."""

    # Inherits preview_frame(np.ndarray), frame_written(int), state_changed(str),
    # log(str), error(str), low_disk(str) from RecordingThread.
    metrics_ready = pyqtSignal(object)          # dict from metrics.to_dict()
    session_finished = pyqtSignal(object, str)  # VideoResult, video_path

    def __init__(self, video_capture, output_path: str, width: int, height: int,
                 fps: float, spec, roi_payload, model, confidence: float,
                 detection_stride: int = 1, metrics_interval: float = 0.5,
                 fourcc: str = "mp4v",
                 low_disk_threshold_mb: int = 500,
                 frame_source=None, arduino=None, parent=None) -> None:
        super().__init__(video_capture, output_path, width, height, fps,
                         fourcc=fourcc,
                         low_disk_threshold_mb=low_disk_threshold_mb,
                         frame_source=frame_source, arduino=arduino, parent=parent)
        self._spec = spec
        self._roi_payload = roi_payload
        self._model = model
        self._confidence = confidence
        self._stride = max(1, int(detection_stride))
        self._metrics_interval = max(0.1, float(metrics_interval))
        self._state = {}        # per-session state passed to spec.detect()
        self.result = None      # *VideoResult, read by the Record tab after finish
        # Last D9 exploration level sent to the Arduino (drives level-mode TTL).
        self._prev_exploring = None

    def _ttl_stop(self) -> None:
        """Recording ended: D8 stop pulse, and drop D9 to LOW so the NOR
        exploration level can never be left high after a session."""
        super()._ttl_stop()
        try:
            if self._arduino is not None:
                self._arduino.set_exploring(False)
        except Exception:
            pass

    def run(self) -> None:
        writer = None
        had_error = False
        try:
            if self._model is None:
                self.error.emit("Live analysis unavailable: model not loaded.")
                self.state_changed.emit("error")
                return

            frame_shape = (self._height, self._width)
            roi = self._spec.build_live_roi(
                self._roi_payload, self._output_path, frame_shape)
            if roi is None:
                self.error.emit(
                    "Live analysis unavailable: ROI is not calibrated.")
                self.state_changed.emit("error")
                return
            analyzer = self._spec.make_analyzer(roi, self._fps)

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
            self.log.emit(
                f"Recording started (live analysis: {self._spec.id}) -> "
                f"{os.path.basename(self._output_path)}")
            self._open_timestamp_log()
            self._ttl_start()

            nor_hint_sent = False
            last_preview = 0.0
            last_metrics = 0.0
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
                    had_error = True
                    break

                writer.write(frame)
                if not writer.isOpened():
                    self.error.emit(
                        "Video writer failed (codec/disk error) — recording stopped. "
                        "Partial file preserved.")
                    had_error = True
                    break

                self._frames_written += 1
                self.frame_written.emit(self._frames_written)
                self._log_frame_timestamp()

                # Live detection + ingestion on the configured stride.
                if self._frames_written % self._stride == 0:
                    det = self._spec.detect(
                        self._model, frame, roi, self._confidence, self._state)
                    if det is not None:
                        ts = self._frames_written / self._fps
                        self._spec.ingest(
                            analyzer, self._frames_written, ts,
                            det["x"], det["y"], det["conf"])
                        # D9 NOR-exploration level: HIGH while the nose is
                        # inside an object zone, LOW otherwise. Transition-only
                        # sends; the level holds while detections are missed.
                        if (self._arduino is not None
                                and self._spec.is_exploring is not None):
                            try:
                                exploring = self._spec.is_exploring(
                                    roi, det["x"], det["y"])
                            except Exception:
                                exploring = None
                            if (exploring is not None
                                    and exploring != self._prev_exploring):
                                self._arduino.set_exploring(exploring)
                                self._prev_exploring = exploring
                    elif (self._spec.id == "nor" and not nor_hint_sent
                          and self._frames_written >= self._stride):
                        nor_hint_sent = True
                        self.log.emit(
                            "Hint: NOR live analysis needs a keypoint/pose "
                            "model (no detections so far).")

                now = time.monotonic()
                if now - last_preview >= self.PREVIEW_INTERVAL:
                    last_preview = now
                    # Overlay on a copy so the recorded frame is never mutated.
                    display = self._spec.draw_overlay(
                        frame.copy(), roi, analyzer)
                    self.preview_frame.emit(display)

                if now - last_metrics >= self._metrics_interval:
                    last_metrics = now
                    try:
                        self.metrics_ready.emit(
                            analyzer.calculate_metrics().to_dict())
                    except Exception:
                        pass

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
                            had_error = True
                            break
                    except OSError:
                        pass

            self._finished_ok = True

            # Build the session result and hand it to the UI before teardown,
            # so results are ready the moment the recording finalizes.
            status = "partial" if had_error else "completed"
            result = self._spec.build_result(
                self._output_path, os.path.basename(self._output_path),
                analyzer, status)
            self.result = result
            self.session_finished.emit(result, self._output_path)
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
