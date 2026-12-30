# -*- coding: utf-8 -*-
"""Live-analysis recording thread: capture + write + real-time paradigm analysis.

Subclasses :class:`~camera.recording_thread.RecordingThread` and reuses its
wall-clock-paced capture/write loop and teardown ordering:

- camera capture, ``VideoWriter.write`` and timestamp logging stay in this
  QThread, paced on the wall clock so video duration equals active recording
  time (never compressed to 1/3 when inference is slower than 30 fps);
- YOLO ``detect`` + ``ingest`` and D9 exploration TTL transitions run on one
  dedicated background inference thread fed by a size-1 latest-frame slot, so
  slow inference never blocks frame capture or video writing, and inference
  results are always ingested in monotonic video-frame order;
- the YOLO model is pre-loaded and warmed by the caller
  (``analysis/model_cache``) before this thread starts;
- ``writer.release()`` finishes BEFORE ``session_finished`` is emitted (and
  before ``QThread.finished``), so consumers always see a finalized MP4.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from typing import Optional

import numpy as np
from PyQt5.QtCore import pyqtSignal

from camera.recording_thread import RecordingThread


class LiveAnalysisThread(RecordingThread):
    """Capture + write in QThread + live paradigm analysis on worker thread."""

    metrics_ready = pyqtSignal(object)          # dict from metrics.to_dict()
    session_finished = pyqtSignal(object, str)  # VideoResult, video_path

    def __init__(self, video_capture, output_path: str, width: int, height: int,
                 fps: float, spec, roi_payload, model, confidence: float,
                 detection_stride: int = 1, metrics_interval: float = 0.5,
                 fourcc: str = "auto",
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
        self._roi = None
        self._analyzer = None
        self._analyzer_lock = threading.Lock()
        self._analysis_queue: "queue.Queue" = queue.Queue(maxsize=1)
        self._analysis_stop = threading.Event()
        self._analysis_thread: Optional[threading.Thread] = None
        self._last_metrics = 0.0
        self._last_analysis_err_log = 0.0
        self._prev_exploring = None
        self._nor_hint_sent = False
        self._analysis_submitted = 0
        self._analysis_completed = 0
        self._analysis_skipped = 0

    # -- Arduino TTL --------------------------------------------------------

    def _ttl_stop(self) -> None:
        """Recording ended: D8 stop pulse, and drop D9 LOW so NOR exploration
        level can never be left high after a session."""
        super()._ttl_stop()
        try:
            if self._arduino is not None:
                self._arduino.set_exploring(False)
        except Exception:
            pass

    # -- lifecycle hooks from RecordingThread ------------------------------

    def _prepare_session(self) -> bool:
        if self._model is None:
            self.error.emit("Live analysis unavailable: model not loaded.")
            return False
        if not super()._prepare_session():
            return False
        if self._stop_event.is_set():
            return False
        frame_shape = (self._height, self._width)
        try:
            roi = self._spec.build_live_roi(
                self._roi_payload, self._output_path, frame_shape)
        except Exception as exc:
            self.error.emit(f"Live analysis ROI error: {exc}")
            return False
        if roi is None:
            self.error.emit("Live analysis unavailable: ROI is not calibrated.")
            return False
        self._roi = roi
        try:
            self._analyzer = self._spec.make_analyzer(roi, self._fps)
        except Exception as exc:
            self.error.emit(f"Live analyzer init failed: {exc}")
            return False

        self._analysis_queue = queue.Queue(maxsize=1)
        self._analysis_stop = threading.Event()
        self._last_metrics = time.monotonic()
        self._analysis_thread = threading.Thread(
            target=self._analysis_main,
            name=f"live-analysis-{getattr(self._spec, 'id', 'paradigm')}",
            daemon=True)
        self._analysis_thread.start()
        return True

    def _on_written_frame(self, frame_index: int, frame) -> None:
        """Offer stride-selected frames to inference without ever blocking."""
        if self._analysis_stop.is_set() or self._analysis_thread is None:
            return
        if not self._analysis_thread.is_alive():
            return
        if (frame_index + 1) % self._stride != 0:
            return
        ts = frame_index / float(self._fps or 30.0)
        item = (frame_index, ts, frame.copy())
        self._offer_to_analysis(item)

    def _offer_to_analysis(self, item) -> None:
        try:
            self._analysis_queue.put_nowait(item)
            if item is not None:
                self._analysis_submitted += 1
            return
        except queue.Full:
            pass
        try:
            dropped = self._analysis_queue.get_nowait()
            if dropped is not None:
                self._analysis_skipped += 1
        except queue.Empty:
            pass
        try:
            self._analysis_queue.put_nowait(item)
            if item is not None:
                self._analysis_submitted += 1
        except queue.Full:
            pass

    def _preview_frame_for(self, frame) -> np.ndarray:
        if self._roi is None or self._analyzer is None:
            return frame
        try:
            with self._analyzer_lock:
                return self._spec.draw_overlay(frame.copy(), self._roi, self._analyzer)
        except Exception:
            return frame

    def _capture_loop_ended(self) -> None:
        # Freeze inference and D9 transitions before _ttl_stop() drops D9 LOW.
        self._analysis_stop.set()
        self._offer_sentinel()

    def _offer_sentinel(self) -> None:
        try:
            self._analysis_queue.put_nowait(None)
        except queue.Full:
            try:
                self._analysis_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._analysis_queue.put_nowait(None)
            except queue.Full:
                pass

    def _teardown_analysis(self) -> None:
        self._analysis_stop.set()
        self._offer_sentinel()
        if self._analysis_thread is not None:
            self._analysis_thread.join(timeout=5.0)
            if self._analysis_thread.is_alive():
                try:
                    self.log.emit(
                        "Live analysis thread still finishing an inference "
                        "call; recording video is already finalized.")
                except Exception:
                    pass
        if self._analysis_skipped > 0:
            try:
                self.log.emit(
                    f"Live analysis processed {self._analysis_completed} frames "
                    f"in real time ({self._analysis_skipped} stale queue frames "
                    "skipped because inference was slower than capture; "
                    "video duration was unaffected).")
            except Exception:
                pass
        self._emit_metrics_snapshot()

    def _emit_result_hook(self) -> None:
        if not self._session_started or self._analyzer is None:
            return
        status = "partial" if self._had_error else "completed"
        try:
            with self._analyzer_lock:
                result = self._spec.build_result(
                    self._output_path, os.path.basename(self._output_path),
                    self._analyzer, status)
            self.result = result
            self.session_finished.emit(result, self._output_path)
        except Exception as exc:
            try:
                self.log.emit(f"Could not build live session result: {exc}")
            except Exception:
                pass

    # -- inference thread body ---------------------------------------------

    def _emit_metrics_snapshot(self) -> None:
        if self._analyzer is None:
            return
        try:
            with self._analyzer_lock:
                metrics = self._analyzer.calculate_metrics().to_dict()
            self.metrics_ready.emit(metrics)
        except Exception:
            pass

    def _emit_metrics_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_metrics >= self._metrics_interval:
            self._last_metrics = now
            self._emit_metrics_snapshot()

    def _analysis_main(self) -> None:
        while True:
            if self._analysis_stop.is_set():
                break
            try:
                item = self._analysis_queue.get(timeout=0.1)
            except queue.Empty:
                self._emit_metrics_if_due()
                continue
            if item is None or self._analysis_stop.is_set():
                break

            frame_index, ts, frame = item
            try:
                det = self._spec.detect(
                    self._model, frame, self._roi, self._confidence, self._state)
            except Exception:
                det = None
                self._log_analysis_error_once()

            if det is not None and not self._analysis_stop.is_set():
                try:
                    with self._analyzer_lock:
                        self._spec.ingest(
                            self._analyzer, frame_index, ts,
                            det["x"], det["y"], det["conf"])
                except Exception:
                    self._log_analysis_error_once()

                # D9 NOR-exploration level: HIGH while the nose is inside an
                # object zone, LOW otherwise. Transition-only, never after stop.
                if (not self._analysis_stop.is_set()
                        and self._arduino is not None
                        and self._spec.is_exploring is not None):
                    try:
                        exploring = self._spec.is_exploring(
                            self._roi, det["x"], det["y"])
                    except Exception:
                        exploring = None
                    if (exploring is not None
                            and exploring != self._prev_exploring
                            and not self._analysis_stop.is_set()):
                        try:
                            self._arduino.set_exploring(exploring)
                            self._prev_exploring = exploring
                        except Exception:
                            pass
            elif (det is None and self._spec.id == "nor" and not self._nor_hint_sent
                    and frame_index >= self._stride):
                self._nor_hint_sent = True
                try:
                    self.log.emit(
                        "Hint: NOR live analysis needs a keypoint/pose "
                        "model (no detections so far).")
                except Exception:
                    pass

            self._analysis_completed += 1
            self._emit_metrics_if_due()

    def _log_analysis_error_once(self) -> None:
        now = time.monotonic()
        if now - self._last_analysis_err_log >= 10.0:
            self._last_analysis_err_log = now
            try:
                self.log.emit(
                    "Warning: live analysis step failed on a frame; video "
                    "recording continues normally.")
            except Exception:
                pass

    # -- read-only helpers for callers / tests ------------------------------

    @property
    def analysis_completed(self) -> int:
        return self._analysis_completed
