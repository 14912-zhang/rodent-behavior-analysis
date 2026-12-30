# -*- coding: utf-8 -*-
"""Record + live RodentFlow pose analysis, with camera-time alignment.

The QThread capture loop reads frames, writes the wall-clock-paced video and
records times; every written video frame is queued for a separate inference
thread. The inference thread is the only thread that touches the RodentFlow
engine handle (the ABI run is not thread-safe), decodes ONNX output through
the engine, and draws the live skeleton overlay.

Frame numbering is exact: ``rf_run_filter`` is called for every video frame in
sequence from 0 onward, even when its image copy was dropped because inference
could not keep up, so ``pose.mpt`` frame numbers equal the 0-based video frame
index.  At stop, unprocessed tail queue items are dropped (rather than drained
for minutes), which keeps ``pose.mpt`` a contiguous prefix of the video frames.

Finalization order on stop:
1. ``writer.release()``, timestamps flushed, ``D8_STOP`` logged and pulsed, and
   sidecar CSVs closed immediately (the MP4 is playable right away);
2. bounded join of the analysis thread and ``rf_analyze`` for the poses already
   collected, with ``videoDuration`` patched to the true video duration;
3. ``session_finished`` emitted from the QThread (before ``QThread.finished``).

Per-frame alignment sidecars (next to the video):
  rodentflow_frames.csv    frame, frame_index, capture_wall_clock,
                           write_wall_clock, image_queued
  rodentflow_analysis.csv  frame_index, inference_ms, status, queue_depth
  rodentflow_ttl.csv       frame_index, capture_wall_clock, write_wall_clock,
                           event (D8_START / D8_STOP)
"""

from __future__ import annotations

import csv
import os
import queue
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import pyqtSignal

from camera.recording_thread import RecordingThread
from external import rodentflow
from external.rodentflow_engine import RodentFlowEngine, RodentFlowEngineError
from external.rodentflow_live import (
    LIVE_MAX_DURATION, BasicMetrics, RodentFlowLiveConfig, live_objects,
    build_analyze_request, build_session, patch_manifest_duration,
    plan_for, run_open_request, video_meta, write_session_file,
)
from external.rodentflow_onnx import FramePreparer, OnnxPoseModel, draw_pose_overlay


def _now() -> str:
    return datetime.now().isoformat(sep=" ", timespec="milliseconds")


class _CsvFile:
    """Small append-only CSV writer that never raises into the recording."""

    def __init__(self, path: str, header: List[str], flush_every: int = 60) -> None:
        self.path = path
        self._flush_every = max(1, int(flush_every))
        self._rows = 0
        self._closed = False
        try:
            self._handle = open(path, "w", encoding="utf-8", newline="")
            self._writer = csv.writer(self._handle)
            self._writer.writerow(header)
            self._handle.flush()
        except OSError:
            self._handle = None
            self._writer = None

    def write(self, row: List[Any]) -> None:
        if self._writer is None or self._closed:
            return
        try:
            self._writer.writerow(row)
            self._rows += 1
            if self._rows % self._flush_every == 0:
                self._handle.flush()
        except (OSError, ValueError):
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._handle is not None:
                self._handle.flush()
                self._handle.close()
        except OSError:
            pass
        self._handle = None
        self._writer = None


class RodentFlowLiveThread(RecordingThread):
    """Capture + write in QThread + RodentFlow live analysis on helper thread."""

    metrics_ready = pyqtSignal(object)          # dict of live basic metrics
    session_finished = pyqtSignal(object, str)  # RodentFlowResult, video_path
    backend_ready = pyqtSignal(str)             # "GPU (DirectML)" / "CPU"

    def __init__(self, video_capture, output_path: str, width: int, height: int,
                 fps: float, config: RodentFlowLiveConfig,
                 models_dir: Optional[str] = None,
                 max_image_queue: int = 3,
                 metrics_interval: float = 0.5,
                 fourcc: str = "auto",
                 low_disk_threshold_mb: int = 500,
                 frame_source=None, arduino=None, parent=None) -> None:
        super().__init__(video_capture, output_path, width, height, fps,
                         fourcc=fourcc,
                         low_disk_threshold_mb=low_disk_threshold_mb,
                         frame_source=frame_source, arduino=arduino, parent=parent)
        self._config = config
        self._models_dir = models_dir
        self._max_images = max(1, int(max_image_queue))
        self._image_slots = threading.Semaphore(self._max_images)
        self._metrics_interval = max(0.1, float(metrics_interval))
        self._events: "queue.Queue" = queue.Queue()
        self._stop_analysis = threading.Event()
        self._ready = threading.Event()
        self._analysis_error: Optional[str] = None
        self._analysis_thread: Optional[threading.Thread] = None
        self._rf_analysis_active = False
        self._handle: Optional[int] = None
        self._open_request: Optional[Dict[str, Any]] = None
        self._result = None
        self._actual_duration = 0.0
        self._file_size = 0
        self._run_dir = self._default_run_dir()
        self._analyzed_frames = 0
        self._skipped_no_image = 0
        self._dropped_images = 0
        self._inference_ms = 0.0
        self._last_overlay = 0.0
        self._last_metrics = 0.0
        self._ttl_lock = threading.Lock()
        self._ttl_log: Optional[_CsvFile] = None
        self._frames_log: Optional[_CsvFile] = None
        self._analysis_log: Optional[_CsvFile] = None

    # -- paths -------------------------------------------------------------

    def _default_run_dir(self) -> str:
        stem, _ = os.path.splitext(self._output_path)
        candidate = stem + "_rf"
        if os.path.isdir(candidate) and os.listdir(candidate):
            candidate = "{}_rf_{}".format(stem, datetime.now().strftime("%H%M%S"))
        return candidate

    @property
    def run_dir(self) -> str:
        return self._run_dir

    @property
    def live_result(self):
        return self._result

    def _ttl_event(self, event: str, frame_index: int, capture_ts: str,
                   write_ts: str) -> None:
        if self._ttl_log is None:
            return
        with self._ttl_lock:
            self._ttl_log.write([frame_index, capture_ts, write_ts, event])

    # -- lifecycle hooks (base RecordingThread.run drives the order) --------

    def _prepare_session(self) -> bool:
        # Resolve effective fps & dimensions first (camera pre-roll) so the
        # engine session, BasicMetrics and VideoWriter all share one fps.
        if not super()._prepare_session():
            return False
        if self._stop_event.is_set():
            return False

        try:
            os.makedirs(self._run_dir, exist_ok=True)
        except OSError as exc:
            self.error.emit("Cannot create RodentFlow run folder: {}".format(exc))
            return False

        self._image_slots = threading.Semaphore(self._max_images)
        self._events = queue.Queue()
        self._stop_analysis = threading.Event()
        self._ready = threading.Event()
        self._analysis_error = None
        self._rf_analysis_active = False

        self._analysis_thread = threading.Thread(
            target=self._analysis_main, name="rodentflow-live-analysis",
            daemon=True)
        self._analysis_thread.start()
        self.log.emit("Loading RodentFlow model...")

        # Poll readiness in slices so a Stop during model load takes effect at
        # once instead of waiting up to 30 s.
        deadline = time.monotonic() + 30.0
        while not self._ready.is_set() and time.monotonic() < deadline:
            if self._stop_event.is_set():
                return False
            self._ready.wait(timeout=0.2)

        if self._stop_event.is_set():
            return False

        if not self._ready.is_set() or self._analysis_error:
            detail = self._analysis_error or "model/engine did not become ready"
            self.log.emit("RodentFlow live analysis unavailable: {}. "
                          "Recording continues without analysis.".format(detail))
            self._rf_analysis_active = False
            self._stop_analysis.set()
            self._events.put(None)
        else:
            self._rf_analysis_active = True
        return True

    def _open_timestamp_log(self) -> None:
        super()._open_timestamp_log()
        try:
            self._frames_log = _CsvFile(
                self._frames_csv_path(),
                ["frame", "frame_index", "capture_wall_clock",
                 "write_wall_clock", "image_queued"])
            self._ttl_log = _CsvFile(
                self._ttl_csv_path(),
                ["frame_index", "capture_wall_clock", "write_wall_clock",
                 "event"])
        except Exception:
            self._frames_log = None
            self._ttl_log = None

    def _ttl_start(self) -> None:
        super()._ttl_start()
        self._ttl_event("D8_START", 0, _now(), _now())

    def _ttl_stop(self) -> None:
        self._ttl_event("D8_STOP", max(0, self._frames_written - 1),
                        _now(), _now())
        super()._ttl_stop()

    def _on_written_frame(self, frame_index: int, frame) -> None:
        capture_ts = _now()
        write_ts = _now()
        image = None
        if (self._rf_analysis_active and self._analysis_error is None
                and not self._stop_analysis.is_set()):
            if self._image_slots.acquire(blocking=False):
                image = frame.copy()
            else:
                self._dropped_images += 1
            try:
                self._events.put_nowait(
                    (frame_index, capture_ts, write_ts, image))
            except Exception:
                if image is not None:
                    self._release_image_slot(True)
                image = None
        if self._frames_log is not None:
            self._frames_log.write([
                self._frames_written, frame_index, capture_ts, write_ts,
                1 if image is not None else 0])

    def _preview_frame_for(self, frame) -> Optional[np.ndarray]:
        if not (self._rf_analysis_active and self._analysis_error is None):
            return frame
        # While inference is healthy it emits skeleton overlays itself; only
        # fall back to raw frames here if no overlay has arrived for 0.5 s.
        if time.monotonic() - self._last_overlay > 0.5:
            return frame
        return None

    def _capture_loop_ended(self) -> None:
        # Keep the engine running while writer/CSV/D8_STOP are finalized
        # immediately below; _teardown_analysis signals analysis stop once
        # duration and final file size are known.
        pass

    def _close_extra_sidecars(self) -> None:
        # Runs right after writer.release() and _ttl_stop() (which already
        # logged D8_STOP).  Finalize duration/size and close RF CSVs before
        # any analysis drain or rf_analyze work.
        self._actual_duration = self._frames_written / float(self._fps or 30.0)
        try:
            self._file_size = os.path.getsize(self._output_path)
        except OSError:
            self._file_size = 0
        if self._frames_log is not None:
            self._frames_log.close()
        with self._ttl_lock:
            if self._ttl_log is not None:
                self._ttl_log.close()
        self._close_timestamp_log()

    def _teardown_analysis(self) -> None:
        self._stop_analysis.set()
        try:
            self._events.put_nowait(None)
        except Exception:
            pass
        if self._analysis_thread is not None:
            self._analysis_thread.join(timeout=30.0)
            if self._analysis_thread.is_alive():
                self.log.emit(
                    "RodentFlow analysis did not finish within 30 s after "
                    "stop; the recording video and CSV sidecars are already "
                    "saved and finalized.")
        self.log.emit(
            "RodentFlow session: {} video frames, {} analysed, {} skipped "
            "(no image), {} image copies dropped.".format(
                self._frames_written, self._analyzed_frames,
                self._skipped_no_image, self._dropped_images))

    def _emit_result_hook(self) -> None:
        if self._result is not None:
            try:
                self.session_finished.emit(self._result, self._output_path)
            except Exception:
                pass

    def _frames_csv_path(self) -> str:
        stem, _ = os.path.splitext(self._output_path)
        return stem + ".rodentflow_frames.csv"

    def _ttl_csv_path(self) -> str:
        stem, _ = os.path.splitext(self._output_path)
        return stem + ".rodentflow_ttl.csv"

    # -- inference thread --------------------------------------------------

    def _analysis_main(self) -> None:
        engine = None
        handle = None
        try:
            engine = RodentFlowEngine()
            config = self._config.hydrated(engine, self._width, self._height)
            plan = plan_for(engine, config, self._width, self._height)
            model = OnnxPoseModel(plan["modelName"], config.model_dir,
                                  config.provider)
            preparer = FramePreparer(model, config.grayscale)
            model.warmup()
            self.log.emit("RodentFlow inference backend: {} ({})".format(
                model.backend_label, model.providers))
            if model.fallback_reason:
                self.log.emit(
                    "Warning: GPU requested, CPU fallback: {}".format(
                        model.fallback_reason))
            self.backend_ready.emit(model.backend_label)

            request = run_open_request(
                config, plan, model, os.path.basename(self._output_path),
                self._run_dir, self._width, self._height, self._fps,
                LIVE_MAX_DURATION)
            self._open_request = request
            opened = engine.open_run(request)
            handle = int(opened["handle"])
            self._handle = handle

            objects = live_objects(config, self._width, self._height)
            metrics = BasicMetrics(config.zones, config.pixels_per_cm, self._fps,
                                   self._width, self._height,
                                   objects=objects,
                                   novel_object=config.novel_object)
            if objects and str(config.novel_object).upper() not in ("A", "B"):
                self.log.emit(
                    "RodentFlow full DI/RI covers A/B only; object {} is "
                    "tracked live only.".format(config.novel_object))
            self._analysis_log = _CsvFile(
                os.path.join(self._run_dir, "rodentflow_analysis.csv"),
                ["frame_index", "inference_ms", "status", "queue_depth"])
            self._ready.set()

            while True:
                if self._stop_analysis.is_set():
                    break
                event = self._events.get()
                if event is None or self._stop_analysis.is_set():
                    if event and event[3] is not None:
                        self._release_image_slot(True)
                    break
                frame_index, capture_ts, write_ts, image = event
                status, frame_number = engine.filter(
                    handle, frame_index / float(self._fps or 30.0))
                if status != 1:
                    self._release_image_slot(image is not None)
                    if status == -2 or self._stop_analysis.is_set():
                        break
                    if status < -9:
                        raise RodentFlowEngineError(
                            "rf_run_filter failed with status {}".format(status))
                    continue
                depth = self._events.qsize()
                if image is None:
                    self._skipped_no_image += 1
                    self._analysis_log.write(
                        [frame_index, 0.0, "skipped_no_image", depth])
                    continue

                started = time.perf_counter()
                try:
                    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
                    tensor, pixels = preparer.prepare(
                        bgra, plan["crop"], self._width, self._height)
                    output = model.run(tensor)
                    shape = (1, output.shape[1], output.shape[2], 1)
                    engine_status, poses = engine.frame(
                        handle, frame_number,
                        frame_index / float(self._fps or 30.0),
                        output, shape, plan["crop"],
                        pixels if int(config.animals) == 2 else None,
                        pixels.shape[1], pixels.shape[0], pixels.shape[1] * 4,
                        True)
                finally:
                    self._release_image_slot(True)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._inference_ms += elapsed_ms
                self._analyzed_frames += 1
                self._analysis_log.write(
                    [frame_index, round(elapsed_ms, 2), "analyzed", depth])

                snapshot = metrics.update(poses)

                now = time.monotonic()
                if now - self._last_metrics >= self._metrics_interval:
                    self._last_metrics = now
                    self.metrics_ready.emit(snapshot)
                if now - self._last_overlay >= self.PREVIEW_INTERVAL:
                    self._last_overlay = now
                    label = "{} | {} | {} frames".format(
                        snapshot.get("Zone", "-"),
                        snapshot.get("Distance (m)", snapshot.get(
                            "Distance (px)", "-")),
                        self._analyzed_frames)
                    self.preview_frame.emit(
                        draw_pose_overlay(image, poses, config.zones,
                                          metrics.trail, label,
                                          objects=objects))

            if self._analysis_log is not None:
                self._analysis_log.close()
                self._analysis_log = None
            if self._analyzed_frames <= 0 or not self._session_started:
                raise RodentFlowEngineError("Stopped before any frames were analysed")

            self._finish_and_analyze(engine, config, plan, handle,
                                     self._open_request,
                                     metrics.object_rows())
            handle = None
        except Exception as exc:
            self._analysis_error = str(exc)
            if not self._stop_event.is_set() or self._analyzed_frames > 0:
                self.log.emit("RodentFlow live analysis note: {}".format(exc))
            self._ready.set()
        finally:
            if engine is not None and handle is not None:
                try:
                    engine.close(handle)
                except Exception:
                    pass
            self._handle = None
            if self._analysis_log is not None:
                self._analysis_log.close()
            self._ready.set()
            self._drop_queued_image_slots()

    def _release_image_slot(self, had_image: bool) -> None:
        if had_image:
            try:
                self._image_slots.release()
            except ValueError:
                pass

    def _drop_queued_image_slots(self) -> None:
        # Drain events and release any image slots still held.
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            if event and event[3] is not None:
                self._release_image_slot(True)

    # -- finish + analyze --------------------------------------------------

    def _finish_and_analyze(self, engine: RodentFlowEngine,
                            config: RodentFlowLiveConfig, plan: Dict[str, Any],
                            handle: int, open_request: Dict[str, Any],
                            object_rows: Optional[List[Dict[str, Any]]] = None) -> None:
        # Stop the live run (rows are kept), patch the manifest to the real
        # duration, then reopen as a continuation so processedUntil is correct.
        engine.close(handle)
        duration = max(self._actual_duration, 0.001)
        patched = patch_manifest_duration(self._run_dir, duration)
        if not patched:
            self.log.emit("Could not patch pose_stream.json duration; "
                          "analysis timebase may be nominal.")
        reopen_duration = duration if patched else LIVE_MAX_DURATION
        # Continuation requires every source field to match the first open.
        request = dict(open_request)
        request["videoDuration"] = float(reopen_duration)
        reopened = engine.open_run(request)
        new_handle = int(reopened["handle"])
        try:
            ms_per_frame = (self._inference_ms / self._analyzed_frames
                            if self._analyzed_frames else 0.0)
            finished = engine.finish(new_handle, ms_per_frame)
        finally:
            try:
                engine.close(new_handle)
            except Exception:
                pass

        video = video_meta(self._width, self._height, self._fps,
                           self._frames_written, self._file_size)
        session = build_session(
            config, plan, os.path.basename(self._output_path),
            self._output_path, video)
        write_session_file(self._run_dir, session)

        if object_rows:
            object_log = _CsvFile(
                os.path.join(self._run_dir, "rodentflow_objects.csv"),
                ["object", "role", "inferred_by", "investigation_s"])
            for row in object_rows:
                object_log.write([row.get("object"), row.get("role"),
                                  row.get("inferred_by"),
                                  row.get("investigation_s")])
            object_log.close()
            self.log.emit(
                "RodentFlow full metrics cover A/B only; {} objects were "
                "live-tracked (rodentflow_objects.csv).".format(
                    len(object_rows)))

        out_dir = os.path.join(self._run_dir, "results")
        analysis = engine.analyze(
            build_analyze_request(session, finished["poseFile"], out_dir))
        self.log.emit("RodentFlow analysis wrote: {}".format(
            ", ".join(analysis.get("written") or [])))

        self._result = rodentflow.load(self._run_dir)
