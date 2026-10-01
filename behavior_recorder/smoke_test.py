# -*- coding: utf-8 -*-
"""Headless end-to-end smoke test: record -> library -> analyze.

Exercises the full pipeline with no camera and no GUI event loop:
  1. Record a short synthetic MP4 via RecordingThread(SyntheticFrameSource).
  2. Reopen it with cv2 and check size/fps/frame count; register it in a
     temp LibraryStore and check listing + status.
  3. Calibrate an EPM ROIManager programmatically, round-trip it through the
     ROI persistence helpers, run the EPM worker on the synthetic video, and
     check that a summary row is produced.

Run:  cd behavior_recorder && python smoke_test.py
"""

import csv
import os
import sys
import tempfile
import time

import numpy as np  # noqa: E402

sys.path.insert(0, '.')

from PyQt5.QtCore import QCoreApplication  # noqa: E402


def _step(name):
    print(f"\n== {name} ==")


def main() -> int:
    app = QCoreApplication([])  # noqa: F841 (enables Qt signals cleanly)
    tmp = tempfile.mkdtemp(prefix="br_smoke_")
    print(f"workdir: {tmp}")

    import cv2

    # ---- 1. synthetic recording ------------------------------------------
    _step("Synthetic recording (~3 s)")
    from camera.recording_thread import RecordingThread
    from camera.synthetic_source import SyntheticFrameSource

    src = SyntheticFrameSource(width=640, height=480, fps=30.0)
    out = os.path.join(tmp, "EPM_smoke.mp4")
    thread = RecordingThread(None, out, 640, 480, 30.0, frame_source=src)
    thread.start()
    deadline = time.time() + 15
    while thread.isRunning() and time.time() < deadline:
        if thread.frames_written >= 90:  # 3 s * 30 fps
            thread.stop()
        time.sleep(0.05)
    thread.wait(5000)
    assert not thread.isRunning(), "recording thread did not stop"
    assert thread.finished_ok, "recording did not finish cleanly"
    assert os.path.isfile(out) and os.path.getsize(out) > 0
    print(f"recorded {os.path.basename(out)} "
          f"({thread.frames_written} frames, "
          f"{os.path.getsize(out)} bytes)")

    cap = cv2.VideoCapture(out)
    assert cap.isOpened(), "recorded file did not reopen"
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"reopened: {w}x{h} @ {fps:.1f} fps, {count} frames")
    assert (w, h) == (640, 480)
    assert count >= 80, f"too few frames: {count}"

    # Per-frame timestamp sidecar written by RecordingThread (session_log.py).
    from camera.session_log import timestamp_path_for
    ts_path = timestamp_path_for(out)
    assert os.path.isfile(ts_path), f"missing timestamp log: {ts_path}"
    with open(ts_path, newline="", encoding="utf-8") as f:
        ts_rows = list(csv.reader(f))
    assert ts_rows[0] == ["frame", "time_sec", "wall_clock", "fps"], ts_rows[0]
    ts_data = ts_rows[1:]
    assert len(ts_data) == thread.frames_written, (
        f"timestamp rows {len(ts_data)} != frames written {thread.frames_written}")
    assert int(ts_data[-1][0]) == thread.frames_written
    assert abs(float(ts_data[-1][1]) - thread.frames_written / 30.0) < 0.01
    print(f"timestamps: {len(ts_data)} rows -> {os.path.basename(ts_path)}")

    # ---- 2. library -------------------------------------------------------
    _step("Library registration")
    from library.library_store import LibraryStore

    store = LibraryStore(path=os.path.join(tmp, "library.json"))
    rec = store.register_external(out, paradigm="epm")
    recs = store.list_records("epm")
    assert len(recs) == 1 and recs[0].id == rec.id
    assert recs[0].duration_sec > 2.5, recs[0].duration_sec
    store.resync()
    assert store.list_records("epm")[0].status == "ok"
    print(f"registered: {rec.filename} "
          f"({rec.duration_sec:.1f}s, {rec.fps:.0f} fps, {rec.status})")

    # ---- 3. EPM analysis --------------------------------------------------
    _step("EPM analysis on synthetic video")
    try:
        from ultralytics import YOLO  # noqa: F401
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "models", "mouse.pt")
        assert os.path.isfile(model_path), "mouse.pt missing"
    except ImportError:
        print("SKIP: ultralytics not installed — analysis step skipped.")
        return 0

    from analysis.epm.roi_manager import ROIManager
    from analysis.epm.worker import (
        build_worker,
        roi_payload_from_dict,
        roi_payload_to_dict,
    )
    from analysis.registry import get_paradigm

    roi = ROIManager()
    roi.create_default_zones(320, 240, scale=0.1, roi_scale=1.0)
    roi._calibration_frame_shape = (480, 640)
    payload = (roi, {}, {})

    # ROI persistence round-trip.
    data = roi_payload_to_dict(payload)
    payload2 = roi_payload_from_dict(data)
    assert payload2[0].is_calibrated
    assert len(payload2[0].zones) == 5
    print("ROI persistence round-trip OK (5 zones)")

    worker = build_worker([out], model_path, payload2, confidence=0.25,
                          time_range=None, preview_interval=10)
    worker.start()
    worker.wait(120000)
    assert not worker.isRunning(), "analysis worker did not stop"
    assert out in worker.results, "no result produced for the video"
    result = worker.results[out]
    print("EPM metrics:", result.metrics.to_dict())

    spec = get_paradigm("epm")
    assert spec is not None
    row = spec.summary_row(result)
    assert row["Video"] == "EPM_smoke.mp4"
    assert "Total Distance (m)" in row and "OE%" in row
    print("summary row keys:", list(row))

    traj = spec.trajectory_df(result)
    print(f"trajectory DataFrame rows: {len(traj)}")

    # ---- 4. live EPM analysis while recording (synthetic) ----------------
    _step("Live EPM analysis while recording (synthetic)")

    # Model cache: loading the same path twice must return one instance.
    from analysis.model_cache import clear_model_cache, get_model
    m1 = get_model(model_path)
    m2 = get_model(model_path)
    assert m1 is m2, "model cache should return the same instance"
    clear_model_cache()
    print("model cache OK (single instance per path)")

    # Deterministic stand-in for the YOLO model: always reports a box at the
    # frame center, so ingestion is exercised regardless of whether mouse.pt
    # happens to recognize the synthetic blob.
    class _Np:
        def __init__(self, a):
            self._a = a
        def cpu(self):
            return self
        def numpy(self):
            return self._a

    class _FakeModel:
        def __init__(self, cx, cy):
            self._cx, self._cy = cx, cy
        def __call__(self, frame, conf=0.5, iou=0.45, verbose=False):
            cx, cy = self._cx, self._cy
            box = np.array([[cx - 20, cy - 20, cx + 20, cy + 20]],
                           dtype=np.float32)
            confs = np.array([0.9], dtype=np.float32)

            class _Boxes:
                xyxy = _Np(box)
                conf = _Np(confs)
                def __len__(self):
                    return 1

            class _Res:
                boxes = _Boxes()

            return [_Res()]

    from analysis.live_thread import LiveAnalysisThread

    out_live = os.path.join(tmp, "EPM_live.mp4")
    metrics_seen = []
    sessions = []
    live = LiveAnalysisThread(
        None, out_live, 640, 480, 30.0,
        spec=spec, roi_payload=payload2, model=_FakeModel(320, 240),
        confidence=0.25, detection_stride=1, metrics_interval=0.2,
        frame_source=SyntheticFrameSource(width=640, height=480, fps=30.0))
    live.metrics_ready.connect(lambda m: metrics_seen.append(m))
    live.session_finished.connect(lambda r, p: sessions.append((r, p)))
    live.start()
    deadline = time.time() + 30
    while live.isRunning() and time.time() < deadline:
        if live.frames_written >= 90:
            live.stop()
        app.processEvents()   # deliver queued metrics_ready/session_finished
        time.sleep(0.05)
    live.wait(60000)
    app.processEvents()
    assert not live.isRunning(), "live thread did not stop"
    assert len(sessions) == 1, f"session_finished fired {len(sessions)}x"
    lres, lpath = sessions[0]
    assert lres.status == "completed", lres.status
    assert lres.video_path == out_live
    assert len(lres.metrics.to_dict()) > 0
    live_positions = spec.positions_of(lres)
    assert len(live_positions) > 0, "no live detections"
    assert metrics_seen, "no live metrics emitted"
    print(f"live: {len(live_positions)} detections, "
          f"{len(metrics_seen)} metrics snapshot(s)")

    cap = cv2.VideoCapture(out_live)
    assert cap.isOpened(), "live video did not reopen"
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n >= 80, f"live video too short: {n} frames"
    print(f"live video reopens: {n} frames")

    # LiveAnalysisThread overrides run(), so it must write the sidecar too.
    live_ts = timestamp_path_for(out_live)
    assert os.path.isfile(live_ts), f"missing live timestamp log: {live_ts}"
    with open(live_ts, newline="", encoding="utf-8") as f:
        live_ts_rows = list(csv.reader(f))[1:]
    assert len(live_ts_rows) == live.frames_written, (
        f"live timestamp rows {len(live_ts_rows)} != {live.frames_written}")
    print(f"live timestamps: {len(live_ts_rows)} rows")

    # Live ROI payload persists in the same shape as the offline Analyze tab.
    live_payload = spec.roi_payload_to_dict(payload2)
    assert "base_roi" in live_payload and "per_video_roi" in live_payload
    live_payload2 = spec.roi_payload_from_dict(live_payload)
    assert live_payload2[0].is_calibrated
    print("live ROI persistence round-trip OK")

    # ---- 4. Arduino TTL interface (hardware-free) -------------------------
    _step("Arduino TTL interface (fake serial)")

    from hardware.arduino_io import ArduinoIO

    class _FakeSerial:
        def __init__(self, fail: bool = False):
            self.writes = []
            self.fail = fail

        def write(self, data):
            if self.fail:
                raise OSError("cable unplugged")
            self.writes.append(data)
            return len(data)

        def flush(self):
            pass

        def close(self):
            pass

    dio = ArduinoIO(port="")
    dio._connected = True
    dio._serial = _FakeSerial()
    dio.recording_started()
    dio.recording_stopped()
    dio.set_exploring(True)
    dio.set_exploring(False)
    stream = b"".join(dio._serial.writes).decode("ascii")
    assert stream == "P8\nP8\nH9\nL9\n", f"unexpected TTL stream: {stream!r}"
    print("command stream OK:", stream.replace("\n", " ").strip())

    # A failed write must disable the interface without raising.
    dio._connected = True
    dio._logged_failure = False
    dio._serial = _FakeSerial(fail=True)
    dio.recording_started()
    assert not dio.connected, "write failure should disconnect"
    dio.recording_started()  # no-op now; must not raise
    dio.close()              # idempotent

    # connect() to a bogus/hard-wired port degrades gracefully (no raise).
    try:
        ok = ArduinoIO(port="NO_SUCH_PORT").connect()
    except Exception as exc:
        raise AssertionError(f"connect() must not raise: {exc}")
    assert not ok
    print("failure paths OK")

    # Optional pyserial loop-back verifies real byte emission on this machine.
    try:
        from serial import serial_for_url
        lp = ArduinoIO(port="loop://")
        lp._serial = serial_for_url("loop://", timeout=0.5)
        lp._connected = True
        lp.recording_started()
        time.sleep(0.05)
        echo = lp._serial.read(32)
        lp.close()
        assert echo and b"P8" in echo, f"loopback echo: {echo!r}"
        print("loopback P8 OK")
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP loopback TTL check ({type(exc).__name__})")

    _step("All smoke checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
