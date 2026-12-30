# -*- coding: utf-8 -*-
"""Regression checks for recording duration and MP4 finalization reliability.

Covers the root causes fixed for "video duration much shorter than experiment"
and "some videos won't open":

  1. Low-fps camera (10 fps delivered) no longer written into a 30 fps MP4.
  2. Slow YOLO inference in live analysis never slows or compresses video time,
     and ``session_finished`` only fires once the MP4 is readable.
  3. Brief camera read glitches do not stop recording; persistent disconnect
     stops cleanly into a playable partial MP4 (and live status="partial").
  4. ``stop()`` before/immediately after ``start()`` is never lost; no 0-byte
     unplayable files are produced or registered.
  5. RecordTab camera cleanup, stale-finished protection, pause-aware
     auto-stop, partial-status preservation, and close-while-recording that
     finalizes + registers the video via the library before closing.
  6. Close is postponed (not crashed through) when shutdown times out.
  7. Default H.264 writer output and non-destructive mp4v->H.264 transcoding.

Run from ``behavior_recorder/``:
    D:\\anaconda\\envs\\yolo\\python.exe _verify_recording_reliability.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("QT_QPA_PLATFORM", "windows")

import cv2
import numpy as np
from PyQt5.QtCore import QCoreApplication, QThread, QTime
from PyQt5.QtWidgets import QApplication, QMessageBox

from camera.recording_thread import RecordingThread
from camera.synthetic_source import SyntheticFrameSource
from camera.video_writer import create_video_writer, probe_video

app = QApplication.instance() or QApplication([])


def _step(name: str) -> None:
    print(f"\n== {name} ==", flush=True)


def pump(seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


def wait_until(cond, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(cond())


def make_frame(w: int = 640, h: int = 480, value: int = 120) -> np.ndarray:
    f = np.full((h, w, 3), value, dtype=np.uint8)
    cv2.circle(f, (w // 2, h // 2), 18, (40, 200, 240), -1)
    return f


class FakeCamera:
    """Minimal cv2.VideoCapture stand-in with scripted frame timing/failures."""

    def __init__(self, fps: float = 30.0, width: int = 640, height: int = 480,
                 fail_after_reads: int = -1, fail_consecutive: int = -1,
                 fail_period_start: int = -1, fail_period_len: int = 0):
        self.fps = fps
        self.width = width
        self.height = height
        self.reads = 0
        self.released = False
        self.fail_after_reads = fail_after_reads
        self.fail_consecutive = fail_consecutive
        self.fail_period_start = fail_period_start
        self.fail_period_len = fail_period_len

    def read(self):
        self.reads += 1
        # Simulate sensor frame interval.
        time.sleep(1.0 / max(self.fps, 1.0))
        idx = self.reads
        if self.fail_after_reads > 0 and idx > self.fail_after_reads:
            return False, None
        if self.fail_consecutive > 0 and idx > self.fail_consecutive:
            return False, None
        if self.fail_period_start >= 0:
            if self.fail_period_start <= idx < self.fail_period_start + self.fail_period_len:
                return False, None
        return True, make_frame(self.width, self.height, (idx * 3) % 200)

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def isOpened(self):
        return not self.released

    def release(self):
        self.released = True


class _Np:
    def __init__(self, a):
        self._a = a

    def cpu(self):
        return self

    def numpy(self):
        return self._a


class SlowBoxModel:
    """Fake YOLO box detector whose inference takes ``delay`` seconds."""

    def __init__(self, delay: float = 0.08):
        self.delay = delay
        self.calls = 0

    def __call__(self, frame, conf=0.5, iou=0.45, verbose=False):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        cx, cy = 320, 240
        box = np.array([[cx - 20, cy - 20, cx + 20, cy + 20]], dtype=np.float32)
        confs = np.array([0.9], dtype=np.float32)

        class _Boxes:
            xyxy = _Np(box)
            conf = _Np(confs)

            def __len__(self):
                return 1

        class _Res:
            boxes = _Boxes()

        return [_Res()]


class RampingCamera(FakeCamera):
    """Delivers at `fps` initially, then drops to `slow_fps` mid-recording."""

    def __init__(self, fps: float = 30.0, slow_fps: float = 5.0,
                 switch_after_sec: float = 1.5):
        super().__init__(fps=fps)
        self.slow_fps = slow_fps
        self.switch_after_sec = switch_after_sec
        self.t0 = None

    def read(self):
        if self.t0 is None:
            self.t0 = time.monotonic()
        time.sleep(1.0 / (self.slow_fps
                          if time.monotonic() - self.t0 > self.switch_after_sec
                          else self.fps))
        self.reads += 1
        return True, make_frame(self.width, self.height, (self.reads * 5) % 200)


def test_mid_session_slowdown(tmp: str) -> None:
    _step("1b. Mid-session camera fps drop (auto-exposure) does not shrink video")
    out = os.path.join(tmp, "mid_slowdown.mp4")
    cam = RampingCamera(fps=30.0, slow_fps=5.0, switch_after_sec=1.6)
    t = RecordingThread(cam, out, 640, 480, 30.0)
    t.start()
    # Pre-roll ~0.65s at 30fps -> writer stays at 30 fps; after 1.6s sensor drops to 5 fps.
    assert wait_until(lambda: t.fps == 30.0 and t.frames_written > 0, timeout=5)
    pump(3.0)   # mostly in the 5 fps slow phase
    t.stop()
    assert t.wait(10000) and not t.isRunning()
    info = probe_video(out)
    print(f"fps={t.fps}, frames={info['frame_count']}, container="
          f"{info['duration_sec']:.3f}s, active wall={t.elapsed_sec:.3f}s")
    assert info["opened"] and info["frame_count"] > 50
    assert abs(info["duration_sec"] - t.elapsed_sec) < 0.4, (
        f"mid-session slowdown drifted video duration: {info['duration_sec']} vs {t.elapsed_sec}")


# ---------------------------------------------------------------------------

def test_low_fps_camera_duration(tmp: str) -> None:
    _step("1. 10 fps camera is not stamped into a 30 fps container")
    out = os.path.join(tmp, "low_fps_cam.mp4")
    cam = FakeCamera(fps=10.0, width=640, height=480)
    t = RecordingThread(cam, out, 640, 480, 30.0)
    t.start()
    # Pre-roll (~0.6 s) + ~3.2 s of capture.
    assert wait_until(lambda: t.frames_written >= 10, timeout=5)
    pump(3.2)
    active_before_stop = t.elapsed_sec
    t.stop()
    assert t.wait(10000) and not t.isRunning()
    info = probe_video(out)
    print(f"effective fps={t.fps:.2f}, frames={t.frames_written}, "
          f"elapsed={active_before_stop:.2f}s, container duration="
          f"{info['duration_sec']:.3f}s, container fps={info['fps']:.2f}, "
          f"fourcc={info['fourcc']}")
    assert 7.0 <= t.fps <= 13.0, f"expected measured ~10 fps, got {t.fps}"
    assert info["opened"] and info["frame_count"] > 0
    assert abs(info["duration_sec"] - active_before_stop) < 0.6, (
        f"duration {info['duration_sec']} drifted from wall {active_before_stop}")
    assert info["duration_sec"] > 2.5, "video still compressed vs wall clock"


def test_slow_yolo_live(tmp: str) -> None:
    _step("2. Slow YOLO does not compress live video; session_finished after release")
    from analysis.live_thread import LiveAnalysisThread
    from analysis.registry import get_paradigm
    from analysis.epm.roi_manager import ROIManager

    spec = get_paradigm("epm")
    roi = ROIManager()
    roi.create_default_zones(320, 240, scale=0.1, roi_scale=1.0)
    roi._calibration_frame_shape = (480, 640)
    payload = (roi, {}, {})

    out = os.path.join(tmp, "slow_yolo_live.mp4")
    model = SlowBoxModel(delay=0.09)   # ~11 fps inference for 30 fps video
    live = LiveAnalysisThread(
        None, out, 640, 480, 30.0,
        spec=spec, roi_payload=payload, model=model,
        confidence=0.25, detection_stride=1, metrics_interval=0.2,
        frame_source=SyntheticFrameSource(width=640, height=480, fps=30.0))

    sessions = []
    readable_at_signal = []

    def on_session(res, path):
        sessions.append(res)
        cap = cv2.VideoCapture(path)
        readable_at_signal.append(cap.isOpened())
        cap.release()

    live.session_finished.connect(on_session)
    t0 = time.monotonic()
    live.start()
    assert wait_until(lambda: live.frames_written >= 15, timeout=5)
    pump(2.8)
    live.stop()
    assert live.wait(15000) and not live.isRunning()
    wall = live.elapsed_sec
    pump(0.1)
    info = probe_video(out)
    print(f"wall active={wall:.3f}s, container duration={info['duration_sec']:.3f}s, "
          f"video frames={info['frame_count']}, detections={model.calls}")
    assert len(sessions) == 1 and readable_at_signal == [True]
    assert sessions[0].status == "completed"
    assert abs(info["duration_sec"] - wall) < 0.5, (
        f"slow inference compressed video: {info['duration_sec']} vs {wall}")
    assert info["duration_sec"] > 2.3
    assert len(spec.positions_of(sessions[0])) > 0, "no live detections ingested"
    frames = [fd.frame_id for fd in sessions[0].analyzer.tracks]
    assert frames == sorted(frames) and all(0 <= f < info["frame_count"] for f in frames)
    # Decode frames to make sure video payload is intact, not just header.
    cap = cv2.VideoCapture(out)
    decoded = 0
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            break
        decoded += 1
    cap.release()
    assert decoded >= int(info["frame_count"] * 0.9), (decoded, info["frame_count"])


def test_transient_and_persistent_failures(tmp: str) -> None:
    _step("3. Transient read failures tolerated; persistent failure -> playable partial")
    # (a) 6 consecutive misses (~0.2 s) well below 2 s tolerance.
    out_a = os.path.join(tmp, "flaky_ok.mp4")
    cam_a = FakeCamera(fps=30.0, fail_period_start=40, fail_period_len=6)
    t = RecordingThread(cam_a, out_a, 640, 480, 30.0)
    errors = []
    t.error.connect(lambda m: errors.append(m))
    t.start()
    assert wait_until(lambda: t.reads_done() if hasattr(t, "reads_done") else t.frames_written >= 35, timeout=5)
    pump(0.8)   # crosses the failure window (reads 40..46)
    assert t.isRunning(), "transient read glitch wrongly stopped recording"
    t.stop()
    assert t.wait(8000)
    info_a = probe_video(out_a)
    assert info_a["opened"] and info_a["frame_count"] > 25
    assert not errors, errors
    assert t.finished_ok
    print(f"flaky recovery OK: {info_a['frame_count']} frames, duration={info_a['duration_sec']:.2f}s")

    # (b) Permanent disconnect after pre-roll -> clean partial live MP4.
    from analysis.live_thread import LiveAnalysisThread
    from analysis.registry import get_paradigm
    from analysis.epm.roi_manager import ROIManager

    spec = get_paradigm("epm")
    roi = ROIManager()
    roi.create_default_zones(320, 240, scale=0.1, roi_scale=1.0)
    roi._calibration_frame_shape = (480, 640)
    payload = (roi, {}, {})

    out_b = os.path.join(tmp, "disconnect_live.mp4")
    cam_b = FakeCamera(fps=30.0, fail_after_reads=28)
    live = LiveAnalysisThread(
        cam_b, out_b, 640, 480, 30.0,
        spec=spec, roi_payload=payload, model=SlowBoxModel(delay=0.0),
        confidence=0.25, detection_stride=1)
    errs = []
    live.error.connect(lambda m: errs.append(m))
    live.session_finished.connect(lambda r, p: None)
    res_holder = []
    live.session_finished.connect(lambda r, p: res_holder.append(r))
    t0 = time.monotonic()
    live.start()
    assert live.wait(20000) and not live.isRunning(), "dead camera did not stop cleanly"
    pump(0.1)
    dt_wall = time.monotonic() - t0
    info_b = probe_video(out_b)
    print(f"disconnect stopped in {dt_wall:.2f}s wall, errors={len(errs)}, "
          f"frames={info_b['frame_count']}, partial status="
          f"{res_holder[0].status if res_holder else None}")
    assert errs, "disconnect never emitted error"
    assert info_b["opened"] and info_b["frame_count"] > 0, "partial MP4 unopenable"
    assert len(res_holder) == 1 and res_holder[0].status == "partial"
    assert not live.finished_ok
    assert cam_b.released


def test_stop_races_and_zero_byte(tmp: str) -> None:
    _step("4. stop() races and 0-byte file non-registration")
    # (a) stop() before start(): must not record at all.
    out_a = os.path.join(tmp, "stop_before_start.mp4")
    t = RecordingThread(None, out_a, 640, 480, 30.0,
                        frame_source=SyntheticFrameSource(640, 480, 30.0))
    t.stop()
    t.start()
    assert t.wait(3000) and not t.isRunning()
    assert not os.path.exists(out_a), "stopped-before-start created a file"

    # (b) stop() immediately after start() across repeated fresh threads.
    for i in range(5):
        out_b = os.path.join(tmp, f"stop_immediate_{i}.mp4")
        t2 = RecordingThread(None, out_b, 640, 480, 30.0,
                             frame_source=SyntheticFrameSource(640, 480, 30.0))
        t2.start()
        t2.stop()
        assert t2.wait(5000) and not t2.isRunning(), f"stop lost on attempt {i}"
        if os.path.isfile(out_b):
            assert os.path.getsize(out_b) > 0, "0-byte leftover file"
            assert probe_video(out_b)["opened"], "unplayable immediate-stop file"

    # (c) Simulated writer failure (0-byte file) never registered in library.
    from PyQt5.QtCore import QCoreApplication  # noqa: F401
    from config import Config
    from library.library_store import LibraryStore
    from ui.record_tab import RecordTab
    import ui.record_tab as rt_mod

    tmp_dir = os.path.join(tmp, "ui_zero")
    os.makedirs(tmp_dir, exist_ok=True)
    cfg = Config(path=os.path.join(tmp_dir, "config.json"))
    lib = LibraryStore(path=os.path.join(tmp_dir, "library.json"))
    rt = RecordTab(cfg, lib, test_source=True)
    try:
        rt._dir_edit.setText(tmp_dir)
        fake_path = os.path.join(tmp_dir, "fake.mp4")
        with open(fake_path, "wb"):
            pass   # 0-byte file
        rt._output_path = fake_path
        rt._active_session = {
            "thread": None, "path": fake_path, "paradigm": None,
            "finalized": False,
        }
        # Patch frames_written on a tiny stand-in.
        class _T:
            frames_written = 0
            fps = 30.0
        rt._active_session["thread"] = _T()
        rt._finalize_recording()
        assert lib.list_records() == [], "0-byte file was registered in library"
    finally:
        rt.shutdown()
        rt.deleteLater()
    pump(0.05)


def test_ui_lifecycle_and_close(tmp: str) -> None:
    _step("5. RecordTab/UI lifecycle: early ROI return, stale finished, pause, close")
    from config import Config
    from library.library_store import LibraryStore
    from library.session import STATUS_PARTIAL
    from app_window import MainWindow
    import ui.record_tab as rt_mod

    # Library partial status preserved.
    lib_only_dir = os.path.join(tmp, "lib_status")
    os.makedirs(lib_only_dir, exist_ok=True)
    dummy_vid = os.path.join(lib_only_dir, "part.mp4")
    w, _ = create_video_writer(dummy_vid, 30.0, 320, 240, fourcc="auto")
    for _ in range(10):
        w.write(make_frame(320, 240))
    w.release()
    lib_s = LibraryStore(path=os.path.join(lib_only_dir, "library.json"))
    rec = lib_s.register_external(dummy_vid)
    rec.status = STATUS_PARTIAL
    lib_s.save()
    lib_s.refresh_status(rec.id)
    assert lib_s.by_id(rec.id).status == STATUS_PARTIAL, "refresh_status wiped partial"
    lib_s.resync()
    assert lib_s.by_id(rec.id).status == STATUS_PARTIAL, "resync wiped partial"

    # Early ROI return never touches camera (open_camera not even called).
    cfg = Config(path=os.path.join(tmp, "ui_cfg.json"))
    cfg.set("arduino_enabled", False)
    lib = LibraryStore(path=os.path.join(tmp, "ui_lib.json"))
    win = MainWindow(cfg, lib, test_source=False)
    win._record_tab._dir_edit.setText(tmp)
    rt = win._record_tab
    # Force paradigm NOR with no ROI (real camera path would otherwise open).
    idx = rt._tag_combo.findData("nor")
    if idx >= 0:
        rt._tag_combo.setCurrentIndex(idx)
    rt._live_roi_payload = None
    called = []
    orig_open = rt_mod.open_camera
    orig_info = QMessageBox.information
    rt_mod.open_camera = lambda *a, **k: called.append(a) or None
    QMessageBox.information = lambda *a, **k: None
    try:
        rt._start_recording()
    finally:
        rt_mod.open_camera = orig_open
        QMessageBox.information = orig_info
    assert not called and rt._cap is None and rt._thread is None
    win.close()
    pump(0.05)
    win.deleteLater()
    pump(0.05)

    # Use test_source=True window for start/stop/pause/stale-finished/close.
    cfg2 = Config(path=os.path.join(tmp, "ui_cfg2.json"))
    cfg2.set("arduino_enabled", False)
    cfg2.set("ask_analyze_after_record", False)
    lib2 = LibraryStore(path=os.path.join(tmp, "ui_lib2.json"))
    win2 = MainWindow(cfg2, lib2, test_source=True)
    win2.show()
    rt2 = win2._record_tab
    rt2._dir_edit.setText(tmp)
    rt2._res_combo.setCurrentText("640x480")
    rt2._fps_combo.setCurrentText("30")
    try:
        # (a) Immediate manual stop right after start: stop must never be lost.
        rt2._autostop_check.setChecked(True)
        rt2._duration_edit.setTime(QTime(0, 0, 30))
        rt2._start_recording()
        rt2._stop_recording()
        assert wait_until(lambda: rt2._thread is None, timeout=10), \
            "immediate stop left recording running"
        assert rt2._record_btn.isEnabled()
        assert not any(t.isRunning() for t in rt2.findChildren(QThread))

        # (b) Pause stops auto-stop timer and stops writing frames; resume restores.
        rt2._start_recording()
        assert wait_until(lambda: rt2._stop_timer is not None and rt2._stop_timer.isActive(), timeout=5)
        rt2._toggle_pause()
        assert not (rt2._stop_timer is not None and rt2._stop_timer.isActive()), \
            "auto-stop timer kept running during pause"
        frames_at_pause = rt2._thread.frames_written
        pump(0.35)
        assert rt2._thread.frames_written == frames_at_pause, "frames written while paused"
        rt2._toggle_pause()
        assert rt2._stop_timer is not None and rt2._stop_timer.isActive()
        assert rt2._stop_timer.remainingTime() > 0

        # (c) Stale finished signal from an old thread cannot finalize current one.
        cur = rt2._thread
        class _Old(QThread):
            pass
        old_t = _Old()
        rt2._on_thread_finished(thread_obj=old_t)
        assert rt2._thread is cur and cur.isRunning(), "stale finished finalized new session"

        # (d) Close window while recording -> video finalized, playable & registered.
        assert wait_until(lambda: rt2._thread is not None and rt2._thread.frames_written >= 10, timeout=5)
        cur_out = rt2._output_path
        closed = win2.close()
        assert closed, "window refused to close during clean shutdown"
        pump(0.1)
        assert not win2.isVisible(), "window still visible after close()"
        info = probe_video(cur_out)
        assert info["opened"] and info["frame_count"] > 0, "close produced unopenable MP4"
        recs = lib2.list_records()
        assert len(recs) >= 1 and any(r.path == cur_out for r in recs), \
            "close-finalized video missing from library"
        print(f"window close while recording finalized {info['frame_count']} frames "
              f"({info['duration_sec']:.2f}s) and registered it in library")
    finally:
        if win2.isVisible():
            win2.close()
        pump(0.05)
        win2.deleteLater()
    pump(0.05)


def test_shutdown_timeout_guard(tmp: str) -> None:
    _step("6. Shutdown timeout keeps window open instead of killing QThread")
    from config import Config
    from library.library_store import LibraryStore
    from app_window import MainWindow
    import ui.record_tab as rt_mod

    cfg = Config(path=os.path.join(tmp, "sh_cfg.json"))
    cfg.set("arduino_enabled", False)
    lib = LibraryStore(path=os.path.join(tmp, "sh_lib.json"))
    win = MainWindow(cfg, lib, test_source=True)
    win.show()
    rt = win._record_tab

    # Fake a thread that never finishes.
    class _HungThread:
        def isRunning(self):
            return True
        def stop(self):
            pass
        def wait(self, *a):
            return False

    rt._thread = _HungThread()
    orig_destroy = rt._destroy_arduino
    orig_cache_clear = rt_mod.clear_model_cache
    flags = {"arduino": False, "cache": False}
    rt._destroy_arduino = lambda: flags.__setitem__("arduino", True)
    rt_mod.clear_model_cache = lambda: flags.__setitem__("cache", True)

    # Accelerate monotonic clock so the 30s deadline expires immediately.
    real_mono = rt_mod.time.monotonic
    calls = {"n": 0}

    def fake_mono():
        calls["n"] += 1
        if calls["n"] <= 2:
            return real_mono()
        return real_mono() + 1000.0 * calls["n"]

    orig_mono = rt_mod.time.monotonic
    orig_warn = QMessageBox.warning
    rt_mod.time.monotonic = fake_mono
    QMessageBox.warning = lambda *a, **k: None
    try:
        assert rt.shutdown() is False, "hung thread shutdown must return False"
        assert not flags["arduino"] and not flags["cache"], \
            "arduino/model cache destroyed while thread still alive"
        assert rt._thread is not None, "hung thread reference dropped"
        # MainWindow.closeEvent must ignore close and keep the window open.
        win.show()
        assert win.close() is False
        assert win.isVisible(), "window closed despite recording shutdown timeout"
    finally:
        rt_mod.time.monotonic = orig_mono
        QMessageBox.warning = orig_warn
        rt_mod.clear_model_cache = orig_cache_clear
        rt._thread = None
        rt._destroy_arduino = orig_destroy
        win.close()
        win.deleteLater()
    pump(0.05)


def test_h264_and_transcode(tmp: str) -> None:
    _step("7. H.264 default encoding & non-destructive mp4v transcode")
    from transcode_h264 import transcode_file

    mp4v_path = os.path.join(tmp, "legacy_mp4v.mp4")
    w, codec = create_video_writer(mp4v_path, 15.0, 640, 480, fourcc="mp4v")
    assert w is not None and codec == "mp4v"
    for i in range(30):
        w.write(make_frame(640, 480, i * 7))
    w.release()

    size_before = os.path.getsize(mp4v_path)
    mtime_before = os.path.getmtime(mp4v_path)
    r = transcode_file(mp4v_path)
    print("transcode result:", r["status"], r["reason"])
    assert r["status"] == "converted", r
    assert os.path.getsize(mp4v_path) == size_before
    assert os.path.getmtime(mp4v_path) == mtime_before, "source mtime changed!"
    out_info = probe_video(r["dst"])
    assert out_info["opened"] and out_info["fourcc"].lower() in ("avc1", "h264")
    assert abs(out_info["fps"] - 15.0) < 0.5
    assert 1.7 <= out_info["duration_sec"] <= 2.3

    # Already H.264 -> skipped.
    r2 = transcode_file(r["dst"])
    assert r2["status"] == "skipped", r2

    # Default writer auto -> H.264 on Windows Media Foundation.
    h264_path = os.path.join(tmp, "auto_h264.mp4")
    w3, c3 = create_video_writer(h264_path, 30.0, 640, 480)
    assert w3 is not None
    for i in range(20):
        w3.write(make_frame(640, 480, i * 10))
    w3.release()
    info3 = probe_video(h264_path)
    print(f"default writer fourcc={info3['fourcc']}, fps={info3['fps']}, "
          f"count={info3['frame_count']}")
    assert info3["opened"] and info3["frame_count"] == 20
    assert info3["fourcc"].lower() in ("avc1", "h264"), info3


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="br_reliability_")
    print("workdir:", tmp, flush=True)
    test_low_fps_camera_duration(tmp)
    test_mid_session_slowdown(tmp)
    test_slow_yolo_live(tmp)
    test_transient_and_persistent_failures(tmp)
    test_stop_races_and_zero_byte(tmp)
    test_ui_lifecycle_and_close(tmp)
    test_shutdown_timeout_guard(tmp)
    test_h264_and_transcode(tmp)
    pump(0.1)
    print("\n=== ALL RECORDING RELIABILITY CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
