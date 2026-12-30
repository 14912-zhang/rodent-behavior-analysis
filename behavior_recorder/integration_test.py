# -*- coding: utf-8 -*-
"""Full GUI integration test: live record + analysis -> results -> export.

Drives the real MainWindow (test-source mode) through the headline workflow:
select the EPM paradigm, simulate ROI calibration programmatically, record
~3 s of synthetic video WITH live EPM analysis running (overlay + metrics),
then verify the session's results are ready in-tab (trajectory / data table)
and that Excel export works without re-analysis. Requires ultralytics; skips
the analysis-dependent assertions if it is missing.

Also covers the per-session sidecars: the per-frame ``.timestamps.csv`` written
by the recording thread, and the ``.events.csv`` exploration intervals the
Record tab writes for NOR.
"""

import csv
import os
import sys
import tempfile
import time

sys.path.insert(0, '.')

# Windows GUI platform plugin; needed in headless/CI-like shells where the
# default platform selection can fail.
os.environ.setdefault('QT_QPA_PLATFORM', 'windows')

from PyQt5.QtCore import QTime
from PyQt5.QtWidgets import QApplication, QFileDialog

from app_window import MainWindow
from config import Config
from library.library_store import LibraryStore
from theme import STYLESHEET


def wait_until(cond, timeout=240, step=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if cond():
            return True
        time.sleep(step)
    return False


def main() -> int:
    global app
    tmp = tempfile.mkdtemp(prefix="br_integ_")
    print(f"workdir: {tmp}")
    cfg = Config(path=os.path.join(tmp, "config.json"))
    lib = LibraryStore(path=os.path.join(tmp, "library.json"))

    app = QApplication([])
    app.setStyleSheet(STYLESHEET)
    win = MainWindow(cfg, lib, test_source=True)
    win.show()
    print("window shown", flush=True)

    # --- 1. pre-recording live preview (test-source) ----------------------
    rt = win._record_tab
    rt._dir_edit.setText(tmp)
    rt._res_combo.setCurrentText("640x480")
    rt._toggle_preview()
    assert wait_until(lambda: rt._preview_thread is not None
                      and rt._preview_thread.isRunning(), timeout=10), \
        "preview did not start"
    assert wait_until(lambda: rt._preview._source_pixmap is not None,
                      timeout=10), "preview did not show frames"
    print("preview shows frames before recording")
    rt._toggle_preview()   # stop
    assert wait_until(lambda: rt._preview_thread is None, timeout=10)
    print("preview stopped")

    # --- 2. configure Record tab for live EPM analysis --------------------
    rt._tag_combo.setCurrentIndex(1)   # EPM -> enables live analysis
    assert rt._live_spec is not None and rt._live_spec.id == "epm"
    assert rt._model_edit.text(), "default model not auto-filled"
    assert rt._live_group_box.isVisible(), "live-analysis group not shown"
    print("paradigm:", rt._live_spec.id,
          "model:", os.path.basename(rt._model_edit.text()))

    try:
        from ultralytics import YOLO  # noqa: F401
    except ImportError:
        print("SKIP: ultralytics not installed — live analysis skipped.")
        return 0

    # --- 3. simulate calibration (programmatic EPM ROI at 640x480) --------
    from analysis.epm.roi_manager import ROIManager

    roi = ROIManager()
    roi.create_default_zones(320, 240, scale=0.1, roi_scale=1.0)
    roi._calibration_frame_shape = (480, 640)
    rt._live_roi_payload = (roi, {}, {})
    rt._live_roi_ref = ""
    rt._roi_status.setText("Calibrated")
    print("calibrated live ROI")

    # Deterministic detections: replace the live model loader with a fake
    # model that always reports a box at frame center (mouse.pt may not
    # recognize the synthetic blob). The rest of the UI flow stays real.
    import numpy as np

    class _Np:
        def __init__(self, a):
            self._a = a
        def cpu(self):
            return self
        def numpy(self):
            return self._a

    class _FakeModel:
        def __call__(self, frame, conf=0.5, iou=0.45, verbose=False):
            box = np.array([[300, 220, 340, 260]], dtype=np.float32)
            confs = np.array([0.9], dtype=np.float32)

            class _Boxes:
                xyxy = _Np(box)
                conf = _Np(confs)
                def __len__(self):
                    return 1

            class _Res:
                boxes = _Boxes()

            return [_Res()]

    import ui.record_tab as rt_module
    rt_module.get_model = lambda _path: _FakeModel()
    print("patched live model loader (deterministic detections)")

    # --- 4. record with live analysis + timed auto-stop ---------------------
    rt._autostop_check.setChecked(True)
    rt._duration_edit.setTime(QTime(0, 0, 3))   # auto-stop after 3 s
    rt._start_recording()
    print("recording started (live, auto-stop 3s)", flush=True)
    ok = wait_until(lambda: rt._thread is not None
                    and rt._thread.frames_written >= 10, timeout=15)
    assert ok, "recording did not start writing frames"
    assert rt._stop_timer is not None and rt._stop_timer.isActive(), \
        "auto-stop timer not active"
    print("writing frames in real time; auto-stop timer active", flush=True)
    # Live metrics should already be flowing while recording.
    ok = wait_until(lambda: rt._metrics_label.text() not in ("", "—"), timeout=10)
    assert ok, "no live metrics shown"
    print("live metrics flowing:", rt._metrics_label.text().splitlines()[0])
    # Do NOT stop manually: the 3 s timer must stop the recording itself.
    ok = wait_until(lambda: rt._thread is None, timeout=30)
    assert ok, "recording did not auto-stop"
    assert rt._stop_timer is None or not rt._stop_timer.isActive(), \
        "auto-stop timer not cleared"
    print("recording auto-stopped by timer", flush=True)
    print("recorded ->", os.path.basename(rt._output_path),
          "exists:", os.path.isfile(rt._output_path))
    # Wall-clock pacing regression: a 3 s recording must produce a ~3 s video
    # (previously real-camera or synthetic pacing mismatches compressed time).
    from camera.video_writer import probe_video
    vid_info = probe_video(rt._output_path)
    assert vid_info["opened"] and vid_info["frame_count"] > 0, vid_info
    print(f"video container: {vid_info['duration_sec']:.3f}s, "
          f"{vid_info['frame_count']} frames @ {vid_info['fps']:.2f} fps, "
          f"fourcc={vid_info['fourcc']}")
    assert 2.5 <= vid_info["duration_sec"] <= 4.0, \
        f"video duration {vid_info['duration_sec']:.3f}s does not match 3s auto-stop"

    # Per-frame timestamp sidecar (camera/session_log.py), written by the
    # live thread for the real UI path.
    from camera.session_log import timestamp_path_for
    ts_path = timestamp_path_for(rt._output_path)
    assert os.path.isfile(ts_path), f"missing timestamp log: {ts_path}"
    with open(ts_path, newline="", encoding="utf-8") as f:
        ts_rows = list(csv.reader(f))
    assert ts_rows[0] == ["frame", "time_sec", "wall_clock", "fps"], ts_rows[0]
    ts_data = ts_rows[1:]
    assert len(ts_data) >= 80, f"too few timestamp rows: {len(ts_data)}"
    # Frame numbers are 1-based and contiguous with the written frame count.
    assert int(ts_data[-1][0]) == len(ts_data), (
        f"last frame {ts_data[-1][0]} != row count {len(ts_data)}")
    print(f"timestamps: {len(ts_data)} rows -> {os.path.basename(ts_path)}")
    # EPM produces no exploration events, so no events sidecar may appear.
    assert not os.path.isfile(rt._output_path + ".events.csv"), \
        "EPM should not write an events CSV"

    # --- 5. results ready in-tab (no auto-navigation to Analyze) ----------
    assert rt._live_result is not None, "no live result produced"
    assert rt._live_result.status == "completed", rt._live_result.status
    assert win._tabs.currentWidget() is rt, "should stay on the Record tab"
    live_positions = rt._live_spec.positions_of(rt._live_result)
    assert len(live_positions) > 0, "no live detections"
    assert len(rt._traj_canvas.fig.axes) >= 1, "trajectory canvas empty"
    assert rt._table.rowCount() >= 1, "data table empty"
    assert rt._excel_btn.isEnabled()
    print(f"live result: {len(live_positions)} detections, "
          f"status={rt._live_result.status}, stayed on Record tab")

    # --- 5b. result-plot color controls (trajectory color + heatmap cmap) --
    assert rt._traj_color_btn.isEnabled(), "trajectory color button not enabled"
    assert rt._heat_cmap_combo.isEnabled(), "heatmap colormap combo not enabled"
    orig_cmap = rt._heat_cmap_combo.currentText()
    rt._heat_cmap_combo.setCurrentText("jet")
    app.processEvents()
    assert rt._heat_cmap == "jet", "heatmap colormap not updated"
    assert len(rt._heat_canvas.fig.axes) >= 1, \
        "heatmap canvas empty after colormap redraw"
    rt._heat_cmap_combo.setCurrentText(orig_cmap)
    app.processEvents()
    from PyQt5.QtGui import QColor
    import PyQt5.QtWidgets as QtWidgets
    _orig_get_color = QtWidgets.QColorDialog.getColor
    QtWidgets.QColorDialog.getColor = lambda *a, **k: QColor("#00ff00")
    try:
        rt._pick_traj_color()
    finally:
        QtWidgets.QColorDialog.getColor = _orig_get_color
    assert rt._traj_color == "#00ff00", "trajectory color not updated"
    assert len(rt._traj_canvas.fig.axes) >= 1, \
        "trajectory canvas empty after color redraw"
    print("result-plot colors: heatmap cmap + trajectory color OK")

    # --- 6. ROI + library persistence --------------------------------------
    assert os.path.isfile(rt._output_path + ".roi.json"), "live ROI not saved"
    recs = lib.list_records("epm")
    assert len(recs) == 1 and recs[0].status == "ok", "library entry missing"
    print("library:", recs[0].filename, "tagged", recs[0].paradigm)

    # --- 7. export Excel (mock the save dialog) ----------------------------
    out_xlsx = os.path.join(tmp, "EPM_live.xlsx")
    QFileDialog.getSaveFileName = lambda *a, **k: (out_xlsx, "")
    rt._export_live_excel()
    assert os.path.isfile(out_xlsx), "Excel not exported"
    import openpyxl
    wb = openpyxl.load_workbook(out_xlsx)
    print("Excel sheets:", wb.sheetnames)
    assert "Summary" in wb.sheetnames
    print("Excel export OK ->", os.path.basename(out_xlsx))

    # --- 8. NOR exploration-event sidecar ----------------------------------
    # The Record tab writes <video>.events.csv through the paradigm's
    # events_of/events_header hooks. Drive the real NOR analyzer with a
    # scripted nose path and export through the tab's own writer.
    from analysis.nor.analyzer import NORAnalyzer
    from analysis.nor.roi_manager import NORZoneManager
    from analysis.registry import get_paradigm

    nor_spec = get_paradigm("nor")
    assert nor_spec.events_of is not None, "NOR must expose events_of"
    assert list(nor_spec.events_header or []), "NOR must expose events_header"

    zones = NORZoneManager()
    zones.add_circle("Novel A", "novel", 100, 100, 60)
    zones.add_circle("Fam B", "familiar", 300, 300, 60)
    nor_ana = NORAnalyzer(zones, 10.0)
    #           background -> Novel A (x2) -> background -> Fam B -> background
    for i, (x, y) in enumerate(
            [(10, 10), (100, 100), (100, 100), (10, 10), (300, 300), (10, 10)],
            start=1):
        nor_ana.add_detection(i, x, y, 1.0)
    nor_result = nor_spec.build_result(
        "NOR_scripted.mp4", "NOR_scripted.mp4", nor_ana, "completed")

    nor_out = os.path.join(tmp, "NOR_scripted.mp4")
    rt._write_events_csv(nor_spec, nor_result, nor_out)
    ev_path = os.path.splitext(nor_out)[0] + ".events.csv"
    assert os.path.isfile(ev_path), "NOR events CSV not written"
    with open(ev_path, newline="", encoding="utf-8") as f:
        ev_rows = list(csv.reader(f))
    assert ev_rows[0] == list(nor_spec.events_header), ev_rows[0]
    nor_m = nor_result.metrics
    entries = nor_m.novel_entries + nor_m.familiar_entries
    assert len(ev_rows) - 1 == entries, (
        f"event rows {len(ev_rows) - 1} != metric entries {entries}")
    assert [r[1] for r in ev_rows[1:]] == ["novel", "familiar"], ev_rows[1:]
    print(f"NOR events: {len(ev_rows) - 1} intervals "
          f"(matches {entries} metric entries)")
    for row in ev_rows[1:]:
        print("   ", row)

    win.close()
    app.processEvents()
    print("=== FULL INTEGRATION OK (live) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
