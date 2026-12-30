#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Headless checks for behavior_main's OFT event segmentation.

Verifies:
  - Event/CamTS loaders: recorder sidecar (1-based, ISO wall clock), legacy
    schema, BOM headers, milliseconds, textual event types, instant events;
  - clock/unit resolution: relative seconds, milliseconds, frames, absolute;
  - overlap-proportional aggregation: full-window totals match the session,
    adjacent windows partition distance, 100% center time is reachable,
    short windows and zero-duration events are explicit;
  - analyzer step time (the legacy 3/fps-on-a-5-frame-stride bug);
  - widget wiring: auto-match, validation status, worker constructor args;
  - Excel export: Event sheets + per-video workbooks.

Run:  cd behavior_main && python _verify_oft_events.py
"""

import os
import sys
import tempfile

sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication

from modules.oft.event_analysis import (
    build_event_rows, build_type_summary, find_event_files, load_camts_csv,
    load_event_csv, resolve_events,
)
from modules.oft.models import OFTFrameData, OFTMetrics, OFTVideoResult
from modules.oft.analyzer import OFTAnalyzer


STEP_DT = 5.0 / 30.0


def _write(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _recorder_camts(path, frames=121):
    lines = ["frame,time_sec,wall_clock,fps"]
    for frame in range(1, frames + 1):
        seconds = (frame - 1) / 30.0
        lines.append("{},{:.6f},2026-11-24T10:00:{:02d}.{:06d},30".format(
            frame, seconds, int(seconds) % 60,
            int((seconds % 1) * 1_000_000)))
    _write(path, "\n".join(lines) + "\n")


def _legacy_camts(path, frames=121, epoch=1_700_000_000.0):
    lines = ["frame_index,timestamp"]
    for frame in range(frames):
        lines.append("{},{:.6f}".format(frame, epoch + frame / 30.0))
    _write(path, "\n".join(lines) + "\n")


def _events(path, rows, header="start_time,end_time,event_type"):
    lines = [header] + [",".join(str(v) for v in row) for row in rows]
    _write(path, "\n".join(lines) + "\n")


def _frame_data(samples=121, center=True, step_cm=1.0):
    rows = []
    for i in range(samples):
        rows.append(OFTFrameData(
            frame=i + 1, frame_index=i, time_sec=i * STEP_DT,
            position=(100.0, 100.0), in_center=center,
            is_resting=False,
            step_dist_cm=(step_cm if i else 0.0),
            step_center_dist_cm=(step_cm if (i and center) else 0.0),
            step_center_time_sec=(STEP_DT if (i and center) else 0.0),
            timestamp=1_700_000_000.0 + i * STEP_DT,
            relative_time=i * STEP_DT,
        ))
    return rows


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    tmp = tempfile.mkdtemp(prefix="oft_events_")

    # -- 1. loader compatibility ------------------------------------------
    cam_rec = os.path.join(tmp, "rec.timestamps.csv")
    _recorder_camts(cam_rec)
    clock = load_camts_csv(cam_rec)
    assert clock.frame_basis == 1, clock.frame_basis
    assert clock.frame_times[0] == 0.0
    assert abs(clock.frame_times[120] - 4.0) < 1e-6
    assert len(clock.frame_abs) == 121 and clock.frame_abs[0] > 1.7e9

    cam_legacy = os.path.join(tmp, "legacy_camts.csv")
    _legacy_camts(cam_legacy)
    clock_l = load_camts_csv(cam_legacy)
    assert clock_l.frame_basis == 0
    assert abs(clock_l.frame_times[0]) < 1e-9
    assert abs(clock_l.frame_times[120] - 4.0) < 1e-6

    ev_bom = os.path.join(tmp, "bom_events.csv")
    _events(ev_bom, [(0, 0.5, "rear"), (1.0, 2.0, "groom")],
            header="\ufeffstart_time,end_time,event_type")
    evf = load_event_csv(ev_bom)
    assert len(evf.events) == 2, len(evf.events)
    assert {e.type_label for e in evf.events} == {"rear", "groom"}
    assert {e.type_code for e in evf.events} == {1, 2}

    ev_instant = os.path.join(tmp, "instant_events.csv")
    _events(ev_instant, [(0.2, 0.2, 1), (0.5, 0.5, 1)])
    evi = load_event_csv(ev_instant)
    assert len(evi.events) == 2 and all(e.instant for e in evi.events)

    ev_mixed = os.path.join(tmp, "mixed_events.csv")
    _write(ev_mixed, "start_time,end_time,event_type\n0,1,rear\nbad,2,1\n")
    evm = load_event_csv(ev_mixed)
    assert len(evm.events) == 1 and evm.warnings
    print("Event/CamTS loaders OK (sidecar, legacy, BOM, types, instant)")

    # -- 2. clock / unit resolution ----------------------------------------
    frames = _frame_data()
    seconds = os.path.join(tmp, "seconds_events.csv")
    _events(seconds, [(0, 5, 1), (5, 10, 1)])
    evs = load_event_csv(seconds).events
    norm, info = resolve_events(evs, clock, duration=4.0, video_fps=30.0)
    assert (info.mode, info.unit) == ("relative", "seconds"), (info.mode, info.unit)
    assert norm[-1].end == 10

    ms_ev = os.path.join(tmp, "ms_events.csv")
    _events(ms_ev, [(0, 5000, 1), (5000, 10000, 1)])
    norm, info = resolve_events(load_event_csv(ms_ev).events, clock,
                                duration=4.0, video_fps=30.0)
    assert info.unit == "milliseconds", info.unit
    assert norm[-1].end == 10.0

    frames_ev = os.path.join(tmp, "frame_events.csv")
    _events(frames_ev, [(0, 60, 1), (60, 120, 1)])
    norm, info = resolve_events(load_event_csv(frames_ev).events, clock,
                                duration=4.0, video_fps=30.0)
    assert info.unit == "frames", info.unit
    assert abs(norm[-1].end - 4.0) < 1e-9

    epoch_ev = os.path.join(tmp, "epoch_events.csv")
    base = 1_700_000_000.0
    _events(epoch_ev, [(base, base + 2, 1), (base + 2, base + 4, 1)])
    norm, info = resolve_events(load_event_csv(epoch_ev).events, clock_l,
                                duration=4.0, video_fps=30.0)
    assert info.mode == "absolute", info.mode
    assert norm[-1].end == base + 4
    print("clock resolution OK (relative s, ms, frames, absolute epoch)")

    # -- 2b. auto-match naming conventions --------------------------------
    cam_dir = os.path.join(tmp, "camcase")
    os.makedirs(cam_dir)
    cam_video = os.path.join(cam_dir, "mouse01_cam_20260101_120000.mp4")
    open(cam_video, "wb").close()
    cam_event = os.path.join(cam_dir, "mouse01_events_20260101_120000.csv")
    _events(cam_event, [(0, 1, 1), (1, 2, 2)])
    cam_ts = os.path.join(cam_dir, "mouse01_timestamps.csv")
    _legacy_camts(cam_ts, frames=121, epoch=0.0)
    found_event, found_camts = find_event_files(cam_video)
    assert found_event == cam_event, found_event
    assert found_camts == cam_ts, found_camts

    fb_dir = os.path.join(tmp, "fallback")
    os.makedirs(fb_dir)
    fb_video = os.path.join(fb_dir, "OFT_20260101_120000.mp4")
    open(fb_video, "wb").close()
    fb_event = os.path.join(fb_dir, "OFT_events_20260101_120000.csv")
    _events(fb_event, [(0, 1, "rear")])
    fb_camts = os.path.join(fb_dir, "camera_time.csv")
    _legacy_camts(fb_camts, frames=121, epoch=0.0)
    found_event, found_camts = find_event_files(fb_video)
    assert found_event == fb_event, found_event
    assert found_camts == fb_camts, found_camts

    solo_dir = os.path.join(tmp, "solo")
    os.makedirs(solo_dir)
    solo_video = os.path.join(solo_dir, "solo.mp4")
    open(solo_video, "wb").close()
    solo_event = os.path.join(solo_dir, "solo_events.csv")
    _events(solo_event, [(0, 1, 1)])
    notes = []
    found_event, found_camts = find_event_files(solo_video, notes=notes)
    assert found_event == solo_event and found_camts is None
    assert any("frame clock" in line for line in notes), notes
    print("auto-match OK (_cam prefix, single-folder fallback, event-only)")

    # -- 2c. Chinese headers / semicolon delimiters -----------------------
    zh_event = os.path.join(tmp, "zh_events.csv")
    _write(zh_event, "开始时间;结束时间;事件类型\n0;1;理毛\n1;2;理毛\n")
    zh = load_event_csv(zh_event)
    assert len(zh.events) == 2 and zh.events[0].type_label == "理毛"
    zh_camts = os.path.join(tmp, "zh_camts.csv")
    _write(zh_camts, "帧号;时间戳\n" + "".join(
        "{};{}\n".format(i + 1, i / 30.0) for i in range(121)))
    zh_clock = load_camts_csv(zh_camts)
    assert len(zh_clock.frame_times) == 121 and zh_clock.frame_basis == 1
    print("Chinese headers + semicolon delimiters OK")

    # -- 3. aggregation correctness ---------------------------------------
    data = _frame_data(samples=121, center=True)
    ev_full = [type("E", (), dict(index=1, start=0.0, end=20.0,
                                  type_code=1, type_label="x", instant=False))()]
    # Aggregation runs on the 20 s axis of the synthetic frame data.
    cam_full = os.path.join(tmp, "full.timestamps.csv")
    _recorder_camts(cam_full, frames=601)
    _, info = resolve_events(ev_full, load_camts_csv(cam_full),
                             duration=20.0, video_fps=30.0)
    assert (info.mode, info.unit) == ("relative", "seconds"), (info.mode, info.unit)
    rows, warns = build_event_rows("v.mp4", data, ev_full, info)
    assert not warns, warns
    row = rows[0]
    total_distance = sum(fd.step_dist_cm for fd in data)
    assert abs(row['Distance (cm)'] - total_distance) < 1e-6, row
    assert abs(row['Center Time (s)'] - 120 * STEP_DT) < 1e-6, row
    assert abs(row['Center Time (%)'] - 100.0) < 1e-6, row  # 60% cap is gone
    assert row['Coverage (%)'] == 100.0

    ev_split = [
        type("E", (), dict(index=1, start=0.0, end=10.0, type_code=1,
                           type_label="a", instant=False))(),
        type("E", (), dict(index=2, start=10.0, end=20.0, type_code=2,
                           type_label="b", instant=False))(),
    ]
    rows_split, _ = build_event_rows("v.mp4", data, ev_split, info)
    assert abs(rows_split[0]['Distance (cm)'] + rows_split[1]['Distance (cm)']
               - total_distance) < 1e-6
    type_rows = build_type_summary(rows_split)
    assert len(type_rows) == 2 and all(r['Events'] == 1 for r in type_rows)

    ev_short = [type("E", (), dict(index=1, start=0.0, end=0.1, type_code=1,
                                   type_label="a", instant=False))()]
    rows, _ = build_event_rows("v.mp4", data, ev_short, info)
    assert rows[0]['Samples'] >= 1 and 0 < rows[0]['Coverage (%)'] <= 100.0

    instant_rows, instant_warns = build_event_rows(
        "v.mp4", data,
        [type("E", (), dict(index=1, start=1.0, end=1.0, type_code=1,
                            type_label="i", instant=True))()], info)
    assert instant_rows[0]['Samples'] == 0 and instant_rows[0]['Duration (s)'] == 0

    print("aggregation OK (full-window totals, split partition, short, instant)")

    # -- 4. analyzer step-time fix ----------------------------------------
    class FakeRoi:
        scale_cm_per_pixel = 1.0
        @staticmethod
        def get_corrected_position(point):
            return point
        @staticmethod
        def is_in_square_area(point):
            return True
        @staticmethod
        def is_in_center_area(point):
            return True

    analyzer = OFTAnalyzer(FakeRoi(), fps=30.0)
    for i in range(121):
        analyzer.process_detection(i * OFTAnalyzer.FRAME_SKIP, 100.0, 100.0)
    metrics = analyzer.calculate_metrics()
    assert metrics.center_time_percent > 95.0, metrics.center_time_percent
    assert metrics.resting_percent > 60.0, metrics.resting_percent
    assert abs(analyzer.step_dt_sec - STEP_DT) < 1e-9
    print("analyzer step time OK (center {:.1f}%, resting {:.1f}%)".format(
        metrics.center_time_percent, metrics.resting_percent))

    # -- 5. widget wiring / auto-match / status ---------------------------
    import modules.oft.oft_widget as oft_widget

    video = os.path.join(tmp, "OFT_20260101_120000.mp4")
    open(video, "wb").close()
    _recorder_camts(video + ".timestamps.csv")
    _events(os.path.join(tmp, "OFT_20260101_120000_events.csv"),
            [(0, 1, 1), (1, 2, 2)])

    widget = oft_widget.OFTWidget()
    widget.video_paths.append(video)
    widget._update_video_nav()
    widget.chk_event.setChecked(True)  # triggers auto-match
    pair = widget.event_files.get(video) or [None, None]
    assert pair[0] and pair[1], pair
    assert os.path.basename(pair[0]).endswith("_events.csv")
    assert os.path.basename(pair[1]).endswith(".timestamps.csv")
    assert widget.event_status_label.text().startswith("✓ "), \
        widget.event_status_label.text()
    assert "1-based" in widget.event_status_label.text()

    os.remove(pair[1])
    _write(pair[1], "notframe,notime\n1,2\n")
    widget._event_validation.clear()
    widget._update_event_status()
    assert widget.event_status_label.text().startswith("✗ "), \
        widget.event_status_label.text()
    os.remove(pair[1])
    _recorder_camts(pair[1])
    widget._event_validation.clear()

    # Stale pairs must be re-matched, not block the scan.
    new_event = os.path.join(tmp, "OFT_20260101_120000_events_v2.csv")
    _events(new_event, [(0, 1, 1)])
    os.remove(pair[0])
    widget._auto_match_events()
    assert widget.event_files[video][0] == new_event, widget.event_files[video]

    # A camera clock is optional: event-only entries still reach the worker.
    widget.event_files[video][1] = None

    class FakeThread(QThread):
        progress = pyqtSignal(int, str)
        video_finished = pyqtSignal(object, str)
        all_finished = pyqtSignal()
        log = pyqtSignal(str)
        error = pyqtSignal(str)
        preview_frame = pyqtSignal(object, str, int)
        captured = {}

        def __init__(self, *args, **kwargs):
            super().__init__()
            FakeThread.captured = {"args": args, "kwargs": kwargs}

        def start(self):
            pass

        def isRunning(self):
            return False

        def stop(self):
            pass

        def pause(self):
            pass

        def resume(self):
            pass

    original = oft_widget.OFTAnalysisThread
    oft_widget.OFTAnalysisThread = FakeThread
    try:
        widget.model_path = os.path.abspath(__file__)  # any existing path
        widget.video_rois = {video: {
            'square_area': (0, 0, 650), 'arena_corners': None,
            'arena_size_px': 650, 'arena_size_cm': 40.0,
            'scale_cm_per_pixel': 40.0 / 650,
        }}
        widget._start_analysis()
        kwargs = FakeThread.captured["kwargs"]
        assert kwargs.get("enable_events") is True, kwargs
        assert video in kwargs.get("event_files", {}), kwargs.get("event_files")
        assert kwargs["event_files"][video][0] == new_event
        assert kwargs["event_files"][video][1] is None  # frame-clock fallback
    finally:
        oft_widget.OFTAnalysisThread = original
    print("widget wiring OK (auto-match, validation, worker args)")

    # -- 6. Excel export ---------------------------------------------------
    from unittest import mock

    result = OFTVideoResult(
        video_path=video, video_name="OFT_20260101_120000.mp4",
        metrics=OFTMetrics(total_time=20.0, total_distance_cm=120.0,
                           center_time_sec=20.0, center_time_percent=100.0),
        frame_data=data,
    )
    result.event_rows = [
        {'Video': result.video_name, 'Event': 1, 'Type': 'rear',
         'Type Code': 1, 'Start (s)': 0.0, 'End (s)': 2.0,
         'Duration (s)': 2.0, 'Samples': 12, 'Trajectory Points': 12,
         'Distance (cm)': 2.0, 'Center Distance (cm)': 2.0,
         'Center Time (s)': 2.0, 'Center Distance (%)': 100.0,
         'Center Time (%)': 100.0, 'Coverage (%)': 100.0},
    ]
    result.event_type_rows = build_type_summary(result.event_rows)
    widget.all_results = {video: result}
    export_path = os.path.join(tmp, "OFT_event_export.xlsx")
    with mock.patch.object(oft_widget.QFileDialog, "getSaveFileName",
                           return_value=(export_path, "")):
        widget._export_excel()
    assert os.path.isfile(export_path)
    sheets = pd.ExcelFile(export_path).sheet_names
    assert 'Event分段明细' in sheets and 'Event类型汇总' in sheets, sheets
    per_video = os.path.join(tmp, "OFT_20260101_120000_Event_Segment_Analysis.xlsx")
    assert os.path.isfile(per_video), per_video
    assert pd.read_excel(per_video, sheet_name='Event分段明细').shape[0] == 1
    print("Excel export OK (main + per-video event workbooks)")

    print("\nAll OFT event checks OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())