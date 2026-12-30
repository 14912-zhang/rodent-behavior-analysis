# -*- coding: utf-8 -*-
"""Headless check for RodentFlow NOR with four host-tracked objects.

The RodentFlow engine only analyses objA/objB. This check verifies the Record
path: C/D markers survive the setup view, roles are 1 novel + 3 familiar, and
a live run writes rodentflow_objects.csv with four rows.

Run:  cd behavior_recorder && python _verify_rodentflow_nor4.py
"""

import csv
import os
import sys
import tempfile
import time

sys.path.insert(0, ".")

from PyQt5.QtCore import QCoreApplication

from analysis.rodentflow_live_thread import RodentFlowLiveThread
from camera.synthetic_source import SyntheticFrameSource
from external.rodentflow_engine import RodentFlowEngine
from external.rodentflow_live import RodentFlowLiveConfig, live_objects


def main() -> int:
    app = QCoreApplication.instance() or QCoreApplication([])
    engine = RodentFlowEngine()
    width, height = 640, 480
    setup = engine.default_setup("novel_object_recognition", width, height)
    view = engine.setup_view({
        "paradigm": "novel_object_recognition", "phase": "Test",
        "calibration": setup["calibration"], "params": setup["params"],
        "inference": {"stride": 1, "grayscale": True, "animalCount": 1,
                      "startTime": 0, "endTime": 0, "region": "arena",
                      "arenaMargin": 0.12, "coat": "dark"},
    }, width, height)

    calibration = dict(view["calibration"])
    markers = dict(calibration.get("markers") or {})
    markers["objC"] = {"x": 0.3, "y": 0.7}
    markers["objD"] = {"x": 0.7, "y": 0.7}
    calibration["markers"] = markers
    config = RodentFlowLiveConfig(
        task="novel_object_recognition", phase="Test", animals=1, coat="dark",
        provider="DML", stride=1, grayscale=True, calibration=calibration,
        params=view["params"], zones=view["zones"],
        pixels_per_cm=view.get("pixelsPerCM"), region=view.get("region"),
        object_count=4, novel_object="C", object_radius=2.5,
        explore_margin=2.0)

    # The engine's setup view must preserve the host C/D markers.
    roundtrip = engine.setup_view({
        "paradigm": "novel_object_recognition", "phase": "Test",
        "calibration": calibration, "params": view["params"],
        "inference": config.settings(),
    }, width, height)
    markers_after = roundtrip.get("calibration", {}).get("markers") or {}
    assert "objC" in markers_after and "objD" in markers_after, markers_after

    objects = live_objects(config, width, height)
    assert [obj["label"] for obj in objects] == ["A", "B", "C", "D"]
    assert [obj["role"] for obj in objects] == [
        "familiar", "familiar", "novel", "familiar"]

    tmp = tempfile.mkdtemp(prefix="rf_nor4_verify_")
    output = os.path.join(tmp, "NOR4.mp4")
    thread = RodentFlowLiveThread(
        None, output, width, height, 30.0, config,
        frame_source=SyntheticFrameSource(width, height, 30.0))
    results = []
    thread.session_finished.connect(lambda result, path: results.append(result))
    thread.start()
    deadline = time.time() + 60.0
    while thread.isRunning() and thread.frames_written < 25 and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    thread.stop()
    thread.wait(180000)
    app.processEvents()

    assert thread.finished_ok
    assert results, "no analysis result"
    result = results[0]
    assert result.metrics, "engine A/B metrics missing"
    object_csv = os.path.join(thread.run_dir, "rodentflow_objects.csv")
    assert os.path.isfile(object_csv), object_csv
    with open(object_csv, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4, rows
    assert {row["object"] for row in rows} == {"A", "B", "C", "D"}
    assert next(row for row in rows if row["object"] == "C")["role"] == "novel"
    assert next(row for row in rows if row["object"] == "C")["inferred_by"] == "host"

    print("RodentFlow NOR4 check OK: 4 objects, 1 novel, {} engine metrics.".format(
        len(result.metrics)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
