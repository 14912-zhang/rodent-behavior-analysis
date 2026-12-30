# -*- coding: utf-8 -*-
"""Headless checks for RodentFlow live recording (no camera required).

Covers:
  1. ABI load: version/catalogue/default setup/plan.
  2. ONNX model load + exact frame preparation + one inference.
  3. A synthetic-source recording through RodentFlowLiveThread with a fake
     Arduino: D8 markers, per-frame sidecars, frame-number alignment, pose.mpt
     and rf_analyze results.

Run:  cd behavior_recorder && python _verify_rodentflow_live.py
"""

import csv
import os
import sys
import tempfile
import time
import traceback

sys.path.insert(0, ".")

import numpy as np
from PyQt5.QtCore import QCoreApplication

from analysis.rodentflow_live_thread import RodentFlowLiveThread
from camera.synthetic_source import SyntheticFrameSource
from external.rodentflow_engine import RodentFlowEngine
from external.rodentflow_live import RodentFlowLiveConfig
from external.rodentflow_onnx import FramePreparer, OnnxPoseModel


class FakeArduino:
    def __init__(self):
        self.pulses = []

    def recording_started(self):
        self.pulses.append("start")

    def recording_stopped(self):
        self.pulses.append("stop")


def check(label, fn):
    try:
        fn()
        print("{} OK".format(label))
    except Exception:
        traceback.print_exc()
        sys.exit(1)


def _engine_and_plan():
    engine = RodentFlowEngine()
    version = engine.version()
    assert version.get("models"), "no engine models"
    catalogue = engine.catalogue()
    assert len(catalogue.get("paradigms") or []) >= 27, "catalogue missing tasks"
    setup = engine.default_setup("open_field", 640, 480)
    settings = {
        "stride": 1, "grayscale": True, "animalCount": 1,
        "startTime": 0, "endTime": 0, "region": "arena",
        "arenaMargin": 0.12, "coat": "dark",
    }
    plan = engine.plan_run(settings, setup["calibration"], 640, 480)
    assert plan["modelName"].startswith("MousePose6")
    import onnxruntime as ort
    available = ort.get_available_providers()
    model = OnnxPoseModel(plan["modelName"], provider="DML")
    assert model.model_width == 960 and model.model_height == 960
    if "DmlExecutionProvider" in available:
        assert model.using_gpu, model.providers
        assert model.providers[0] == "DmlExecutionProvider", model.providers
        assert model.backend_label == "GPU (DirectML)"
    else:
        assert not model.using_gpu
        assert model.fallback_reason, "CPU fallback should explain why"
    cpu = OnnxPoseModel(plan["modelName"], provider="CPU")
    assert cpu.providers[0] == "CPUExecutionProvider", cpu.providers
    assert not cpu.using_gpu

    preparer = FramePreparer(model, True)
    frame = np.zeros((480, 640, 4), np.uint8)
    frame[:, :, :3] = 90
    tensor, _ = preparer.prepare(frame, plan["crop"], 640, 480)

    def median_ms(target, iterations=8):
        target.run(tensor)      # warm-up
        times = []
        for _ in range(iterations):
            started = time.perf_counter()
            target.run(tensor)
            times.append((time.perf_counter() - started) * 1000.0)
        return sorted(times)[len(times) // 2]

    output = model.run(tensor)
    assert output.shape[0] == 1 and output.shape[1] == 300
    gpu_ms = median_ms(model)
    cpu_ms = median_ms(cpu)
    print("  engine {} / {} tasks / model {}".format(
        version.get("version"), len(catalogue["paradigms"]),
        os.path.basename(model.path)))
    print("  backend: {} {} | median {:.1f} ms (CPU {:.1f} ms)".format(
        model.backend_label, model.providers, gpu_ms, cpu_ms))


def _live_run():
    app = QCoreApplication.instance() or QCoreApplication([])
    tmp = tempfile.mkdtemp(prefix="rf_live_verify_")
    output = os.path.join(tmp, "RF_verify.mp4")
    source = SyntheticFrameSource(width=640, height=480, fps=30.0)
    config = RodentFlowLiveConfig(task="open_field", animals=1, coat="dark",
                                  provider="DML", stride=1, grayscale=True)
    arduino = FakeArduino()
    thread = RodentFlowLiveThread(
        None, output, 640, 480, 30.0, config, frame_source=source,
        arduino=arduino)
    results = []
    thread.session_finished.connect(lambda result, path: results.append(result))
    thread.start()

    deadline = time.time() + 60.0
    while thread.isRunning() and thread.frames_written < 30 and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    thread.stop()
    thread.wait(180000)
    app.processEvents()

    assert thread.finished_ok, "recording did not finish cleanly"
    assert arduino.pulses == ["start", "stop"], arduino.pulses
    assert results, "no session_finished result"
    result = results[0]
    assert result.metrics, "no metrics parsed"
    assert result.frames, "no per-frame metrics"

    base = os.path.splitext(output)[0]
    frames_path = base + ".rodentflow_frames.csv"
    analysis_path = os.path.join(thread.run_dir, "rodentflow_analysis.csv")
    ttl_path = base + ".rodentflow_ttl.csv"
    for path in (frames_path, analysis_path, ttl_path, thread.run_dir):
        assert os.path.exists(path), path

    with open(frames_path, "r", encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    with open(analysis_path, "r", encoding="utf-8") as handle:
        analysis = list(csv.DictReader(handle))
    assert frames and analysis
    assert len(analysis) <= len(frames)
    for row in analysis:
        index = int(row["frame_index"])
        assert index < len(frames)
        assert int(frames[index]["frame"]) == index + 1, "frame misalignment"
    statuses = {row["status"] for row in analysis}
    assert "analyzed" in statuses

    with open(ttl_path, "r", encoding="utf-8") as handle:
        ttl = list(csv.DictReader(handle))
    events = {row["event"] for row in ttl}
    assert "D8_START" in events and "D8_STOP" in events, events
    assert "D9_HIGH" not in events and "D9_LOW" not in events, events

    print("  run {}: {} frames, {} analysed, {} metrics, {} TTL rows".format(
        os.path.basename(thread.run_dir), len(frames),
        sum(1 for row in analysis if row["status"] == "analyzed"),
        len(result.metrics), len(ttl)))


def main():
    print("RodentFlow live checks")
    check("ABI + ONNX", _engine_and_plan)
    check("synthetic live recording", _live_run)
    print("\nAll RodentFlow live checks OK.")


if __name__ == "__main__":
    main()
