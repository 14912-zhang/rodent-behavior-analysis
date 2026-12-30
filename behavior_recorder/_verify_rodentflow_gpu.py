# -*- coding: utf-8 -*-
"""Read-only GPU check for RodentFlow live ONNX inference.

Run:  cd behavior_recorder && python _verify_rodentflow_gpu.py

Prints the ONNX Runtime providers, verifies that a DML session is actually
selected when DirectML is available, and compares warmed DML/CPU latency.
It does not record or touch the camera.
"""

import statistics
import sys
import time

sys.path.insert(0, ".")

import numpy as np

from external.rodentflow_engine import RodentFlowEngine
from external.rodentflow_onnx import FramePreparer, OnnxPoseModel


def main() -> int:
    import onnxruntime as ort
    available = ort.get_available_providers()
    print("onnxruntime:", ort.__version__)
    print("providers:", available)

    engine = RodentFlowEngine()
    setup = engine.default_setup("open_field", 640, 480)
    settings = {
        "stride": 1, "grayscale": True, "animalCount": 1,
        "startTime": 0, "endTime": 0, "region": "arena",
        "arenaMargin": 0.12, "coat": "dark",
    }
    plan = engine.plan_run(settings, setup["calibration"], 640, 480)
    gpu = OnnxPoseModel(plan["modelName"], provider="DML")
    cpu = OnnxPoseModel(plan["modelName"], provider="CPU")
    print("gpu backend:", gpu.backend_label, gpu.providers,
          "fallback:", gpu.fallback_reason or "-")
    print("cpu backend:", cpu.backend_label, cpu.providers)

    preparer = FramePreparer(gpu, True)
    frame = np.zeros((480, 640, 4), np.uint8)
    frame[:, :, :3] = 100
    tensor, _ = preparer.prepare(frame, plan["crop"], 640, 480)

    def median_ms(model):
        model.run(tensor)                       # graph/DML warm-up
        samples = []
        for _ in range(10):
            started = time.perf_counter()
            model.run(tensor)
            samples.append((time.perf_counter() - started) * 1000.0)
        return statistics.median(samples)

    if "DmlExecutionProvider" in available:
        assert gpu.using_gpu, "DirectML is available but the session is not GPU"
        assert gpu.providers[0] == "DmlExecutionProvider", gpu.providers
        assert gpu.backend_label == "GPU (DirectML)"
        gpu_ms = median_ms(gpu)
        cpu_ms = median_ms(cpu)
        print("latency: DML {:.1f} ms/frame | CPU {:.1f} ms/frame".format(
            gpu_ms, cpu_ms))
        print("RodentFlow GPU check OK (DirectML).")
    else:
        print("DirectML not available; CPU fallback is expected:")
        print("  ", gpu.fallback_reason)
        assert not gpu.using_gpu
        assert gpu.providers[0] == "CPUExecutionProvider"
        print("RodentFlow GPU check skipped (CPU-only onnxruntime).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
