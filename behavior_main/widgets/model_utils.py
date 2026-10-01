# -*- coding: utf-8 -*-
"""Shared helpers for YOLO model loading and TensorRT engine export.

Why this exists
---------------
The unified app's workers call ``model(frame)`` once per video frame. On a GPU
that is otherwise fast enough, inference is bottlenecked by per-call CPU
overhead *between* kernel launches inside the PyTorch eager-mode forward pass
(the GPU sits ~80 % idle waiting on the CPU). Exporting the model to a TensorRT
engine fuses the whole graph into a few kernels, removing that overhead --
typically a 3-8x speedup with no change to detection results.

Two functions matter to callers:

- ``prefer_engine(model_path)`` -- at analysis start, transparently swap a
  ``.pt`` for its previously-exported ``.engine`` sibling if one exists.
  Ultralytics loads ``.engine`` files via ``YOLO(path)`` unchanged, so workers
  need no edits beyond receiving the resolved path.

- ``export_engine(model_path, ...)`` -- build the ``.engine`` once per model.
  Engines are GPU/driver/CUDA-specific, so they must be (re)built on the machine
  that will run inference; do not ship them between machines.
"""

import os


def engine_path_for(model_path):
    """Return the sibling ``.engine`` path for a ``.pt``/``.onnx`` model.

    ``.../mouse.pt`` -> ``.../mouse.engine`` (same directory, same stem).
    """
    directory = os.path.dirname(model_path)
    stem = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(directory, stem + ".engine")


def _tensorrt_available():
    """True if the TensorRT runtime is importable (i.e. engines can be loaded here)."""
    try:
        import tensorrt  # noqa: F401
        return True
    except ImportError:
        return False


def prefer_engine(model_path):
    """Return the TensorRT engine path if a ``.engine`` sibling exists *and* TensorRT is
    installed, else the path unchanged.

    The TensorRT check is essential: an ``.engine`` can only be loaded by a Python
    env that has the ``tensorrt`` runtime. Without it, silently swapping a ``.pt``
    for a ``.engine`` would make ``YOLO(...)`` crash in envs that previously ran the
    ``.pt`` fine. So we only prefer the engine where it can actually run.
    """
    if model_path and model_path.lower().endswith((".pt", ".onnx")):
        engine = engine_path_for(model_path)
        if os.path.isfile(engine) and _tensorrt_available():
            return engine
    return model_path


def export_engine(model_path, half=True, imgsz=640, batch=1, log=None):
    """Export a YOLO ``.pt`` model to a TensorRT ``.engine`` and return its path.

    Builds a *static* engine for input shape ``(batch, 3, imgsz, imgsz)``. The
    workers always infer single frames, so a static shape is fastest (no dynamic
    shape-selection overhead).

    Args:
        model_path: path to a ``.pt`` (or ``.onnx``) YOLO model.
        half: FP16 weights. Recommended on RTX GPUs.
        imgsz: square inference input size; must match what the model was
            trained/exported with (640 is the YOLO default).
        batch: static batch size (1 for the per-frame workers).
        log: optional ``callable(str)`` for progress messages.

    Returns:
        Path to the generated ``.engine`` file.

    Raises:
        RuntimeError: if TensorRT is unavailable, the model file is missing,
            or the export itself fails.
    """
    if not model_path or not os.path.isfile(model_path):
        raise RuntimeError(f"Model file not found: {model_path}")

    try:
        import tensorrt  # noqa: F401  (presence check; ultralytics imports it itself)
    except ImportError:
        raise RuntimeError(
            "TensorRT is not installed. Install it first:\n"
            "    pip install tensorrt\n"
            "The resulting engine is specific to this GPU + CUDA version."
        )

    from ultralytics import YOLO

    if log:
        log(f"Exporting {os.path.basename(model_path)} -> TensorRT engine "
            f"(half={half}, imgsz={imgsz}, batch={batch}). This can take a few minutes...")

    model = YOLO(model_path)
    engine_path = model.export(
        format="engine", half=half, imgsz=imgsz, batch=batch,
        dynamic=False, simplify=True,
    )
    engine_path = str(engine_path)

    if log:
        log(f"TensorRT engine exported: {engine_path}")
    return engine_path
