# -*- coding: utf-8 -*-
"""ONNX pose inference and the exact frame preparation RodentFlow expects.

The RodentFlow engine does not run the model: the host decodes the frame,
prepares the tensor, runs ONNX Runtime and pushes the raw model output into
``rf_run_frame``. These helpers mirror ``src/RodentFlow.Core/FramePreparation.cs``
(crop → optional grayscale → letterbox 114 → RGB planar 0–1) so the engine's
letterbox inverse puts keypoints back in the right place.

Models are the FP32 exports shipped with the Store app and copied to
``RodentFlow-Windows/models``. The engine still names them ``*_int8``; matching
is by the text before the first underscore (OnnxPoseModel.cs).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import cv2
import numpy as np

from external.rodentflow import workspace_models_dir

MODEL_FILES = (
    ("MousePose6DyadBW", "MousePose6DyadBW_960_fp32.onnx"),
    ("MousePose6Dyad", "MousePose6Dyad_960_fp32.onnx"),
    ("WhiteMousePose6", "WhiteMousePose6_960_fp32.onnx"),
    ("MousePose6", "MousePose6_960_fp32.onnx"),
    ("GroupPose6", "GroupPose6_960_fp32.onnx"),
    ("CylinderPose7", "CylinderPose7_640_fp32.onnx"),
)

PAD_VALUE = 114
KEYPOINT_NAMES = ("nose", "left_ear", "right_ear", "neck", "body_center", "tail_base")
SKELETON = ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5))


class OnnxModelError(RuntimeError):
    """Model file, metadata or shape is not usable."""


def model_path_for(engine_model_name: str,
                   models_dir: Optional[str] = None) -> str:
    """Map an engine model name (``MousePose6_960_int8``) to its ONNX file."""
    folder = models_dir or workspace_models_dir()
    for prefix, filename in MODEL_FILES:
        if engine_model_name.startswith(prefix):
            path = os.path.join(folder, filename)
            if os.path.isfile(path):
                return path
            raise OnnxModelError(
                "Missing ONNX model {} for engine model {}".format(path, engine_model_name))
    raise OnnxModelError("Unknown RodentFlow engine model: {}".format(engine_model_name))


def round_away(value: float) -> int:
    """Swift's ``rounded()`` / C#'s ``AwayFromZero`` (not Python's banker's rounding)."""
    return int(np.floor(value + 0.5)) if value >= 0 else int(np.ceil(value - 0.5))


def plan_letterbox(input_width: float, input_height: float,
                   model_width: int, model_height: int):
    gain = min(model_height / input_height, model_width / input_width)
    scaled_w = round_away(input_width * gain)
    scaled_h = round_away(input_height * gain)
    pad_x = round_away((model_width - scaled_w) / 2 - 0.1)
    pad_y = round_away((model_height - scaled_h) / 2 - 0.1)
    return gain, scaled_w, scaled_h, pad_x, pad_y


def _normalized_provider(provider: str) -> str:
    """Map UI/config aliases onto the three supported backends."""
    value = (provider or "DML").strip().upper()
    if value in ("GPU", "DML", "DIRECTML", "DIRECT ML"):
        return "DML"
    if value == "CUDA":
        return "CUDA"
    return "CPU"


def _provider_attempts(provider: str, available: list) -> list:
    """Ordered provider lists: CUDA first when present, then DirectML, then CPU."""
    wanted = _normalized_provider(provider)
    attempts = []
    if wanted != "CPU":
        if wanted in ("DML", "CUDA") and "CUDAExecutionProvider" in available:
            attempts.append([("CUDAExecutionProvider", {"device_id": 0}),
                             "CPUExecutionProvider"])
        if wanted in ("DML", "CUDA") and "DmlExecutionProvider" in available:
            attempts.append(["DmlExecutionProvider", "CPUExecutionProvider"])
    attempts.append(["CPUExecutionProvider"])
    return attempts


def _session_options(ort, providers) -> "ort.SessionOptions":
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    first = providers[0]
    name = first[0] if isinstance(first, tuple) else first
    if name == "DmlExecutionProvider":
        # Matches the Windows app: DirectML needs sequential execution and
        # reusing memory patterns is not supported by the DML EP.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
    return options


_BACKEND_LABELS = {
    "CUDAExecutionProvider": "GPU (CUDA)",
    "DmlExecutionProvider": "GPU (DirectML)",
    "CPUExecutionProvider": "CPU",
}


class OnnxPoseModel:
    """One ONNX Runtime session for one pose model."""

    def __init__(self, engine_model_name: str, models_dir: Optional[str] = None,
                 provider: str = "DML") -> None:
        import onnxruntime as ort
        self.path = model_path_for(engine_model_name, models_dir)
        self.requested_provider = _normalized_provider(provider)
        self.available_providers = list(ort.get_available_providers())
        self.fallback_reason = ""
        errors = []
        session = None
        for attempt in _provider_attempts(provider, self.available_providers):
            try:
                session = ort.InferenceSession(
                    self.path, sess_options=_session_options(ort, attempt),
                    providers=attempt)
                break
            except Exception as exc:   # DML/CUDA can fail on driver/ops
                name = attempt[0][0] if isinstance(attempt[0], tuple) else attempt[0]
                errors.append("{}: {}".format(name, exc))
                session = None
        if session is None:
            raise OnnxModelError(
                "Cannot create ONNX Runtime session for {}: {}".format(
                    os.path.basename(self.path), "; ".join(errors)))
        self.session = session
        self._active_providers = list(session.get_providers())
        active = self._active_providers[0] if self._active_providers else "CPUExecutionProvider"
        if self.requested_provider != "CPU" and active == "CPUExecutionProvider":
            if not any(p in self.available_providers
                       for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
                self.fallback_reason = (
                    "CUDA/DirectML providers are not available in this "
                    "onnxruntime package")
            else:
                self.fallback_reason = "; ".join(errors) or "GPU session failed"
        self.input = self.session.get_inputs()[0]
        self.output = self.session.get_outputs()[0]
        shape = list(self.input.shape)
        if len(shape) != 4 or shape[1] != 3 or not isinstance(shape[2], int):
            raise OnnxModelError("Unsupported model input shape: {}".format(shape))
        self.model_width = int(shape[3])
        self.model_height = int(shape[2])
        out_shape = list(self.output.shape)
        if len(out_shape) != 3:
            raise OnnxModelError("Unsupported model output shape: {}".format(out_shape))
        self.output_shape = (int(out_shape[0]), int(out_shape[1]), int(out_shape[2]))

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        declared = meta.get("rodentflow.model") or ""
        prefix = engine_model_name.split("_", 1)[0]
        if declared and not declared.startswith(prefix):
            raise OnnxModelError(
                "ONNX model {} declares '{}', the plan asked for '{}'".format(
                    os.path.basename(self.path), declared, engine_model_name))

    @property
    def providers(self):
        return self.session.get_providers()

    @property
    def active_provider(self) -> str:
        providers = self.providers
        return providers[0] if providers else "CPUExecutionProvider"

    @property
    def backend_label(self) -> str:
        return _BACKEND_LABELS.get(self.active_provider, self.active_provider)

    @property
    def using_gpu(self) -> bool:
        return self.active_provider in ("CUDAExecutionProvider",
                                        "DmlExecutionProvider")

    def warmup(self) -> None:
        """Pay the first-call graph/DML initialisation before live frames."""
        blank = np.zeros(
            (1, 3, self.model_height, self.model_width), dtype=np.float32)
        self.session.run([self.output.name], {self.input.name: blank})

    def run(self, tensor: np.ndarray) -> np.ndarray:
        value = self.session.run([self.output.name], {self.input.name: tensor})[0]
        return np.asarray(value, dtype=np.float32)


class FramePreparer:
    """Reusable tensor buffer for one recording (960 × 960 × 3 floats)."""

    def __init__(self, model: OnnxPoseModel, grayscale: bool = True) -> None:
        self.model = model
        self.grayscale = bool(grayscale)
        self.tensor = np.empty(
            (1, 3, model.model_height, model.model_width), dtype=np.float32)

    def prepare(self, frame_bgra: np.ndarray, crop: dict,
                frame_width: int, frame_height: int):
        """Fill the tensor; returns (tensor, bgra_for_abi).

        ``frame_bgra`` is the decoded upright frame at the buffer's own size;
        the crop is expressed in whole-frame pixels, so it is scaled when the
        frame was decoded at a reduced size.
        """
        pixels = frame_bgra
        buf_h, buf_w = pixels.shape[:2]
        scale_x = buf_w / float(frame_width)
        scale_y = buf_h / float(frame_height)
        x = max(0, min(buf_w - 1, int(round(crop["x"] * scale_x))))
        y = max(0, min(buf_h - 1, int(round(crop["y"] * scale_y))))
        w = max(1, min(buf_w - x, int(round(crop["width"] * scale_x))))
        h = max(1, min(buf_h - y, int(round(crop["height"] * scale_y))))
        source = pixels[y:y + h, x:x + w]

        crop_width = float(crop["width"])
        crop_height = float(crop["height"])
        _, scaled_w, scaled_h, pad_x, pad_y = plan_letterbox(
            crop_width, crop_height, self.model.model_width, self.model.model_height)
        tensor = self.tensor
        tensor.fill(PAD_VALUE / 255.0)
        if scaled_w <= 0 or scaled_h <= 0 or source.size == 0:
            return tensor, pixels

        resized = cv2.resize(source, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
        if self.grayscale:
            gray = cv2.cvtColor(resized[:, :, :3], cv2.COLOR_BGR2GRAY)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(resized[:, :, :3], cv2.COLOR_BGR2RGB)

        height, width = rgb.shape[:2]
        dst = tensor[0]
        x0, y0 = pad_x, pad_y
        x1, y1 = x0 + width, y0 + height
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(self.model.model_width, x1), min(self.model.model_height, y1)
        if cx1 > cx0 and cy1 > cy0:
            dst[0, cy0:cy1, cx0:cx1] = rgb[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, 0] / 255.0
            dst[1, cy0:cy1, cx0:cx1] = rgb[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, 1] / 255.0
            dst[2, cy0:cy1, cx0:cx1] = rgb[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, 2] / 255.0
        return tensor, pixels


def poses_to_pixels(poses, frame_width: int, frame_height: int):
    """Return one nose/body-centre point per detected animal (whole-frame px)."""
    points = []
    for pose in poses or []:
        if not pose.get("detected"):
            continue
        xs = pose.get("x") or []
        ys = pose.get("y") or []
        if len(xs) >= 6 and len(ys) >= 6:
            points.append((float(xs[0]), float(ys[0]), float(xs[4]), float(ys[4])))
    return points


def draw_pose_overlay(frame_bgr, poses, zones=None, trail=None,
                      label: str = "", objects=None) -> np.ndarray:
    """Skeleton/keypoints + optional zone outlines, objects, trail and label."""
    out = frame_bgr.copy()
    height, width = out.shape[:2]
    for obj in objects or []:
        x, y = int(obj.get("x") or 0), int(obj.get("y") or 0)
        radius = obj.get("radius_px")
        margin = obj.get("margin_px")
        if radius is not None:
            cv2.circle(out, (x, y), max(1, int(radius)),
                       (60, 60, 220) if obj.get("role") == "novel"
                       else (200, 160, 20), 2, cv2.LINE_AA)
        if radius is not None and margin is not None:
            cv2.circle(out, (x, y), max(1, int(radius + margin)),
                       (150, 150, 150), 1, cv2.LINE_AA)
        cv2.circle(out, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
        text = "{} ({})".format(obj.get("label") or "", obj.get("role") or "")
        cv2.putText(out, text, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, text, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (30, 30, 30), 1, cv2.LINE_AA)
    if zones:
        for zone in zones:
            outline = zone.get("outline") or []
            points = [(int(p[0] * width), int(p[1] * height))
                      for p in outline if p and p[0] is not None and p[1] is not None]
            if len(points) >= 3:
                cv2.polylines(out, [np.array(points, dtype=np.int32)], True,
                              (0, 200, 255), 2, cv2.LINE_AA)
    if trail:
        points = [(int(x), int(y)) for x, y in trail if x is not None and y is not None]
        if len(points) >= 2:
            cv2.polylines(out, [np.array(points, dtype=np.int32)], False,
                          (0, 0, 255), 2, cv2.LINE_AA)
    for pose in poses or []:
        if not pose.get("detected"):
            continue
        xs = pose.get("x") or []
        ys = pose.get("y") or []
        confs = pose.get("kconf") or []
        points = []
        for i, (x, y) in enumerate(zip(xs, ys)):
            if x is None or y is None:
                points.append(None)
                continue
            visible = i >= len(confs) or confs[i] is None or float(confs[i]) >= 0.5
            points.append((int(x), int(y), visible))
        for a, b in SKELETON:
            if a < len(points) and b < len(points):
                pa, pb = points[a], points[b]
                if pa and pb and pa[2] and pb[2]:
                    cv2.line(out, pa[:2], pb[:2], (0, 255, 0), 2, cv2.LINE_AA)
        for point in points:
            if point and point[2]:
                cv2.circle(out, point[:2], 4, (0, 255, 0), -1, cv2.LINE_AA)
    if label:
        cv2.rectangle(out, (8, 8), (8 + 8 * len(label), 34), (255, 255, 255), -1)
        cv2.putText(out, label, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (30, 30, 30), 1, cv2.LINE_AA)
    return out
