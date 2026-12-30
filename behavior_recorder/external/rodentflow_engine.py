# -*- coding: utf-8 -*-
"""ctypes binding for RodentFlowABI.dll (the installed Windows engine).

RodentFlow's engine is a Swift DLL that owns everything after the model:
pose decoding, identity tracking, the ``pose.mpt`` track file, kinematics,
assay metrics and export files. The host (this application) owns the video
decode, the exact frame preprocessing and the ONNX inference call, then pushes
each frame's raw model output into the engine.

The Store package path changes on every update and WindowsApps cannot be
enumerated, so the DLL is resolved through ``external.rodentflow.find_install``.
If the installed copy cannot be loaded (ACL or DLL search), a local copy under
``RodentFlow-Windows/runtime`` is tried.

Strings returned by the ABI are UTF-8 and caller-owned: copy the text and then
call ``rf_string_free``. All JSON requests use ``{"ok": false, "error": ...}``
on failure, which this module turns into :class:`RodentFlowEngineError`.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

from external.rodentflow import find_install

_HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(_HERE)
WORKSPACE_DIR = os.path.dirname(APP_DIR)

DLL_NAME = "RodentFlowABI.dll"
RUNTIME_DIR = os.path.join(WORKSPACE_DIR, "RodentFlow-Windows", "runtime")

# ctypes pointers must stay alive for the process lifetime.
_DLL_HANDLES: List[Any] = []
_DLL_DIRS: List[Any] = []
_LIB = None
_LOCK = threading.Lock()


class RodentFlowEngineError(RuntimeError):
    """Any ABI error: bad JSON, engine rejection, or a missing DLL."""


def _candidate_dirs() -> List[str]:
    dirs = []
    install = find_install()
    if install:
        dirs.append(install["install_dir"])
    dirs.append(RUNTIME_DIR)
    return dirs


def _bind(lib) -> None:
    def string_fn(name: str) -> None:
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_char_p]
        fn.restype = ctypes.c_void_p

    for name in ("rf_plan_run", "rf_catalogue", "rf_default_setup",
                 "rf_setup_view", "rf_move_handle", "rf_run_open",
                 "rf_analyze"):
        string_fn(name)

    lib.rf_run_progress.argtypes = [ctypes.c_int32]
    lib.rf_run_progress.restype = ctypes.c_void_p
    lib.rf_run_finish.argtypes = [ctypes.c_int32, ctypes.c_double]
    lib.rf_run_finish.restype = ctypes.c_void_p

    lib.rf_version.argtypes = []
    lib.rf_version.restype = ctypes.c_void_p
    lib.rf_string_free.argtypes = [ctypes.c_void_p]
    lib.rf_string_free.restype = None
    lib.rf_set_language.argtypes = [ctypes.c_int32]
    lib.rf_set_language.restype = None

    lib.rf_run_filter.argtypes = [ctypes.c_int32, ctypes.c_double,
                                  ctypes.POINTER(ctypes.c_int32)]
    lib.rf_run_filter.restype = ctypes.c_int32

    lib.rf_run_frame.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.rf_run_frame.restype = ctypes.c_int32
    lib.rf_run_close.argtypes = [ctypes.c_int32]
    lib.rf_run_close.restype = None


def _load() -> Any:
    """Load the ABI once; raise RodentFlowEngineError with the tried paths."""
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        errors = []
        for folder in _candidate_dirs():
            dll = os.path.join(folder, DLL_NAME)
            if not os.path.isfile(dll):
                errors.append("{}: not found".format(dll))
                continue
            try:
                if hasattr(os, "add_dll_directory"):
                    _DLL_DIRS.append(os.add_dll_directory(folder))
                lib = ctypes.CDLL(dll)
                _bind(lib)
                _DLL_HANDLES.append(lib)
                _LIB = lib
                return lib
            except OSError as exc:
                errors.append("{}: {}".format(dll, exc))
        raise RodentFlowEngineError(
            "Cannot load RodentFlowABI.dll. Tried: {}".format("; ".join(errors)))


def _take_json(pointer: Optional[int]) -> Dict[str, Any]:
    """Copy a returned char* and free it."""
    if not pointer:
        raise RodentFlowEngineError("RodentFlow ABI returned no reply")
    lib = _LIB
    text = ctypes.cast(pointer, ctypes.c_char_p).value.decode("utf-8", "replace")
    try:
        lib.rf_string_free(ctypes.c_void_p(pointer))
    except Exception:
        pass
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise RodentFlowEngineError("Invalid JSON from engine: {}".format(text[:300])) from exc
    if not isinstance(data, dict):
        raise RodentFlowEngineError("Engine reply is not an object: {}".format(text[:300]))
    if not data.get("ok", False):
        raise RodentFlowEngineError(str(data.get("error") or text[:300]))
    return data


def _call(name: str, request: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    lib = _load()
    fn = getattr(lib, name)
    payload = None
    if request is not None:
        payload = json.dumps(request, ensure_ascii=False).encode("utf-8")
    return _take_json(fn(payload))


class RodentFlowEngine:
    """One process-wide ABI connection.

    A run handle is not thread-safe: open, filter, frame, finish and close must
    all be called from the same thread. This class only caches the DLL; callers
    own that discipline.
    """

    def __init__(self) -> None:
        self._lib = _load()
        self._lib.rf_set_language(0)   # English report/UI strings

    # -- metadata ---------------------------------------------------------

    def version(self) -> Dict[str, Any]:
        lib = self._lib
        return _take_json(lib.rf_version())

    def catalogue(self) -> Dict[str, Any]:
        return _call("rf_catalogue")

    # -- setup ------------------------------------------------------------

    def default_setup(self, paradigm: str, frame_width: int, frame_height: int,
                      arena: Optional[str] = None,
                      params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        request = {
            "paradigm": paradigm,
            "frameWidth": float(frame_width),
            "frameHeight": float(frame_height),
        }
        if arena:
            request["arena"] = arena
        if params is not None:
            request["params"] = params
        return _call("rf_default_setup", request)

    def setup_view(self, session: Dict[str, Any], frame_width: int,
                   frame_height: int) -> Dict[str, Any]:
        return _call("rf_setup_view", {
            "session": session,
            "frameWidth": float(frame_width),
            "frameHeight": float(frame_height),
        })

    def move_handle(self, session: Dict[str, Any], frame_width: int,
                    frame_height: int, handle: str, x: float,
                    y: float) -> Dict[str, Any]:
        return _call("rf_move_handle", {
            "session": session,
            "frameWidth": float(frame_width),
            "frameHeight": float(frame_height),
            "handle": handle,
            "x": float(x),
            "y": float(y),
        })

    def plan_run(self, settings: Dict[str, Any], calibration: Dict[str, Any],
                 frame_width: int, frame_height: int) -> Dict[str, Any]:
        return _call("rf_plan_run", {
            "settings": settings,
            "calibration": calibration,
            "frameWidth": float(frame_width),
            "frameHeight": float(frame_height),
        })

    # -- tracking run -----------------------------------------------------

    def open_run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return _call("rf_run_open", request)

    def filter(self, handle: int, time_sec: float) -> Tuple[int, int]:
        frame_number = ctypes.c_int32(0)
        status = self._lib.rf_run_filter(handle, float(time_sec),
                                         ctypes.byref(frame_number))
        return int(status), int(frame_number.value)

    def frame(self, handle: int, frame_number: int, time_sec: float,
              tensor, shape: Tuple[int, int, int, int],
              crop: Dict[str, float], bgra, bgra_width: int,
              bgra_height: int, bgra_row_bytes: int,
              want_poses: bool = True) -> Tuple[int, List[Dict[str, Any]]]:
        """Feed one model output; returns (status, poses).

        ``tensor`` is a contiguous float32 ``[1, detections, fields]`` numpy
        array. ``bgra`` is uint8 BGRA with row stride ``bgra_row_bytes`` (pass
        ``None`` for one animal or a group).
        """
        import numpy as np
        if tensor is not None:
            tensor = np.ascontiguousarray(tensor, dtype=np.float32)
            tensor_ptr = tensor.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            tensor_count = int(tensor.size)
        else:
            tensor_ptr = None
            tensor_count = 0
        if bgra is not None:
            bgra = np.ascontiguousarray(bgra, dtype=np.uint8)
            bgra_ptr = bgra.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        else:
            bgra_ptr = None

        detections, fields = int(shape[1]), int(shape[2])
        pose_ptr = ctypes.c_void_p()
        status = self._lib.rf_run_frame(
            handle, int(frame_number), float(time_sec),
            tensor_ptr, tensor_count,
            detections, fields, fields, 1,
            float(crop["x"]), float(crop["y"]),
            float(crop["width"]), float(crop["height"]),
            bgra_ptr, int(bgra_width), int(bgra_height), int(bgra_row_bytes),
            ctypes.byref(pose_ptr))

        poses: List[Dict[str, Any]] = []
        text = None
        try:
            if pose_ptr.value:
                text = ctypes.cast(pose_ptr.value, ctypes.c_char_p).value
                text = text.decode("utf-8", "replace") if text else ""
                self._lib.rf_string_free(pose_ptr)
        finally:
            if status == 0:
                if text:
                    try:
                        payload = json.loads(text)
                        poses = payload.get("poses") or []
                    except ValueError:
                        poses = []
            else:
                detail = ""
                if text:
                    try:
                        detail = json.loads(text).get("error") or text
                    except ValueError:
                        detail = text
                raise RodentFlowEngineError(
                    "rf_run_frame failed (status {}): {}".format(status, detail))
        return status, poses

    def progress(self, handle: int) -> Dict[str, Any]:
        return _take_json(self._lib.rf_run_progress(int(handle)))

    def finish(self, handle: int, ms_per_frame: float) -> Dict[str, Any]:
        lib = self._lib
        pointer = lib.rf_run_finish(int(handle), float(ms_per_frame))
        return _take_json(pointer)

    def close(self, handle: int) -> None:
        try:
            self._lib.rf_run_close(int(handle))
        except Exception:
            pass

    # -- analysis ---------------------------------------------------------

    def analyze(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return _call("rf_analyze", request)
