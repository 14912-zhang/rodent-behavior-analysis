# -*- coding: utf-8 -*-
"""Paradigm registry: one spec per analyzable paradigm (EPM / OFT / Barnes / NOR).

The generic AnalyzeTab is driven entirely by a :class:`ParadigmSpec` from
``PARADIGM_REGISTRY`` — it needs no per-paradigm UI code because every spec
provides the same small set of callables (build the worker, calibrate/persist
the ROI, extract results for display and export).

TST and FST are deliberately absent: they are out of scope for this product and
must not appear as selectable paradigms.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

# App root = behavior_recorder/ (the folder holding this package). Model paths
# are stored and displayed app-relative so the whole folder stays portable;
# they are resolved to absolute at the point of use (CWD-independent).
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(APP_DIR, "models")


def bundled_model(*names: str) -> Optional[str]:
    """App-relative path of a model bundled in the app's models/ folder, if present."""
    if os.path.isfile(os.path.join(MODELS_DIR, *names)):
        return os.path.join("models", *names)
    return None


def resolve_model_path(path: Optional[str]) -> Optional[str]:
    """Absolute path for a stored/typed model path.

    Accepts an app-relative path (``models/mouse.pt``) or an absolute path and
    never depends on the current working directory. Call this wherever a model
    path is consumed (existence checks, YOLO loading).
    """
    if not path:
        return path
    p = os.path.expanduser(path)
    if os.path.isabs(p):
        return os.path.abspath(p)
    return os.path.join(APP_DIR, p)


def portable_model_path(path: str) -> str:
    """Trim a browsed model path to app-relative when it lives inside the app.

    Bundled models (models/) are stored relative so a moved/copied
    ``behavior_recorder`` folder keeps working; external paths stay absolute.
    """
    try:
        rel = os.path.relpath(os.path.abspath(path), APP_DIR)
    except ValueError:  # different drive on Windows
        return path
    if rel != ".." and not rel.startswith(".." + os.sep):
        return rel
    return path


@dataclass
class ParadigmSpec:
    """Everything the generic AnalyzeTab needs to drive one paradigm."""

    id: str
    name: str
    abbr: str
    desc: str
    color: str
    export_prefix: str
    default_model: Optional[str] = None
    default_confidence: float = 0.5
    default_detection_stride: int = 1

    # Callables appended to the ported worker modules.
    build_worker: Optional[Callable] = None      # (paths, model, payload, conf, tr, pi, parent) -> QThread
    calibrate_roi: Optional[Callable] = None      # (paths, parent) -> roi_payload | None
    roi_payload_to_dict: Optional[Callable] = None
    roi_payload_from_dict: Optional[Callable] = None
    display_zones: Optional[Callable] = None      # (payload, path, paths, shape) -> [zone dict]
    positions_of: Optional[Callable] = None       # (result) -> [(x, y)]
    speeds_of: Optional[Callable] = None          # (result) -> [float]
    summary_row: Optional[Callable] = None        # (result) -> dict
    trajectory_df: Optional[Callable] = None      # (result) -> DataFrame

    # Live-analysis callables (Record tab): one frame of the camera feeds
    # detect -> ingest into the analyzer while the session records.
    build_live_roi: Optional[Callable] = None     # (payload, path, shape) -> manager | None
    make_analyzer: Optional[Callable] = None      # (roi, fps) -> analyzer
    detect: Optional[Callable] = None             # (model, frame, roi, conf, state) -> dict | None
    ingest: Optional[Callable] = None             # (analyzer, frame_id, ts, x, y, conf)
    draw_overlay: Optional[Callable] = None       # (frame, roi, analyzer) -> np.ndarray
    build_result: Optional[Callable] = None       # (path, name, analyzer, status) -> *VideoResult
    is_exploring: Optional[Callable] = None       # (roi, x, y) -> bool; drives the D9 TTL (NOR only)
    events_of: Optional[Callable] = None          # (result) -> [event row dict]; NOR only
    events_header: Optional[Sequence[str]] = None  # column order for the events CSV

    @property
    def needs_model(self) -> bool:
        # All four YOLO paradigms require a model file.
        return True


def _import_module(module_path: str):
    import importlib
    return importlib.import_module(module_path)


def _build_spec(module, spec_id: str, name: str, abbr: str, desc: str,
                color: str, export_prefix: str, default_model: Optional[str],
                default_confidence: float,
                default_detection_stride: int = 1) -> ParadigmSpec:
    return ParadigmSpec(
        id=spec_id, name=name, abbr=abbr, desc=desc, color=color,
        export_prefix=export_prefix, default_model=default_model,
        default_confidence=default_confidence,
        default_detection_stride=default_detection_stride,
        build_worker=module.build_worker,
        calibrate_roi=module.calibrate_roi,
        roi_payload_to_dict=module.roi_payload_to_dict,
        roi_payload_from_dict=module.roi_payload_from_dict,
        display_zones=module.display_zones,
        positions_of=module.positions_of,
        speeds_of=module.speeds_of,
        summary_row=module.summary_row,
        trajectory_df=module.trajectory_df,
        build_live_roi=module.build_live_roi,
        make_analyzer=module.make_analyzer,
        detect=module.detect,
        ingest=module.ingest,
        draw_overlay=module.draw_overlay,
        build_result=module.build_result,
        is_exploring=getattr(module, "is_exploring", None),
        events_of=getattr(module, "events_of", None),
        events_header=getattr(module, "EVENT_HEADER", None),
    )


def _registry() -> List[ParadigmSpec]:
    epm = _import_module("analysis.epm.worker")
    oft = _import_module("analysis.oft.worker")
    barnes = _import_module("analysis.barnes.worker")
    nor = _import_module("analysis.nor.worker")

    return [
        _build_spec(epm, "epm", "Elevated Plus Maze", "EPM",
                    "Open/closed arm entries, time, distance, speed",
                    "#34d399", "EPM",
                    default_model=bundled_model("mouse.pt"),
                    default_confidence=0.5),
        _build_spec(oft, "oft", "Open Field Test", "OFT",
                    "Total distance, center time/distance ratio, speed distribution",
                    "#38bdf8", "OFT",
                    default_model=bundled_model("oft.pt"),
                    default_confidence=0.25,
                    default_detection_stride=5),   # mirrors OFTAnalyzer.FRAME_SKIP
        _build_spec(barnes, "barnes", "Barnes Maze", "BM",
                    "Circular arena trajectory, distance, speed",
                    "#fbbf24", "Barnes",
                    default_model=bundled_model("barnes.pt"),
                    default_confidence=0.25),
        _build_spec(nor, "nor", "Novel Object Recognition", "NOR",
                    "YOLO inference tracking, object interaction metrics",
                    "#f87171", "NOR",
                    default_model=bundled_model("nor.pt"),   # mouse pose (nose) model
                    default_confidence=0.08),
    ]


# Module-level registry; built lazily so importing registry.py alone never
# pulls in the heavy paradigm workers (keeps _verify_imports.py meaningful).
PARADIGM_REGISTRY: List[ParadigmSpec] = _registry()

_REGISTRY_BY_ID = {spec.id: spec for spec in PARADIGM_REGISTRY}


def get_paradigm(spec_id: str) -> Optional[ParadigmSpec]:
    return _REGISTRY_BY_ID.get(spec_id)
