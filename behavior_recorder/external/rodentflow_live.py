# -*- coding: utf-8 -*-
"""Live RodentFlow planning, sessions and real-time basic metrics.

The engine (``RodentFlowABI.dll``) owns tracking and the final assay analysis.
This module holds the pieces the host needs around it:

- build the run-plan / run-open requests from the live calibration;
- build the ``Session`` JSON used by ``rf_analyze`` after recording;
- compute the lightweight live metrics from per-frame poses;
- zone classification for the live readout.

Full metrics are never approximated here: at Stop the recording is finalised,
the engine writes ``pose.mpt`` and ``rf_analyze`` produces the same files the
RodentFlow app writes.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence

# A live camera has no known duration when the run opens. The engine computes
# rangeEnd from this value; at Stop the manifest is rewritten to the real
# duration and the run is reopened before finishing, so metrics see the real
# video length (see patch_manifest_duration).
LIVE_MAX_DURATION = 86400.0

@dataclass
class RodentFlowLiveConfig:
    """Everything one live recording needs; produced by the calibration dialog."""

    task: str = "open_field"
    phase: str = ""
    animals: int = 1
    coat: str = "dark"             # dark | white | darkWhite
    provider: str = "DML"          # DML/GPU (DirectML) | CPU
    stride: int = 1
    grayscale: bool = True
    calibration: Optional[Dict[str, Any]] = None
    params: Optional[Dict[str, Any]] = None
    zones: Optional[List[Dict[str, Any]]] = None
    pixels_per_cm: Optional[float] = None
    region: Optional[Dict[str, float]] = None
    subject_id: str = ""
    group: str = ""
    model_dir: Optional[str] = None
    arena: Optional[str] = None
    # NOR host objects. The RodentFlow engine only analyses objA/objB; the
    # Record path can calibrate/track up to four objects (A-D).
    object_count: int = 2
    novel_object: str = "B"
    object_radius: float = 2.5
    explore_margin: float = 2.0

    def settings(self) -> Dict[str, Any]:
        return {
            "stride": max(1, int(self.stride)),
            "grayscale": bool(self.grayscale),
            "animalCount": max(1, int(self.animals)),
            "startTime": 0,
            "endTime": 0,
            "region": "arena",
            "arenaMargin": 0.12,
            "coat": self.coat,
        }

    def hydrated(self, engine, frame_width: int, frame_height: int,
                 arena: Optional[str] = None) -> "RodentFlowLiveConfig":
        """Return a setup refreshed for this recording's frame size.

        The calibration points are normalized, but zones and pixels-per-cm
        depend on the pixel size; re-running ``rf_setup_view`` at the actual
        recording resolution keeps metric distances correct after a resolution
        change. Missing calibration falls back to the task's default setup.
        """
        if self.calibration and self.params is not None:
            calibration = self.calibration
            params = self.params
        else:
            setup = engine.default_setup(self.task, frame_width, frame_height,
                                         arena=arena or self.arena)
            calibration = setup.get("calibration") or {}
            params = setup.get("params") or {}
        view = engine.setup_view({
            "paradigm": self.task,
            "phase": self.phase,
            "calibration": calibration,
            "params": params,
            "inference": self.settings(),
        }, frame_width, frame_height)
        engine_cal = view.get("calibration") or calibration
        # The engine only knows objA/objB. Keep host C/D markers authoritative
        # across the setup_view round-trip.
        host_markers = {
            key: value
            for key, value in (calibration.get("markers") or {}).items()
            if key in ("objC", "objD")
        }
        if host_markers:
            merged = dict(engine_cal)
            merged_markers = dict(engine_cal.get("markers") or {})
            merged_markers.update(host_markers)
            merged["markers"] = merged_markers
            engine_cal = merged
        return replace(
            self,
            calibration=engine_cal,
            params=view.get("params") or params,
            zones=view.get("zones") or [],
            pixels_per_cm=view.get("pixelsPerCM"),
            region=view.get("region"),
            arena=arena or self.arena,
        )


def plan_for(engine, config: RodentFlowLiveConfig, frame_width: int,
             frame_height: int) -> Dict[str, Any]:
    return engine.plan_run(config.settings(), config.calibration or {},
                           frame_width, frame_height)


OBJECT_KEYS = ("objA", "objB", "objC", "objD")
OBJECT_LABELS = {"objA": "A", "objB": "B", "objC": "C", "objD": "D"}


def live_objects(config: RodentFlowLiveConfig, frame_width: int,
                 frame_height: int) -> List[Dict[str, Any]]:
    """Host-side A-D objects (engine markers plus host C/D markers)."""
    if config.task != "novel_object_recognition":
        return []
    markers = (config.calibration or {}).get("markers") or {}
    count = max(2, min(4, int(config.object_count or 2)))
    ppc = config.pixels_per_cm
    objects = []
    for key in OBJECT_KEYS[:count]:
        value = markers.get(key)
        if isinstance(value, dict):
            x, y = value.get("x"), value.get("y")
        elif isinstance(value, (list, tuple)) and len(value) >= 2:
            x, y = value[0], value[1]
        else:
            continue
        if x is None or y is None:
            continue
        label = OBJECT_LABELS[key]
        role = "novel" if label == str(config.novel_object).upper() else "familiar"
        objects.append({
            "key": key,
            "label": label,
            "role": role,
            "x": float(x) * float(frame_width),
            "y": float(y) * float(frame_height),
            "radius_px": (float(config.object_radius) * ppc) if ppc else None,
            "margin_px": (float(config.explore_margin) * ppc) if ppc else None,
        })
    return objects


def run_open_request(config: RodentFlowLiveConfig, plan: Dict[str, Any],
                     model, video_name: str, run_dir: str,
                     frame_width: int, frame_height: int, fps: float,
                     video_duration: float = LIVE_MAX_DURATION) -> Dict[str, Any]:
    return {
        "videoName": video_name,
        "destination": run_dir,
        "modelName": plan["modelName"],
        "settings": config.settings(),
        "roi": plan.get("roi"),
        "fps": float(fps),
        "frameWidth": float(frame_width),
        "frameHeight": float(frame_height),
        "videoDuration": float(video_duration),
        "sourceSize": int(frame_width * frame_height * 3),
        "sourceModification": time.time(),
        "sourceFingerprint": "live-{}-{}x{}".format(
            os.path.basename(video_name), frame_width, frame_height),
        "decodeScale": plan.get("decodeScale"),
        "modelInputWidth": int(model.model_width),
        "modelInputHeight": int(model.model_height),
    }


def video_meta(frame_width: int, frame_height: int, fps: float,
               frames: int, file_size: int) -> Dict[str, Any]:
    return {
        "fps": float(fps),
        "width": int(frame_width),
        "height": int(frame_height),
        "duration": float(frames) / float(fps or 30.0),
        "fileSize": int(file_size or 0),
    }


def build_session(config: RodentFlowLiveConfig, plan: Dict[str, Any],
                  video_name: str, video_file: str,
                  video: Dict[str, Any]) -> Dict[str, Any]:
    settings = config.settings()
    return {
        "id": str(uuid.uuid4()),
        "paradigm": config.task,
        "subjectID": config.subject_id,
        "group": config.group,
        "sex": "",
        "phase": config.phase,
        "videoName": video_name,
        "videoFile": video_file,
        "video": video,
        "calibration": config.calibration or {},
        "params": config.params or {},
        "inference": settings,
        "usedInference": settings,
        "usedModel": plan["modelName"],
    }


def build_analyze_request(session: Dict[str, Any], pose_file: str,
                          out_dir: str) -> Dict[str, Any]:
    return {
        "session": session,
        "poseFile": pose_file,
        "outDir": out_dir,
        "writeExports": True,
        "includeReport": True,
        "reportLanguage": "english",
    }


def patch_manifest_duration(run_dir: str, duration: float) -> bool:
    """Rewrite the run manifest so a continuation finishes with the real duration.

    ``rf_run_open`` insists on ``videoDuration > 0`` and computes ``rangeEnd``
    from it; a live camera has no duration at start. The run is opened with
    ``LIVE_MAX_DURATION``, then stopped (rows kept), the manifest duration is
    patched, and a continuation is opened and finished. Without this,
    ``pose.mpt.processedUntil`` would be 24 hours and every time-based metric
    would be wrong.
    """
    path = os.path.join(run_dir, "pose_stream.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        data["videoDuration"] = max(float(duration), 0.001)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        return True
    except (OSError, ValueError):
        return False


def write_session_file(run_dir: str, session: Dict[str, Any]) -> str:
    path = os.path.join(run_dir, "rodentflow_session.json")
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(session, handle, ensure_ascii=False, indent=2)
    except OSError:
        pass
    return path


# -- live basic metrics ---------------------------------------------------

def _point_in_polygon(x: float, y: float, points: Sequence[Sequence[float]]) -> bool:
    inside = False
    if len(points) < 3:
        return False
    j = len(points) - 1
    for i in range(len(points)):
        xi, yi = points[i][0], points[i][1]
        xj, yj = points[j][0], points[j][1]
        if ((yi > y) != (yj > y)):
            denom = yj - yi
            if abs(denom) < 1e-12:
                j = i
                continue
            x_cross = (xj - xi) * (y - yi) / denom + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


class ZoneClassifier:
    """Classify a normalized frame point against the engine's setup zones."""

    def __init__(self, zones: Optional[List[Dict[str, Any]]]) -> None:
        self.zones = [zone for zone in (zones or [])
                      if zone.get("outline") and len(zone.get("outline") or []) >= 3]

    def zone_at(self, x_norm: float, y_norm: float) -> Optional[Dict[str, Any]]:
        for zone in self.zones:
            points = [(p[0], p[1]) for p in zone.get("outline") or []
                      if p and p[0] is not None and p[1] is not None]
            if _point_in_polygon(x_norm, y_norm, points):
                return zone
        return None

class BasicMetrics:
    """Accumulate distance, speed and zone from per-frame poses.

    These are deliberately simple live readouts. The authoritative metrics are
    produced by the engine at Stop (``rf_analyze``).
    """

    def __init__(self, zones: Optional[List[Dict[str, Any]]],
                 pixels_per_cm: Optional[float], fps: float,
                 frame_width: int, frame_height: int,
                 objects: Optional[List[Dict[str, Any]]] = None,
                 novel_object: str = "B") -> None:
        self.classifier = ZoneClassifier(zones)
        self.pixels_per_cm = float(pixels_per_cm) if pixels_per_cm else None
        self.fps = float(fps or 30.0)
        self.frame_width = float(frame_width or 1)
        self.frame_height = float(frame_height or 1)
        self.objects = list(objects or [])
        self.novel_object = str(novel_object or "B").upper()
        self.object_times = {obj["label"]: 0.0 for obj in self.objects}
        self.current_object: Optional[Dict[str, Any]] = None
        self.analyzed = 0
        self.distance_cm = 0.0
        self.distance_px = 0.0
        self._last = None
        self.trail: List[tuple] = []
        self.current_zone: Optional[Dict[str, Any]] = None
        self.current_point: Optional[tuple] = None

    @staticmethod
    def _keypoint(pose: Dict[str, Any], index: int):
        if not pose.get("detected"):
            return None
        xs = pose.get("x") or []
        ys = pose.get("y") or []
        if len(xs) < 6 or len(ys) < 6 or xs[index] is None or ys[index] is None:
            return None
        return float(xs[index]), float(ys[index])

    def _primary_point(self, pose: Dict[str, Any]):
        """body_center (index 4) in pixels, or None when not detected."""
        return self._keypoint(pose, 4)

    def _object_investigation(self, pose: Dict[str, Any]) -> None:
        """Accumulate per-object live times from the nose and body centre."""
        nose = self._keypoint(pose, 0)
        body = self._primary_point(pose)
        if nose is None:
            return
        best = None
        best_distance = None
        for obj in self.objects:
            radius = obj.get("radius_px")
            margin = obj.get("margin_px")
            if radius is None or margin is None:
                continue
            dx = nose[0] - obj["x"]
            dy = nose[1] - obj["y"]
            distance = (dx * dx + dy * dy) ** 0.5
            if distance > radius + margin:
                continue
            if body is not None:
                bx = body[0] - obj["x"]
                by = body[1] - obj["y"]
                if (bx * bx + by * by) ** 0.5 < radius:
                    continue       # on top of the object, not investigation
            if best_distance is None or distance < best_distance:
                best = obj
                best_distance = distance
        if best is not None:
            self.current_object = best
            self.object_times[best["label"]] += 1.0 / self.fps
        else:
            self.current_object = None

    def update(self, poses: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.analyzed += 1
        point = None
        pose_for_objects = None
        for pose in poses or []:
            candidate = self._primary_point(pose)
            if candidate:
                point = candidate
                pose_for_objects = pose
                break
        if pose_for_objects is not None:
            self._object_investigation(pose_for_objects)
        if point is not None:
            self.current_point = point
            if self._last is not None:
                dx = point[0] - self._last[0]
                dy = point[1] - self._last[1]
                self.distance_px += (dx * dx + dy * dy) ** 0.5
                if self.pixels_per_cm:
                    self.distance_cm += (dx * dx + dy * dy) ** 0.5 / self.pixels_per_cm
            self._last = point
            self.trail.append(point)
            if len(self.trail) > 120:
                self.trail = self.trail[-120:]
            self.current_zone = self.classifier.zone_at(
                point[0] / self.frame_width, point[1] / self.frame_height)
        return self.snapshot()

    def object_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for obj in self.objects:
            label = obj["label"]
            rows.append({
                "object": label,
                "role": obj.get("role") or "familiar",
                "inferred_by": "engine" if obj["key"] in ("objA", "objB") else "host",
                "investigation_s": round(self.object_times.get(label, 0.0), 2),
            })
        return rows

    def snapshot(self) -> Dict[str, Any]:
        if self.pixels_per_cm:
            distance = self.distance_cm / 100.0
            unit_distance = "m"
            speed = (self.distance_cm / max(self.analyzed / self.fps, 1e-6))
            unit_speed = "cm/s"
        else:
            distance = self.distance_px
            unit_distance = "px"
            speed = (self.distance_px / max(self.analyzed / self.fps, 1e-6))
            unit_speed = "px/s"
        snapshot = {
            "Analyzed frames": self.analyzed,
            "Distance ({})".format(unit_distance): round(distance, 3),
            "Mean speed ({})".format(unit_speed): round(speed, 3),
            "Zone": (self.current_zone or {}).get("title")
                    or (self.current_zone or {}).get("role") or "-",
            "Novel object": self.novel_object,
        }
        if self.objects:
            current = self.current_object
            snapshot["Current object"] = (
                "{} ({})".format(current["label"], current["role"])
                if current else "-")
            for obj in self.objects:
                label = obj["label"]
                snapshot["{} (s)".format(label)] = round(
                    self.object_times.get(label, 0.0), 2)
        return snapshot
