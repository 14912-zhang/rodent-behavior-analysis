# -*- coding: utf-8 -*-
"""RodentFlow integration: locate the Store app, launch it, and read its runs.

RodentFlow for Windows is a separate Microsoft Store application. This app
does not run its models directly; it activates the app (which performs the
tracking and analysis) and imports the folders the app writes under its
configured WorkFolder:

    <work>/<task>/<session>/run1/
        pose.mpt, rodentflow_session.json, rodentflow_run.json,
        rodentpose frames...
        results/
            metrics.csv, segments.csv, report.json,
            rodentpose_frame_metrics.csv, summary.txt

The Store package path contains a version number and changes on updates, so
everything is resolved at call time. All helpers degrade gracefully when the
app is absent.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional

PACKAGE_FAMILY = "ZiqingShi.RodentFlow_gr9r1m5qrrk00"
APPLICATION_ID = "App"
AUMID = "{}!{}".format(PACKAGE_FAMILY, APPLICATION_ID)

WINDOWS_APPS = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                            "WindowsApps")
PACKAGE_PATTERN = os.path.join(
    WINDOWS_APPS, "ZiqingShi.RodentFlow_*_x64__gr9r1m5qrrk00")

REQUIRED_MODELS = (
    "MousePose6_960_fp32.onnx",
    "WhiteMousePose6_960_fp32.onnx",
    "MousePose6Dyad_960_fp32.onnx",
    "MousePose6DyadBW_960_fp32.onnx",
    "GroupPose6_960_fp32.onnx",
)

METRICS_FILE = "metrics.csv"
SEGMENTS_FILE = "segments.csv"
REPORT_FILE = "report.json"
FRAMES_FILE = "rodentpose_frame_metrics.csv"
SUMMARY_FILE = "summary.txt"
SESSION_FILE = "rodentflow_session.json"
RUN_FILE = "rodentflow_run.json"

_HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(_HERE)                        # behavior_recorder/
WORKSPACE_DIR = os.path.dirname(APP_DIR)                # version3/


def workspace_models_dir() -> str:
    return os.path.join(WORKSPACE_DIR, "RodentFlow-Windows", "models")


def _version_key(path: str):
    name = os.path.basename(path)
    match = re.search(r"ZiqingShi\.RodentFlow_([0-9]+(?:\.[0-9]+)*)_x64", name)
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


_INSTALL_CACHE = []      # [] = not looked up yet, [None] = not installed


def _powershell_install_dir() -> Optional[str]:
    """AppX lookup; ``WindowsApps`` itself cannot be enumerated by a glob."""
    try:
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "Get-AppxPackage -Name ZiqingShi.RodentFlow | "
             "Select-Object -ExpandProperty InstallLocation"],
            capture_output=True, text=True, timeout=15, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in completed.stdout.splitlines():
        candidate = line.strip()
        if candidate and os.path.isdir(candidate):
            return candidate
    return None


def find_install() -> Optional[Dict[str, str]]:
    """Newest installed RodentFlow package, or None."""
    if _INSTALL_CACHE:
        return _INSTALL_CACHE[0]

    candidates = sorted(glob.glob(PACKAGE_PATTERN),
                        key=_version_key, reverse=True)
    if not candidates:
        found = _powershell_install_dir()
        if found:
            candidates = [found]
    for install_dir in candidates:
        exe = os.path.join(install_dir, "RodentFlow.exe")
        if not os.path.isfile(exe):
            continue
        info = {
            "install_dir": install_dir,
            "version": ".".join(str(v) for v in _version_key(install_dir)) or "unknown",
            "exe": exe,
            "models_dir": os.path.join(install_dir, "models"),
            "aumid": AUMID,
        }
        _INSTALL_CACHE[:] = [info]
        return info
    _INSTALL_CACHE[:] = [None]
    return None


def installed_models() -> List[str]:
    install = find_install()
    if not install:
        return []
    try:
        return sorted(name for name in os.listdir(install["models_dir"])
                      if name.lower().endswith(".onnx"))
    except OSError:
        return []


def model_status() -> List[Dict[str, object]]:
    install = find_install()
    installed_dir = install["models_dir"] if install else ""
    workspace_dir = workspace_models_dir()

    def _has(folder: str, name: str) -> bool:
        return bool(folder) and os.path.isfile(os.path.join(folder, name))

    known = list(REQUIRED_MODELS)
    for name in installed_models():
        if name not in known:
            known.append(name)
    return [{
        "name": name,
        "required": name in REQUIRED_MODELS,
        "installed": _has(installed_dir, name),
        "workspace": _has(workspace_dir, name),
    } for name in known]


def settings_path() -> str:
    local = os.environ.get("LOCALAPPDATA", "")
    return os.path.join(local, "Packages", PACKAGE_FAMILY, "LocalCache",
                        "Local", "RodentFlow", "settings.json")


def _settings() -> Dict[str, object]:
    try:
        with open(settings_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def work_folder() -> str:
    configured = _settings().get("WorkFolder")
    if isinstance(configured, str) and configured.strip():
        return os.path.expanduser(configured)
    return os.path.join(os.path.expanduser("~"), "Documents", "RodentFlow")


def launch_argv() -> List[str]:
    """Activate the packaged app through its AUMID."""
    return ["explorer.exe", "shell:AppsFolder\\" + AUMID]


def open_folder(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    try:
        os.startfile(path)  # noqa: S606 - Windows shell open
        return True
    except OSError:
        return False


# -- result parsing -------------------------------------------------------

def _read_json(path: str) -> Dict:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_csv(path: str) -> List[Dict[str, object]]:
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, ValueError):
        return []


def _number(text):
    if text is None:
        return ""
    value = str(text).strip()
    if not value or value.lower() in ("nan", "none", "null"):
        return ""
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() else number


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            return handle.read()
    except OSError:
        return ""


def _looks_like_results(folder: str) -> bool:
    return any(os.path.isfile(os.path.join(folder, name))
               for name in (METRICS_FILE, REPORT_FILE, SEGMENTS_FILE))


def resolve_run_dir(path: str) -> str:
    candidate = os.path.abspath(os.path.expanduser(path))
    if not candidate:
        return candidate
    if os.path.basename(candidate).lower() == "results":
        candidate = os.path.dirname(candidate)

    direct = os.path.join(candidate, "results")
    if os.path.isdir(direct) and _looks_like_results(direct):
        return candidate
    if _looks_like_results(candidate):
        return candidate

    found = []
    for pattern in ("run*/results", "*/run*/results", "**/results"):
        for results_dir in glob.iglob(os.path.join(candidate, pattern),
                                      recursive="**" in pattern):
            if _looks_like_results(results_dir):
                found.append(results_dir)
        if found:
            break
    if found:
        return os.path.dirname(max(found, key=os.path.getmtime))
    return candidate


@dataclass
class RodentFlowResult:
    """Normalised view of one RodentFlow run folder."""

    input_path: str
    run_dir: str
    results_dir: str
    report: Dict = field(default_factory=dict)
    session: Dict = field(default_factory=dict)
    run: Dict = field(default_factory=dict)
    metrics: List[Dict[str, object]] = field(default_factory=list)
    segments: List[Dict[str, object]] = field(default_factory=list)
    frames: List[Dict[str, object]] = field(default_factory=list)
    summary_text: str = ""
    missing: List[str] = field(default_factory=list)

    @property
    def task(self) -> str:
        return str(self.report.get("paradigm")
                   or self.session.get("paradigm")
                   or self.run.get("task") or "RodentFlow")

    @property
    def subject(self) -> str:
        return str(self.session.get("subjectID")
                   or self.report.get("subjectID") or "")

    @property
    def video_name(self) -> str:
        name = self.session.get("videoName") or self.report.get("videoName")
        if not name:
            video_file = self.session.get("videoFile")
            if video_file:
                name = os.path.basename(str(video_file))
        return str(name or os.path.basename(self.run_dir))

    @property
    def video_file(self) -> str:
        return str(self.session.get("videoFile") or "")

    @property
    def model(self) -> str:
        return str(self.session.get("usedModel")
                   or self.report.get("model") or "")

    @property
    def app_version(self) -> str:
        return str(self.report.get("app") or "")

    @property
    def warnings_list(self) -> List[str]:
        return [str(item) for item in (self.report.get("warnings") or [])]

    @property
    def methods_list(self) -> List[str]:
        return [str(item) for item in (self.report.get("methods") or [])]

    @property
    def positions(self) -> List[tuple]:
        return [(row["body_center_x_cm"], row["body_center_y_cm"])
                for row in self.frames
                if isinstance(row.get("body_center_x_cm"), (int, float))
                and isinstance(row.get("body_center_y_cm"), (int, float))]

    @property
    def speeds(self) -> List[float]:
        return [row["speed_cm_s"] for row in self.frames
                if isinstance(row.get("speed_cm_s"), (int, float))]

    def summary_row(self) -> Dict[str, object]:
        row = {
            "Video": self.video_name,
            "Task": self.task,
            "Subject": self.subject,
            "Model": self.model,
            "Frames": len(self.frames),
            "Source": self.results_dir,
        }
        for metric in self.metrics:
            title = metric.get("title") or metric.get("key") or "metric"
            unit = metric.get("unit")
            label = "{} ({})".format(title, unit) if unit else str(title)
            row[label] = metric.get("value", "")
        return row

    def trajectory_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.frames) if self.frames else pd.DataFrame()


def load(path: str) -> RodentFlowResult:
    run_dir = resolve_run_dir(path)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError("RodentFlow run folder not found: {}".format(path))

    results_dir = os.path.join(run_dir, "results")
    if not os.path.isdir(results_dir):
        results_dir = run_dir

    report = _read_json(os.path.join(results_dir, REPORT_FILE))
    session = _read_json(os.path.join(run_dir, SESSION_FILE))
    run = _read_json(os.path.join(run_dir, RUN_FILE))

    report_session = report.get("session")
    if isinstance(report_session, dict):
        merged = dict(session)
        merged.update(report_session)
        session = merged

    missing = [name for name in (METRICS_FILE, SEGMENTS_FILE, REPORT_FILE,
                                 FRAMES_FILE)
               if not os.path.isfile(os.path.join(results_dir, name))]

    metrics = list(report.get("metrics") or [])
    if not metrics:
        metrics = [{
            "key": row.get("metric_key") or "",
            "title": row.get("metric") or row.get("metric_key") or "",
            "value": _number(row.get("value")),
            "unit": row.get("unit") or "",
        } for row in _read_csv(os.path.join(results_dir, METRICS_FILE))]

    segments = _read_csv(os.path.join(results_dir, SEGMENTS_FILE))
    frames = [{key: _number(value)
               for key, value in row.items()}
              for row in _read_csv(os.path.join(results_dir, FRAMES_FILE))]

    return RodentFlowResult(
        input_path=os.path.abspath(os.path.expanduser(path)),
        run_dir=run_dir,
        results_dir=results_dir,
        report=report,
        session=session,
        run=run,
        metrics=metrics,
        segments=segments,
        frames=frames,
        summary_text=_read_text(os.path.join(results_dir, SUMMARY_FILE)),
        missing=missing,
    )


def recent_runs(root: str, limit: int = 10) -> List[str]:
    runs = []
    for results_dir in glob.iglob(os.path.join(os.path.abspath(root), "**", "results"),
                                  recursive=True):
        if _looks_like_results(results_dir):
            runs.append(os.path.dirname(results_dir))
    runs.sort(key=os.path.getmtime, reverse=True)
    return runs[:limit]
