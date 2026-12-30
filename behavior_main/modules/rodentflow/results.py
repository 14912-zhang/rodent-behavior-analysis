# -*- coding: utf-8 -*-
"""Read a RodentFlow run folder into a display/export-friendly result.

RodentFlow writes everything for one analysis under ``<run>/results``:

    metrics.csv                   metric_key,metric,value,unit
    segments.csv                  one row per detected behaviour bout
    report.json                   app/paradigm/metrics/warnings/methods/blocks
    rodentpose_frame_metrics.csv  per-frame keypoints, speed and flags
    summary.txt                   human-readable metric summary

The parser is deliberately tolerant: any missing file yields an empty section
(and the caller reports what is missing) rather than an exception, because a
run folder may be incomplete while an analysis is still being written.
"""

from __future__ import annotations

import csv
import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

METRICS_FILE = "metrics.csv"
SEGMENTS_FILE = "segments.csv"
REPORT_FILE = "report.json"
FRAMES_FILE = "rodentpose_frame_metrics.csv"
SUMMARY_FILE = "summary.txt"
SESSION_FILE = "rodentflow_session.json"
RUN_FILE = "rodentflow_run.json"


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
    """Convert a CSV cell to int/float when possible, else return its text."""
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
    """Accept a run dir, a ``results`` dir, or a session/work folder."""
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

    # Session folder: one or more runN subfolders. Prefer the newest one.
    found = []
    for pattern in ("run*/results", "*/run*/results", "**/results"):
        for results_dir in glob.iglob(os.path.join(candidate, pattern),
                                      recursive="**" in pattern):
            if _looks_like_results(results_dir):
                found.append(results_dir)
        if found:
            break
    if found:
        newest = max(found, key=os.path.getmtime)
        return os.path.dirname(newest)
    return candidate


@dataclass
class RodentFlowResult:
    """One imported RodentFlow analysis, normalised for the UI and Excel."""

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

    # -- identity ---------------------------------------------------------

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

    # -- analysis data ----------------------------------------------------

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
        """One flat row for the Excel Summary sheet."""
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
    """Parse a run / results folder. Raises FileNotFoundError when absent."""
    run_dir = resolve_run_dir(path)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError("RodentFlow run folder not found: {}".format(path))

    results_dir = os.path.join(run_dir, "results")
    if not os.path.isdir(results_dir):
        results_dir = run_dir

    report = _read_json(os.path.join(results_dir, REPORT_FILE))
    session = _read_json(os.path.join(run_dir, SESSION_FILE))
    run = _read_json(os.path.join(run_dir, RUN_FILE))

    # report.json carries the richest session snapshot; prefer it, then fall
    # back to the run-level session file.
    report_session = report.get("session")
    if isinstance(report_session, dict):
        merged = dict(session)
        merged.update(report_session)
        session = merged

    missing = []
    for name in (METRICS_FILE, SEGMENTS_FILE, REPORT_FILE, FRAMES_FILE):
        if not os.path.isfile(os.path.join(results_dir, name)):
            missing.append(name)

    metrics = list(report.get("metrics") or [])
    if not metrics:
        raw_metrics = _read_csv(os.path.join(results_dir, METRICS_FILE))
        metrics = [{
            "key": row.get("metric_key") or "",
            "title": row.get("metric") or row.get("metric_key") or "",
            "value": _number(row.get("value")),
            "unit": row.get("unit") or "",
        } for row in raw_metrics]

    segments = _read_csv(os.path.join(results_dir, SEGMENTS_FILE))

    frames = []
    for row in _read_csv(os.path.join(results_dir, FRAMES_FILE)):
        frames.append({key: _number(value) for key, value in row.items()})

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
    """Most recently modified run folders under a work folder."""
    runs = []
    for results_dir in glob.iglob(os.path.join(os.path.abspath(root), "**", "results"),
                                  recursive=True):
        if _looks_like_results(results_dir):
            runs.append(os.path.dirname(results_dir))
    runs.sort(key=os.path.getmtime, reverse=True)
    return runs[:limit]
