#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - Event segmentation (external Event/CamTS CSVs).

The official/legacy OFT apps only supported one strict CamTS schema
(``frame_index,timestamp``) and numeric ``event_type`` values, matched event
windows against the camera wall clock, credited 3/fps per 5-frame sample and
silently dropped rows it could not parse.  This module replaces that path with
schema-tolerant loaders, an explicit clock/unit resolution step, and
overlap-proportional window aggregation so event sums partition the session
totals exactly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Column aliases after header normalization (strip/lower/spaces -> "_").
# Chinese aliases cover event scorers that write localized headers.
_START_ALIASES = ("start_time", "start", "start_sec", "start_s", "onset",
                  "begin", "开始时间", "开始", "起始时间", "起始")
_END_ALIASES = ("end_time", "end", "end_sec", "end_s", "offset", "finish",
                "结束时间", "结束", "终止时间", "终止")
_TYPE_ALIASES = ("event_type", "type", "event", "event_name", "name", "label",
                 "事件类型", "类型", "事件", "行为类型")
_FRAME_ALIASES = ("frame_index", "frame", "frame_no", "frame_number",
                  "frame_id", "index", "帧号", "帧索引", "帧")
_REL_ALIASES = ("relative_time", "time_sec", "elapsed_time", "elapsed", "time",
                "相对时间", "时间", "秒", "秒数")
_ABS_ALIASES = ("timestamp", "wall_clock", "wall_time", "camera_time",
                "camera_timestamp", "abs_time", "datetime",
                "时间戳", "绝对时间", "相机时间", "墙钟时间")


@dataclass
class EventRecord:
    index: int
    start: float                 # in the resolved clock axis units (seconds)
    end: float
    type_code: int
    type_label: str
    instant: bool = False


@dataclass
class EventFile:
    path: str
    events: List[EventRecord] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class CamClock:
    path: str
    frame_times: Dict[int, float] = field(default_factory=dict)   # relative seconds
    frame_abs: Dict[int, float] = field(default_factory=dict)     # absolute epoch seconds
    frame_basis: int = 0                                         # 0- or 1-based frames
    fps: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class EventClockInfo:
    mode: str = "relative"       # "relative" | "absolute"
    unit: str = "seconds"        # "seconds" | "milliseconds" | "frames"
    scale: float = 1.0
    frame_basis: int = 0
    fps: Optional[float] = None
    description: str = ""


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={
        str(c): str(c).strip().lower().replace(" ", "_") for c in df.columns
    })


def _first_present(df: pd.DataFrame, names) -> Optional[str]:
    for name in names:
        if name in df.columns:
            return name
    return None


def _read_csv(path: str) -> pd.DataFrame:
    # utf-8-sig strips the BOM Excel writes, which otherwise breaks header
    # validation ("\ufeffstart_time").  sep=None sniffs comma/semicolon/Tab;
    # plain comma reading is the fallback for single-column or odd files.
    for options in ({"sep": None, "engine": "python"}, {}, {"encoding": "latin-1"}):
        kwargs = dict(options)
        kwargs.setdefault("encoding", "utf-8-sig")
        try:
            return pd.read_csv(path, **kwargs)
        except (UnicodeDecodeError, ValueError, pd.errors.ParserError):
            continue
    return pd.read_csv(path, encoding="latin-1", sep=None, engine="python")


def _to_epoch(value) -> Optional[float]:
    """Parse a numeric epoch (s or ms) or an ISO wall-clock string."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        number = float(value)
        if np.isnan(number):
            return None
        return number / 1000.0 if number > 1e11 else number
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text:
        return None
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        return stamp.timestamp()
    return stamp.timestamp()


def load_event_csv(path: str) -> EventFile:
    """Load an Event CSV: start/end times + numeric or textual event type."""
    result = EventFile(path=path)
    df = _normalize_columns(_read_csv(path))
    start_col = _first_present(df, _START_ALIASES)
    end_col = _first_present(df, _END_ALIASES)
    type_col = _first_present(df, _TYPE_ALIASES)
    if start_col is None or end_col is None:
        raise ValueError(
            "Event CSV needs start/end time columns; found: {}".format(
                ", ".join(df.columns)))

    starts = pd.to_numeric(df[start_col], errors="coerce")
    ends = pd.to_numeric(df[end_col], errors="coerce")
    valid = starts.notna() & ends.notna()
    dropped = int((~valid).sum())
    if dropped:
        result.warnings.append(
            "{} event row(s) dropped: start/end time is not numeric".format(dropped))
    starts = starts[valid]
    ends = ends[valid]

    codes: Dict[str, int] = {}
    labels: List[str] = []
    if type_col is None:
        # No type column: all rows are a single event type.
        codes["event"] = 1
        labels = ["event"] * len(starts)
    else:
        raw_types = df[type_col][valid].astype(str).str.strip()
        for value in raw_types:
            if value not in codes:
                codes[value] = len(codes) + 1
        labels = list(raw_types)

    events: List[EventRecord] = []
    instant = 0
    for (_, start), end, label in zip(starts.items(), ends, labels):
        code = codes.get(label) or (1 if type_col is None else codes[label])
        start_f, end_f = float(start), float(end)
        if end_f <= start_f:
            instant += 1
            result.warnings.append(
                "Event {} ({}): end <= start, kept as an instant event".format(
                    len(events) + 1, label))
        events.append(EventRecord(
            index=len(events) + 1, start=start_f, end=end_f,
            type_code=code, type_label=label, instant=end_f <= start_f))
    if instant:
        result.warnings.append(
            "{} instant event(s) have no duration and report zero metrics".format(instant))
    events.sort(key=lambda item: item.start)
    for position, event in enumerate(events, start=1):
        event.index = position
    result.events = events
    return result


def load_camts_csv(path: str, video_fps: Optional[float] = None) -> CamClock:
    """Load a CamTS CSV.

    Accepts both schemas in this workspace:
    - recorder sidecar: ``frame,time_sec,wall_clock,fps`` (1-based ``frame``);
    - legacy/external: ``frame_index,timestamp[,relative_time]``;
    plus aliases for frame/time columns and ISO or numeric wall clocks.
    """
    clock = CamClock(path=path, fps=video_fps)
    df = _normalize_columns(_read_csv(path))
    frame_col = _first_present(df, _FRAME_ALIASES)
    if frame_col is None:
        raise ValueError(
            "CamTS CSV needs a frame column; found: {}".format(
                ", ".join(df.columns)))
    rel_col = _first_present(df, _REL_ALIASES)
    abs_col = _first_present(df, _ABS_ALIASES)
    if rel_col is None and abs_col is None:
        raise ValueError(
            "CamTS CSV needs a timestamp/relative-time column; found: {}".format(
                ", ".join(df.columns)))

    fractions = pd.to_numeric(df[frame_col], errors="coerce")
    valid = fractions.notna()
    dropped = int((~valid).sum())
    if dropped:
        clock.warnings.append(
            "{} CamTS row(s) dropped: frame is not numeric".format(dropped))
    fractions = fractions[valid]

    if "fps" in df.columns:
        fps_values = pd.to_numeric(df["fps"][valid], errors="coerce").dropna()
        if not fps_values.empty:
            clock.fps = float(fps_values.median())

    frames = fractions.astype(int).to_numpy()
    if frames.size:
        minimum = int(frames.min())
        clock.frame_basis = 1 if minimum == 1 else 0
        if minimum not in (0, 1):
            clock.warnings.append(
                "CamTS frame column starts at {}; assuming 1-based".format(minimum))
            clock.frame_basis = 1
    fps = clock.fps if clock.fps and clock.fps > 0 else 30.0

    rel_values: Optional[pd.Series] = None
    if rel_col is not None:
        rel_values = pd.to_numeric(df[rel_col][valid], errors="coerce")
    abs_values: Optional[np.ndarray] = None
    if abs_col is not None:
        abs_values = np.array([_to_epoch(v) for v in df[abs_col][valid]],
                              dtype=float)
        bad = int(np.isnan(abs_values).sum())
        if bad:
            clock.warnings.append(
                "{} CamTS row(s) without a parseable wall-clock timestamp".format(bad))

    for position, frame in enumerate(frames):
        frame_index = int(frame) - clock.frame_basis
        if frame_index < 0:
            continue
        rel = None
        if rel_values is not None:
            value = rel_values.iloc[position]
            if pd.notna(value):
                rel = float(value)
        if rel is None:
            if abs_values is not None and not np.isnan(abs_values[position]):
                rel = float(abs_values[position])
        if rel is None:
            rel = frame_index / fps
        clock.frame_times[frame_index] = rel
        if abs_values is not None and not np.isnan(abs_values[position]):
            clock.frame_abs[frame_index] = float(abs_values[position])

    # Rebuild relative times from the absolute clock when no relative column
    # existed: subtract the first absolute timestamp.
    if rel_col is None and clock.frame_abs:
        first_abs = min(clock.frame_abs.values())
        for frame_index, abs_time in clock.frame_abs.items():
            clock.frame_times[frame_index] = abs_time - first_abs
    return clock


def resolve_events(events: List[EventRecord], clock: Optional[CamClock],
                   duration: float, video_fps: float) -> Tuple[List[EventRecord], EventClockInfo]:
    """Pick the clock axis/unit that actually overlaps the video, and convert.

    Event scorers often write seconds from recording start, but some tools
    write milliseconds, frame numbers, or absolute epoch time.  Rather than
    guessing silently, score each (unit, axis) candidate by how much of the
    events' time span overlaps the available frame-time axis and report the
    decision in the UI.
    """
    if not events:
        return [], EventClockInfo(description="no events")

    fps = video_fps if video_fps and video_fps > 0 else 30.0
    raw_end = max(event.end for event in events)
    rel_axis = (min(clock.frame_times.values()), max(clock.frame_times.values())) \
        if clock and clock.frame_times else (0.0, max(duration, 0.0))
    abs_axis = (min(clock.frame_abs.values()), max(clock.frame_abs.values())) \
        if clock and clock.frame_abs else None

    candidates = []
    for unit, scale in (("seconds", 1.0), ("milliseconds", 0.001),
                        ("frames", 1.0 / fps)):
        for mode, axis in (("relative", rel_axis), ("absolute", abs_axis)):
            if axis is None:
                continue
            low, high = axis
            overlap_sum = 0.0
            outside = 0.0
            for event in events:
                start = event.start * scale
                end = event.end * scale
                overlap_sum += max(0.0, min(end, high) - max(start, low))
                outside += max(0.0, low - start) + max(0.0, end - high)
            # More of the event span must line up with the frame axis; only
            # when two candidates fit equally well does "smaller overshoot"
            # decide (ms vs s). A frames candidate is numerically tiny and
            # always fits, so overlap has to be the primary criterion.
            candidates.append((unit, mode, scale, axis, overlap_sum, outside))

    best = None
    for candidate in candidates:
        if best is None:
            best = candidate
            continue
        if candidate[4] > best[4] + 1e-9:
            best = candidate
        elif abs(candidate[4] - best[4]) <= 1e-9 and candidate[5] < best[5] - 1e-9:
            best = candidate
    if best is None or best[4] <= 0:
        # Nothing overlaps any axis: keep relative seconds and say so; rows
        # will be explicit zeros with coverage 0.
        best = ("seconds", "relative", 1.0, rel_axis, 0.0, 0.0)

    unit, mode, scale, axis, overlap_sum, _ = best
    span = max(axis[1] - axis[0], 1e-9)
    covered = min(overlap_sum, span) / span
    if overlap_sum <= 0:
        description = ("no event window overlaps the video time axis "
                       "(events {:.3f}-{:.3f}, video {:.3f}-{:.3f})").format(
                           min(e.start for e in events) * scale,
                           raw_end * scale, axis[0], axis[1])
    else:
        description = "{} events, {} {}{}".format(
            len(events), unit,
            "" if mode == "relative" else " (absolute clock)",
            " (coverage {:.0f}%)".format(covered * 100) if covered < 0.98 else "")
    info = EventClockInfo(
        mode=mode, unit=unit, scale=scale,
        frame_basis=clock.frame_basis if clock else 0,
        fps=fps, description=description)

    normalized = [
        EventRecord(index=event.index, start=event.start * scale,
                    end=event.end * scale, type_code=event.type_code,
                    type_label=event.type_label, instant=event.end <= event.start)
        for event in events
    ]
    return normalized, info


def _frame_axis_value(fd, mode: str) -> float:
    return float(fd.relative_time if mode == "relative" else fd.timestamp)


def build_event_rows(video_name: str, frame_data, events: List[EventRecord],
                     info: EventClockInfo) -> Tuple[List[dict], List[str]]:
    """Aggregate per-step contributions into each event window.

    Every sample covers the interval [previous sample time, this sample time];
    its step distance/center distance/center time is credited proportionally
    to the part of that interval inside the window.  Adjacent windows therefore
    sum exactly to the session totals and sharing boundaries double-counts
    nothing.
    """
    warnings: List[str] = []
    if not frame_data:
        return [], ["no frame data"]
    if not events:
        return [], warnings

    axis_values = [_frame_axis_value(fd, info.mode) for fd in frame_data]
    rows: List[dict] = []
    for event in events:
        start, end = float(event.start), float(event.end)
        duration = max(0.0, end - start)
        if event.instant or duration <= 0:
            rows.append({
                'Video': video_name,
                'Event': event.index,
                'Type': event.type_label,
                'Type Code': event.type_code,
                'Start (s)': round(start, 3),
                'End (s)': round(end, 3),
                'Duration (s)': 0.0,
                'Samples': 0,
                'Trajectory Points': 0,
                'Distance (cm)': 0.0,
                'Center Distance (cm)': 0.0,
                'Center Time (s)': 0.0,
                'Center Distance (%)': 0.0,
                'Center Time (%)': 0.0,
                'Coverage (%)': 0.0,
            })
            continue

        distance = center_distance = center_time = covered = 0.0
        samples = points = 0
        previous_time = axis_values[0]
        for fd, sample_time in zip(frame_data[1:], axis_values[1:]):
            dt = sample_time - previous_time
            previous_time = sample_time
            if dt <= 0:
                continue
            overlap_start = max(start, sample_time - dt)
            overlap_end = min(end, sample_time)
            if overlap_end <= overlap_start:
                continue
            fraction = (overlap_end - overlap_start) / dt
            distance += fd.step_dist_cm * fraction
            center_distance += fd.step_center_dist_cm * fraction
            center_time += fd.step_center_time_sec * fraction
            covered += overlap_end - overlap_start
            samples += 1
            if fd.position:
                points += 1

        coverage = (covered / duration * 100.0) if duration > 0 else 0.0
        if samples == 0:
            warnings.append(
                "event {} ({}): no samples inside {:.3f}-{:.3f}s".format(
                    event.index, event.type_label, start, end))
        rows.append({
            'Video': video_name,
            'Event': event.index,
            'Type': event.type_label,
            'Type Code': event.type_code,
            'Start (s)': round(start, 3),
            'End (s)': round(end, 3),
            'Duration (s)': round(duration, 3),
            'Samples': samples,
            'Trajectory Points': points,
            'Distance (cm)': round(distance, 3),
            'Center Distance (cm)': round(center_distance, 3),
            'Center Time (s)': round(center_time, 3),
            'Center Distance (%)': round(
                center_distance / distance * 100.0, 2) if distance > 0 else 0.0,
            'Center Time (%)': round(center_time / duration * 100.0, 2),
            'Coverage (%)': round(coverage, 1),
        })
    return rows, warnings


def build_type_summary(rows: List[dict]) -> List[dict]:
    """Group event rows by video + type (never pool videos into one row)."""
    if not rows:
        return []
    df = pd.DataFrame(rows)
    grouped = (
        df.groupby(['Video', 'Type', 'Type Code'], as_index=False)
        .agg(
            Events=('Event', 'count'),
            Duration_s=('Duration (s)', 'sum'),
            Samples=('Samples', 'sum'),
            Trajectory_Points=('Trajectory Points', 'sum'),
            Distance_cm=('Distance (cm)', 'sum'),
            Center_Distance_cm=('Center Distance (cm)', 'sum'),
            Center_Time_s=('Center Time (s)', 'sum'),
        )
        .sort_values(['Video', 'Type Code'])
        .reset_index(drop=True)
    )
    grouped['Center Distance (%)'] = np.where(
        grouped['Distance_cm'] > 0,
        grouped['Center_Distance_cm'] / grouped['Distance_cm'] * 100.0, 0.0)
    grouped['Center Time (%)'] = np.where(
        grouped['Duration_s'] > 0,
        grouped['Center_Time_s'] / grouped['Duration_s'] * 100.0, 0.0)
    grouped['Avg Speed (cm/s)'] = np.where(
        grouped['Duration_s'] > 0,
        grouped['Distance_cm'] / grouped['Duration_s'], 0.0)
    out = []
    for _, row in grouped.iterrows():
        out.append({
            'Video': row['Video'],
            'Type': row['Type'],
            'Type Code': int(row['Type Code']),
            'Events': int(row['Events']),
            'Duration (s)': round(float(row['Duration_s']), 3),
            'Samples': int(row['Samples']),
            'Trajectory Points': int(row['Trajectory_Points']),
            'Distance (cm)': round(float(row['Distance_cm']), 3),
            'Center Distance (cm)': round(float(row['Center_Distance_cm']), 3),
            'Center Time (s)': round(float(row['Center_Time_s']), 3),
            'Center Distance (%)': round(float(row['Center Distance (%)']), 2),
            'Center Time (%)': round(float(row['Center Time (%)']), 2),
            'Avg Speed (cm/s)': round(float(row['Avg Speed (cm/s)']), 2),
        })
    return out


_VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov", ".wmv", ".m4v")
_OUTPUT_NAME_PARTS = ("result", "summary", "frequency", "trajectory",
                      "segment", "metrics", "统计", "结果", "汇总")


def _dedupe(candidates):
    seen = set()
    out = []
    for path, source in candidates:
        key = os.path.normpath(path)
        if key not in seen:
            seen.add(key)
            out.append((path, source))
    return out


def _first_valid(candidates, loader, want_events: bool):
    for path, source in candidates:
        if not os.path.isfile(path):
            continue
        try:
            loaded = loader(path)
        except Exception:
            continue
        if want_events:
            if loaded.events:
                return path, source
        else:
            if loaded.frame_times:
                return path, source
    return None, None


def find_event_files(video_path: str,
                     notes: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str]]:
    """Auto-match an Event/CamTS pair next to a video.

    Mirrors the legacy ``_find_event_file_candidates`` convention:
    for ``<prefix>_cam_<tail>.mp4`` look for ``<prefix>_events_<tail>.csv``;
    otherwise fuzzy-match any CSV containing "event" and the video stem
    (or its ``_cam`` prefix).  The recorder sidecar name
    ``<video>.timestamps.csv`` is tried first.  As a last resort, when the
    folder holds exactly one video, any header-valid Event/CamTS CSV is
    accepted.  CamTS is optional: relative-time events can use the frame
    clock instead.

    ``notes`` (if given) receives human-readable diagnostics.
    """
    note = notes if notes is not None else []
    folder = os.path.dirname(os.path.abspath(video_path))
    stem = os.path.splitext(os.path.basename(video_path))[0]
    prefix = stem.split("_cam", 1)[0] if "_cam" in stem else stem
    stem_lower = stem.lower()
    prefix_lower = prefix.lower()

    camts_candidates = [
        (video_path + ".timestamps.csv", "full-stem"),
        (os.path.join(folder, "{}.timestamps.csv".format(stem)), "full-stem"),
        (os.path.join(folder, "{}_timestamps.csv".format(stem)), "full-stem"),
        (os.path.join(folder, "{}_cam_ts.csv".format(stem)), "full-stem"),
        (os.path.join(folder, "{}_camts.csv".format(stem)), "full-stem"),
    ]
    event_candidates = [
        (os.path.join(folder, "{}_events.csv".format(stem)), "full-stem"),
        (video_path + ".events.csv", "full-stem"),
    ]
    if "_cam" in stem:
        tail = stem.split("_cam", 1)[1]
        if "_" in tail:
            timestamp_tail = tail.split("_", 1)[1]
            event_candidates.extend([
                (os.path.join(folder, "{}_events_{}.csv".format(
                    prefix, timestamp_tail)), "cam-prefix"),
                (os.path.join(folder, "{}_event_{}.csv".format(
                    prefix, timestamp_tail)), "cam-prefix"),
            ])

    try:
        names = sorted(os.listdir(folder))
    except OSError:
        names = []
    for name in names:
        lower = name.lower()
        if not lower.endswith(".csv"):
            continue
        path = os.path.join(folder, name)
        if ("event" in lower or "事件" in lower) and prefix_lower in lower:
            source = "full-stem" if stem_lower in lower else "prefix"
            event_candidates.append((path, source))
        if (any(key in lower for key in
                ("timestamp", "time_stamp", "cam_ts", "camts", "时间戳", "相机时间"))
                and (stem_lower in lower or prefix_lower in lower)):
            source = "full-stem" if stem_lower in lower else "prefix"
            camts_candidates.append((path, source))

    camts_candidates = _dedupe(camts_candidates)
    event_candidates = _dedupe(event_candidates)

    event_path, event_source = _first_valid(
        event_candidates, load_event_csv, want_events=True)
    camts_path, camts_source = _first_valid(
        camts_candidates, load_camts_csv, want_events=False)

    # Last resort for one-video folders: a header-valid CSV beside the only
    # video is almost certainly its event file / camera clock.
    if event_path is None or camts_path is None:
        try:
            videos = [name for name in names
                      if name.lower().endswith(_VIDEO_EXTS)]
        except Exception:
            videos = []
        if len(videos) == 1:
            fallback = [
                os.path.join(folder, name) for name in names
                if name.lower().endswith(".csv")
                and not any(part in name.lower() for part in _OUTPUT_NAME_PARTS)
            ]
            if event_path is None:
                event_path, event_source = _first_valid(
                    [(path, "single-folder") for path in fallback
                     if os.path.normpath(path) != os.path.normpath(camts_path or "")],
                    load_event_csv, want_events=True)
            if camts_path is None:
                camts_path, camts_source = _first_valid(
                    [(path, "single-folder") for path in fallback
                     if os.path.normpath(path) != os.path.normpath(event_path or "")],
                    load_camts_csv, want_events=False)

    if event_path:
        note.append("event: {} ({})".format(os.path.basename(event_path),
                                            event_source))
    else:
        tried = [os.path.basename(path) for path, _ in event_candidates[:6]]
        note.append("event: none — tried {}".format(
            ", ".join(tried) if tried else "(no candidates)"))
    if camts_path:
        note.append("camts: {} ({})".format(os.path.basename(camts_path),
                                            camts_source))
    else:
        note.append("camts: none — frame clock will be used")
    return event_path, camts_path