#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NOR Module - Exploration event intervals.

Turns the analyzer's per-frame zone column into the event-level record the
aggregate metrics cannot express: *when* the animal explored *which* object,
and for how long.

    object,type,enter_frame,enter_time_sec,exit_frame,exit_time_sec,duration_sec
    Novel A,novel,372,12.400,465,15.500,3.100

One row per visit — an interval opens on the frame the nose enters an object
zone and closes on the frame it leaves (or on the last analyzed frame if the
session ends while the animal is still exploring). The interval boundaries are
derived with the same transition rule as ``NORAnalyzer.calculate_metrics``
(``prev_zone != fd.zone``), so the row count for an object equals its entry
count in the metrics.

Note the one intentional difference from ``per_object_time``: that metric adds
``dt`` for every frame *inside* the zone (so an interval of N frames contributes
``N * dt``), while ``duration_sec`` here is the elapsed time between entering
and leaving (``(exit_frame - enter_frame) / fps``). Summed over a session the
event durations therefore run about one frame short per visit.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

EVENT_HEADER: Sequence[str] = [
    "object", "type", "enter_frame", "enter_time_sec",
    "exit_frame", "exit_time_sec", "duration_sec",
]

NONE_ZONE = "none"


def exploration_intervals(frame_data: List, zone_types: Dict[str, str]) -> List[dict]:
    """Build one row per object-zone visit from ``NORFrameData`` frames.

    Args:
        frame_data: the analyzer's per-frame records (``frame``, ``time_sec``,
            ``zone``), in frame order.
        zone_types: ``{zone_name: "novel" | "familiar"}`` — the analyzer's
            ``metrics.per_object_type``. Zones absent from this map are treated
            as background, matching the metrics' own filtering.

    Returns:
        A list of dicts keyed by :data:`EVENT_HEADER`.
    """
    events: List[dict] = []
    if not frame_data:
        return events

    open_zone = None      # zone name of the interval currently open, if any
    enter_fd = None
    prev_fd = None

    def close(exit_fd) -> None:
        if open_zone is None or enter_fd is None or exit_fd is None:
            return
        enter_t = float(enter_fd.time_sec)
        exit_t = float(exit_fd.time_sec)
        events.append({
            "object": open_zone,
            "type": zone_types.get(open_zone, ""),
            "enter_frame": int(enter_fd.frame),
            "enter_time_sec": round(enter_t, 3),
            "exit_frame": int(exit_fd.frame),
            "exit_time_sec": round(exit_t, 3),
            "duration_sec": round(max(0.0, exit_t - enter_t), 3),
        })

    for fd in frame_data:
        zone = fd.zone
        if zone != NONE_ZONE and zone in zone_types:
            if open_zone is None:
                open_zone, enter_fd = zone, fd
            elif zone != open_zone:
                # Direct hand-off between two object zones: close the old
                # interval on the last frame that was still inside it.
                close(prev_fd if prev_fd is not None else fd)
                open_zone, enter_fd = zone, fd
        elif open_zone is not None:
            close(prev_fd if prev_fd is not None else fd)
            open_zone, enter_fd = None, None
        prev_fd = fd

    # Session ended mid-visit: close on the last frame analyzed.
    if open_zone is not None:
        close(frame_data[-1])

    return events


def events_to_rows(events: List[dict]) -> List[list]:
    """Project event dicts onto :data:`EVENT_HEADER` column order."""
    return [[e.get(key, "") for key in EVENT_HEADER] for e in events]
