#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NOR Module - Tracking Analyzer (Multi-Object)"""

from typing import List, Tuple

from .models import NORFrameData, NORMATrics
from .roi_manager import NORZoneManager


class NORAnalyzer:
    """Analyzes nose tracking data for Novel Object Recognition with N objects."""

    def __init__(self, zone_manager: NORZoneManager, fps: float = 30.0):
        self.zones = zone_manager
        self.fps = fps
        self.frame_data: List[NORFrameData] = []
        self.positions: List[Tuple[float, float]] = []

    def add_detection(self, frame_id: int, nose_x: float, nose_y: float, confidence: float):
        time_sec = frame_id / self.fps if self.fps > 0 else 0.0
        zone_name = self.zones.get_zone_at(nose_x, nose_y)

        fd = NORFrameData(
            frame=frame_id,
            time_sec=time_sec,
            nose_x=nose_x,
            nose_y=nose_y,
            confidence=confidence,
            zone=zone_name,
        )
        self.frame_data.append(fd)
        self.positions.append((nose_x, nose_y))

    def calculate_metrics(self) -> NORMATrics:
        m = NORMATrics()
        if not self.frame_data:
            return m

        m.total_time = self.frame_data[-1].time_sec - self.frame_data[0].time_sec
        m.detection_count = len(self.frame_data)

        dt = 1.0 / self.fps if self.fps > 0 else 0.033

        zone_type_map = {z.name: z.obj_type for z in self.zones.zones}
        m.per_object_type = dict(zone_type_map)

        per_obj_time = {z.name: 0.0 for z in self.zones.zones}
        per_obj_entries = {z.name: 0 for z in self.zones.zones}

        prev_zone = "none"
        for fd in self.frame_data:
            if fd.zone != "none" and fd.zone in per_obj_time:
                per_obj_time[fd.zone] += dt
                if prev_zone != fd.zone:
                    per_obj_entries[fd.zone] += 1
            prev_zone = fd.zone

        m.per_object_time = per_obj_time
        m.per_object_entries = per_obj_entries

        for name, t in per_obj_time.items():
            obj_type = zone_type_map.get(name, "familiar")
            if obj_type == "novel":
                m.novel_time_sec += t
                m.novel_entries += per_obj_entries[name]
            else:
                m.familiar_time_sec += t
                m.familiar_entries += per_obj_entries[name]

        m.total_exploration_sec = m.novel_time_sec + m.familiar_time_sec
        if m.total_exploration_sec > 0:
            m.discrimination_index = (
                (m.novel_time_sec - m.familiar_time_sec) / m.total_exploration_sec)
            m.preference_ratio = (m.novel_time_sec / m.total_exploration_sec) * 100

        return m

    def get_trajectory_data(self) -> Tuple[list, list]:
        if not self.positions:
            return [], []
        xs = [p[0] for p in self.positions]
        ys = [p[1] for p in self.positions]
        return xs, ys

    def clear(self):
        self.frame_data.clear()
        self.positions.clear()
