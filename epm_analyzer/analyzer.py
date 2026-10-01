#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EPM Analyzer - Tracking Data Analyzer
"""

import numpy as np
import pandas as pd
from collections import deque
from typing import List, Tuple

from models import TrackingFrame, BehaviorMetrics
from roi_manager import ROIManager


class TrackingAnalyzer:
    """Tracking data analyzer"""
    def __init__(self, roi_manager: ROIManager):
        self.roi = roi_manager
        self.tracks: List[TrackingFrame] = []
        self.zone_history: deque = deque(maxlen=5)

    def add_frame(self, frame_id: int, timestamp: float, x: float, y: float, confidence: float = 1.0):
        zone_name = self.roi.get_zone_name(x, y)
        speed = 0.0
        distance = 0.0
        if self.tracks:
            last = self.tracks[-1]
            dx = x - last.x
            dy = y - last.y
            dt = timestamp - last.timestamp
            # Convert pixel displacement to mm using ROI calibration scales.
            distance = np.sqrt((dx * self.roi.scale_x)**2 + (dy * self.roi.scale_y)**2)
            if dt > 0:
                speed = distance / dt
        frame = TrackingFrame(frame_id, timestamp, x, y, confidence, zone_name, speed, distance)
        self.tracks.append(frame)
        self.zone_history.append(zone_name)

    def calculate_metrics(self) -> BehaviorMetrics:
        if not self.tracks:
            return BehaviorMetrics()
        metrics = BehaviorMetrics()
        metrics.total_time = self.tracks[-1].timestamp - self.tracks[0].timestamp
        prev_zone = "unknown"
        for i, track in enumerate(self.tracks):
            metrics.total_distance += track.distance
            if track.zone == "open_arm":
                metrics.open_arm_time += self._get_time_in_zone(i)
                metrics.open_arm_distance += track.distance
                if prev_zone != "open_arm" and self._is_valid_entry(i, "open_arm"):
                    metrics.open_arm_entries += 1
            elif track.zone == "closed_arm":
                metrics.closed_arm_time += self._get_time_in_zone(i)
                metrics.closed_arm_distance += track.distance
                if prev_zone != "closed_arm" and self._is_valid_entry(i, "closed_arm"):
                    metrics.closed_arm_entries += 1
            elif track.zone == "center":
                metrics.center_time += self._get_time_in_zone(i)
                if prev_zone != "center" and self._is_valid_entry(i, "center"):
                    metrics.center_entries += 1
            prev_zone = track.zone
            if track.speed > metrics.max_speed:
                metrics.max_speed = track.speed
        total_entries = metrics.open_arm_entries + metrics.closed_arm_entries
        if total_entries > 0:
            metrics.oe_percent = (metrics.open_arm_entries / total_entries) * 100
        if metrics.total_time > 0:
            metrics.ot_percent = (metrics.open_arm_time / metrics.total_time) * 100
            metrics.avg_speed = metrics.total_distance / metrics.total_time
        return metrics

    def _get_time_in_zone(self, idx: int) -> float:
        if idx == 0:
            return 0
        return self.tracks[idx].timestamp - self.tracks[idx-1].timestamp

    def _is_valid_entry(self, idx: int, zone_type: str) -> bool:
        count = 0
        for i in range(max(0, idx-2), min(len(self.tracks), idx+3)):
            if self.tracks[i].zone == zone_type:
                count += 1
        return count >= 2

    def get_trajectory_data(self) -> Tuple[np.ndarray, np.ndarray]:
        x = np.array([t.x for t in self.tracks])
        y = np.array([t.y for t in self.tracks])
        return x, y

    def get_zone_timeline(self) -> pd.DataFrame:
        data = []
        for t in self.tracks:
            data.append({'frame': t.frame_id, 'time': t.timestamp, 'x': t.x, 'y': t.y,
                        'zone': t.zone, 'speed': t.speed})
        return pd.DataFrame(data)

    def export_to_excel(self, output_path: str, metrics: BehaviorMetrics):
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            metrics_df = pd.DataFrame([metrics.to_dict()])
            metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
            traj_df = self.get_zone_timeline()
            traj_df.to_excel(writer, sheet_name='Trajectory', index=False)
            if len(traj_df) > 0:
                traj_df['time_bin'] = pd.cut(traj_df['time'], bins=30)
                timeline = traj_df.groupby('time_bin')['zone'].value_counts().unstack(fill_value=0)
                timeline.to_excel(writer, sheet_name='Timeline')
            zone_stats = traj_df.groupby('zone').agg({'time': ['count', 'min', 'max'], 'speed': ['mean', 'max']}).reset_index()
            zone_stats.to_excel(writer, sheet_name='Zone Stats', index=False)

    def clear(self):
        self.tracks.clear()
        self.zone_history.clear()
