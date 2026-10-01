#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Barnes Maze Module - Tracking Analyzer"""

import numpy as np
from typing import List, Tuple

from .models import BarnesFrameData, BarnesMetrics
from .roi_manager import BarnesRoiManager


class BarnesAnalyzer:
    """Analyzes tracking data for Barnes Maze (distance/speed only)."""

    def __init__(self, roi: BarnesRoiManager, fps: float = 30.0):
        self.roi = roi
        self.fps = fps
        self.frame_data: List[BarnesFrameData] = []
        self.positions: List[Tuple[float, float]] = []

    def add_detection(self, frame_id: int, x_px: float, y_px: float, confidence: float):
        if not self.roi.is_inside_arena(x_px, y_px):
            return

        time_sec = frame_id / self.fps if self.fps > 0 else 0.0
        cx, cy = self.roi.circle_center
        x_cm = (x_px - cx) * self.roi.scale_cm_per_pixel
        y_cm = (y_px - cy) * self.roi.scale_cm_per_pixel

        distance = 0.0
        velocity = 0.0
        total_dist = 0.0

        if self.frame_data:
            last = self.frame_data[-1]
            dx = (x_px - last.x_px) * self.roi.scale_cm_per_pixel
            dy = (y_px - last.y_px) * self.roi.scale_cm_per_pixel
            distance = np.sqrt(dx**2 + dy**2)
            dt = time_sec - last.time_sec
            if dt > 0:
                velocity = distance / dt
            total_dist = last.total_distance_cm + distance

        fd = BarnesFrameData(
            frame=frame_id,
            time_sec=time_sec,
            x_px=x_px, y_px=y_px,
            x_cm=x_cm, y_cm=y_cm,
            confidence=confidence,
            distance_cm=distance,
            velocity_cm_s=velocity,
            total_distance_cm=total_dist,
        )
        self.frame_data.append(fd)
        self.positions.append((x_px, y_px))

    def calculate_metrics(self) -> BarnesMetrics:
        m = BarnesMetrics()
        if not self.frame_data:
            return m
        m.total_time = self.frame_data[-1].time_sec - self.frame_data[0].time_sec
        m.total_distance_cm = self.frame_data[-1].total_distance_cm
        m.detection_count = len(self.frame_data)

        first = self.frame_data[0]
        last = self.frame_data[-1]
        dx = (last.x_px - first.x_px) * self.roi.scale_cm_per_pixel
        dy = (last.y_px - first.y_px) * self.roi.scale_cm_per_pixel
        m.straight_distance_cm = np.sqrt(dx**2 + dy**2)

        if m.total_distance_cm > 0:
            m.path_efficiency = m.straight_distance_cm / m.total_distance_cm
        if m.total_time > 0:
            m.avg_velocity_cm_s = m.total_distance_cm / m.total_time

        velocities = [fd.velocity_cm_s for fd in self.frame_data]
        if velocities:
            m.max_velocity_cm_s = max(velocities)

        xs = [fd.x_cm for fd in self.frame_data]
        ys = [fd.y_cm for fd in self.frame_data]
        width_cm = max(xs) - min(xs)
        height_cm = max(ys) - min(ys)
        m.activity_area_cm2 = width_cm * height_cm

        return m

    def get_trajectory_data(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.positions:
            return np.array([]), np.array([])
        arr = np.array(self.positions)
        return arr[:, 0], arr[:, 1]

    def clear(self):
        self.frame_data.clear()
        self.positions.clear()
