#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Barnes Maze Module - Data Models"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class BarnesFrameData:
    frame: int
    time_sec: float
    x_px: float
    y_px: float
    x_cm: float
    y_cm: float
    confidence: float
    distance_cm: float = 0.0
    velocity_cm_s: float = 0.0
    total_distance_cm: float = 0.0


@dataclass
class BarnesMetrics:
    total_time: float = 0.0
    total_distance_cm: float = 0.0
    straight_distance_cm: float = 0.0
    path_efficiency: float = 0.0
    avg_velocity_cm_s: float = 0.0
    max_velocity_cm_s: float = 0.0
    activity_area_cm2: float = 0.0
    detection_count: int = 0

    def to_dict(self) -> dict:
        return {
            'Duration (s)': round(self.total_time, 2),
            'Total Distance (cm)': round(self.total_distance_cm, 2),
            'Straight-line Distance (cm)': round(self.straight_distance_cm, 2),
            'Path Efficiency': round(self.path_efficiency, 3),
            'Avg Velocity (cm/s)': round(self.avg_velocity_cm_s, 2),
            'Max Velocity (cm/s)': round(self.max_velocity_cm_s, 2),
            'Activity Area (cm2)': round(self.activity_area_cm2, 1),
            'Detections': self.detection_count,
        }


@dataclass
class BarnesVideoResult:
    video_path: str
    video_name: str
    metrics: BarnesMetrics
    frame_data: List[BarnesFrameData] = field(default_factory=list)
    positions: List[Tuple[float, float]] = field(default_factory=list)
    status: str = "completed"
