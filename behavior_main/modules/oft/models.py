#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - Data Models"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class OFTFrameData:
    frame: int
    frame_index: int
    time_sec: float
    position: Optional[Tuple[float, float]] = None
    in_center: bool = False
    is_resting: bool = False
    step_dist_cm: float = 0.0
    step_center_dist_cm: float = 0.0
    step_center_time_sec: float = 0.0
    # Camera clock for event alignment; both default to time_sec when no
    # CamTS CSV was supplied.
    timestamp: float = 0.0
    relative_time: float = 0.0


@dataclass
class OFTMetrics:
    total_time: float = 0.0
    total_distance_cm: float = 0.0
    center_distance_cm: float = 0.0
    center_time_sec: float = 0.0
    center_distance_percent: float = 0.0
    center_time_percent: float = 0.0
    avg_speed_cm_s: float = 0.0
    max_speed_cm_s: float = 0.0
    resting_time_sec: float = 0.0
    resting_percent: float = 0.0
    trajectory_points: int = 0

    def to_dict(self) -> dict:
        return {
            'Duration (s)': round(self.total_time, 2),
            'Total Distance (cm)': round(self.total_distance_cm, 2),
            'Center Distance (cm)': round(self.center_distance_cm, 2),
            'Center Time (s)': round(self.center_time_sec, 2),
            'Center Distance (%)': round(self.center_distance_percent, 1),
            'Center Time (%)': round(self.center_time_percent, 1),
            'Avg Speed (cm/s)': round(self.avg_speed_cm_s, 2),
            'Max Speed (cm/s)': round(self.max_speed_cm_s, 2),
            'Resting Time (s)': round(self.resting_time_sec, 2),
            'Resting (%)': round(self.resting_percent, 1),
            'Trajectory Points': self.trajectory_points,
        }


@dataclass
class IntervalRow:
    segment: int
    start_sec: float
    end_sec: float
    distance_cm: float = 0.0
    center_distance_cm: float = 0.0
    center_time_sec: float = 0.0
    center_distance_pct: float = 0.0
    center_time_pct: float = 0.0
    avg_speed_cm_s: float = 0.0


@dataclass
class OFTVideoResult:
    video_path: str
    video_name: str
    metrics: OFTMetrics
    frame_data: List[OFTFrameData] = field(default_factory=list)
    interval_rows: List[IntervalRow] = field(default_factory=list)
    speeds: List[float] = field(default_factory=list)
    positions: List[Tuple[float, float]] = field(default_factory=list)
    status: str = "completed"
    # Event segmentation (empty unless Event/CamTS files were supplied).
    event_rows: List[dict] = field(default_factory=list)
    event_type_rows: List[dict] = field(default_factory=list)
    event_info: Optional[object] = None
    event_warnings: List[str] = field(default_factory=list)
    # ROI used while analysing this video, so redrawing heatmap/trajectory
    # after a later re-calibration cannot pair new ROI data with old positions.
    roi_data: dict = field(default_factory=dict)
