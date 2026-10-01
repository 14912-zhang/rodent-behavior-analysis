#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EPM Analyzer - Data Models
"""

from dataclasses import dataclass
from typing import Tuple, Dict, List, Optional


@dataclass
class Zone:
    """Maze zone definition"""
    name: str
    zone_type: str
    x1: float
    y1: float
    x2: float
    y2: float
    color: str = "#FFFFFF"
    polygon: Optional[List[Tuple[float, float]]] = None

    def contains(self, x: float, y: float) -> bool:
        if self.polygon and len(self.polygon) >= 3:
            return self._point_in_polygon(x, y, self.polygon)
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def _point_in_polygon(self, x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
        inside = False
        n = len(polygon)
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            intersects = ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
            )
            if intersects:
                inside = not inside
            j = i
        return inside

    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def width(self) -> float:
        return abs(self.x2 - self.x1)

    def height(self) -> float:
        return abs(self.y2 - self.y1)


@dataclass
class TrackingFrame:
    """Single frame tracking data"""
    frame_id: int
    timestamp: float
    x: float
    y: float
    confidence: float
    zone: str = "unknown"
    speed: float = 0.0
    distance: float = 0.0


@dataclass
class BehaviorMetrics:
    """Behavioral metrics"""
    total_time: float = 0.0
    total_distance: float = 0.0
    avg_speed: float = 0.0
    max_speed: float = 0.0
    open_arm_entries: int = 0
    open_arm_time: float = 0.0
    open_arm_distance: float = 0.0
    closed_arm_entries: int = 0
    closed_arm_time: float = 0.0
    closed_arm_distance: float = 0.0
    center_time: float = 0.0
    center_entries: int = 0
    oe_percent: float = 0.0
    ot_percent: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'Duration(s)': round(self.total_time, 2),
            'Total Distance(m)': round(self.total_distance / 1000, 2),
            'Avg Speed(cm/s)': round(self.avg_speed / 10, 2),
            'Max Speed(cm/s)': round(self.max_speed / 10, 2),
            'Open Arm Entries(OE)': self.open_arm_entries,
            'Open Arm Time(s)': round(self.open_arm_time, 2),
            'Open Arm Distance(cm)': round(self.open_arm_distance / 10, 2),
            'Closed Arm Entries(CE)': self.closed_arm_entries,
            'Closed Arm Time(s)': round(self.closed_arm_time, 2),
            'Closed Arm Distance(cm)': round(self.closed_arm_distance / 10, 2),
            'Center Entries': self.center_entries,
            'Center Time(s)': round(self.center_time, 2),
            'Total Entries': self.open_arm_entries + self.closed_arm_entries,
            'OE%': round(self.oe_percent, 2),
            'OT%': round(self.ot_percent, 2),
        }


@dataclass
class VideoResult:
    """Single video analysis result"""
    video_path: str
    video_name: str
    metrics: BehaviorMetrics
    analyzer: 'TrackingAnalyzer'
    status: str = "pending"
