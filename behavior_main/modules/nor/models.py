#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NOR Module - Data Models (Multi-Object)"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class NORFrameData:
    frame: int
    time_sec: float
    nose_x: float
    nose_y: float
    confidence: float
    zone: str = "none"  # zone name or "none"


@dataclass
class NORMATrics:
    total_time: float = 0.0
    total_exploration_sec: float = 0.0
    discrimination_index: float = 0.0
    preference_ratio: float = 0.0
    detection_count: int = 0
    # aggregate by type
    novel_time_sec: float = 0.0
    familiar_time_sec: float = 0.0
    novel_entries: int = 0
    familiar_entries: int = 0
    # per-object breakdown: {zone_name: seconds}
    per_object_time: Dict[str, float] = field(default_factory=dict)
    per_object_entries: Dict[str, int] = field(default_factory=dict)
    per_object_type: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {
            'Duration (s)': round(self.total_time, 2),
            'Total Exploration (s)': round(self.total_exploration_sec, 2),
            'Novel Time Total (s)': round(self.novel_time_sec, 2),
            'Familiar Time Total (s)': round(self.familiar_time_sec, 2),
            'Discrimination Index': round(self.discrimination_index, 3),
            'Preference Ratio (Novel %)': round(self.preference_ratio, 1),
            'Novel Entries': self.novel_entries,
            'Familiar Entries': self.familiar_entries,
            'Detections': self.detection_count,
        }
        for name, t in self.per_object_time.items():
            obj_type = self.per_object_type.get(name, '?')
            entries = self.per_object_entries.get(name, 0)
            d[f'{name} ({obj_type}) Time (s)'] = round(t, 2)
            d[f'{name} ({obj_type}) Entries'] = entries
        return d


@dataclass
class NORVideoResult:
    video_path: str
    video_name: str
    metrics: NORMATrics
    frame_data: List[NORFrameData] = field(default_factory=list)
    positions: List[Tuple[float, float]] = field(default_factory=list)
    status: str = "completed"
