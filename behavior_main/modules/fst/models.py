# -*- coding: utf-8 -*-
"""Data models for the FST (Forced Swim Test) module.

The FST pipeline is a faithful port of MouseScope's ``ForcedSwimTracker``
(bg subtraction + optical flow + speed + shape -> motion score -> state).
``FSTFrameData`` maps one row of ``ForcedSwimTracker.frame_records`` and
``FSTMetrics`` maps one ``ForcedSwimTracker.build_summary()`` dict, so the
numbers match MouseScope's FST output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

STATE_ACTIVE = "active"
STATE_IMMOBILE = "immobile"
STATE_UNCERTAIN = "uncertain"
STATE_OUTSIDE = "outside"


@dataclass
class FSTFrameData:
    """One analyzed frame for one ROI (raw tracker record row)."""

    frame: int
    time_sec: float
    roi_id: int
    roi_name: str
    detected: bool = False
    state: str = STATE_UNCERTAIN
    motion_score: Optional[float] = None
    smoothed_motion_score: Optional[float] = None
    threshold_low: float = 0.08
    threshold_high: float = 0.108
    centroid_x: Optional[float] = None
    centroid_y: Optional[float] = None
    speed_cm_s: float = 0.0
    flow_p90_cm_s: float = 0.0
    area_px: Optional[float] = None
    in_stats_window: bool = True

    @property
    def is_active(self) -> bool:
        return self.state == STATE_ACTIVE

    @property
    def is_immobile(self) -> bool:
        return self.state == STATE_IMMOBILE

    def to_log_dict(self) -> Dict[str, Any]:
        return {
            "Frame": self.frame,
            "Time (s)": round(self.time_sec, 3),
            "ROI ID": self.roi_id,
            "ROI Name": self.roi_name,
            "State": self.state,
            "Active": int(self.is_active),
            "Immobile": int(self.is_immobile),
            "Detected": int(self.detected),
            "Motion Score": round(self.motion_score, 6) if self.motion_score is not None else None,
            "Smoothed Score": round(self.smoothed_motion_score, 6) if self.smoothed_motion_score is not None else None,
            "Threshold Low": round(self.threshold_low, 4),
            "Threshold High": round(self.threshold_high, 4),
            "Centroid X": round(self.centroid_x, 2) if self.centroid_x is not None else None,
            "Centroid Y": round(self.centroid_y, 2) if self.centroid_y is not None else None,
            "Speed (px/s)": round(self.speed_cm_s, 3),
            "Flow P90 (px/s)": round(self.flow_p90_cm_s, 3),
            "Area (px)": round(self.area_px, 1) if self.area_px is not None else None,
        }


@dataclass
class FSTMetrics:
    """Per-ROI summary metrics from ``ForcedSwimTracker.build_summary``."""

    roi_id: int
    roi_name: str
    total_time_s: float = 0.0
    total_frames: int = 0
    detected_frames: int = 0
    detected_rate_percent: float = 0.0
    detected_time_s: float = 0.0
    immobility_time_s: float = 0.0
    active_time_s: float = 0.0
    uncertain_time_s: float = 0.0
    immobility_percent: float = 0.0
    active_percent: float = 0.0
    uncertain_percent: float = 0.0
    immobility_percent_detected: float = 0.0
    immobility_bouts: int = 0
    longest_immobility_bout_s: float = 0.0
    latency_to_immobility_s: Optional[float] = None
    mean_motion_score: Optional[float] = None
    max_motion_score: Optional[float] = None
    immobility_threshold: float = 0.08
    active_threshold: float = 0.108
    auto_threshold: bool = True
    cylinder_diameter_cm: float = 10.0
    cm_per_px: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ROI ID": self.roi_id,
            "ROI Name": self.roi_name,
            "Duration (s)": round(self.total_time_s, 2),
            "Total Frames": self.total_frames,
            "Detected Frames": self.detected_frames,
            "Detected (%)": round(self.detected_rate_percent, 1),
            "Active Time (s)": round(self.active_time_s, 2),
            "Active (%)": round(self.active_percent, 1),
            "Immobility Time (s)": round(self.immobility_time_s, 2),
            "Immobility (%)": round(self.immobility_percent, 1),
            "Immobility (% of detected)": round(self.immobility_percent_detected, 1),
            "Uncertain Time (s)": round(self.uncertain_time_s, 2),
            "Uncertain (%)": round(self.uncertain_percent, 1),
            "Immobility Bouts": self.immobility_bouts,
            "Longest Bout (s)": round(self.longest_immobility_bout_s, 2),
            "Latency to First Immobility (s)": (
                round(self.latency_to_immobility_s, 2)
                if self.latency_to_immobility_s is not None else None
            ),
            "Mean Motion Score": (
                round(self.mean_motion_score, 4) if self.mean_motion_score is not None else None
            ),
            "Max Motion Score": (
                round(self.max_motion_score, 4) if self.max_motion_score is not None else None
            ),
            "Immobility Threshold": round(self.immobility_threshold, 4),
            "Active Threshold": round(self.active_threshold, 4),
            "Auto Threshold": int(self.auto_threshold),
        }


@dataclass
class FSTVideoResult:
    """Per-video analysis result (all ROIs)."""

    video_path: str
    video_name: str
    fps: float = 30.0
    frame_data: List[FSTFrameData] = field(default_factory=list)
    roi_metrics: List[FSTMetrics] = field(default_factory=list)
    roi_configs: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "completed"
