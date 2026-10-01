# -*- coding: utf-8 -*-
"""Data models for the TST (Tail Suspension Test) module.

Follows the NOR module's per-module prefix convention (``TST``). The TST
per-frame unit is a *behavior state* (struggling / immobile / swinging) rather
than a zone classification, so ``TSTFrameData`` carries the per-frame labels
from both algorithms plus the underlying flow/feature signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TSTFrameData:
    """One analyzed frame for one ROI.

    ``is_struggling`` is the FINAL label (LIS, after ``apply_tst_lis_labels``
    post-processing); ``legacy_is_struggling`` / ``is_swinging`` come from the
    v1 legacy tracker. Fields mirror the per-frame log that is exported to Excel.
    """

    frame: int
    time_sec: float
    roi_id: int
    roi_name: str
    detected: bool = True
    is_struggling: bool = False
    legacy_is_struggling: bool = False
    is_swinging: bool = False
    flow_p90_mm_s: float = 0.0
    flow_entropy: float = 1.0
    coherence: float = 0.0
    speed_mm_s: float = 0.0
    speed_std_mm_s: float = 0.0
    swing_score: float = 0.0
    struggle_score: float = 0.0
    swing_margin: float = 0.0
    acf_peak: float = 0.0
    lis_reason: str = "state_persistence"
    lis_confidence: str = "medium"
    # Key LIS residual-motion features (prefixed columns in the log).
    residual_motion: float = 0.0
    peripheral_motion: float = 0.0
    highfreq_motion: float = 0.0
    shape_change: float = 0.0
    periodicity: float = 0.0
    global_motion_norm: float = 0.0

    def to_log_dict(self) -> Dict[str, Any]:
        return {
            "Frame": self.frame,
            "Time (s)": round(self.time_sec, 3),
            "ROI ID": self.roi_id,
            "ROI Name": self.roi_name,
            "Detected": int(self.detected),
            "Struggling (LIS)": int(self.is_struggling),
            "Struggling (Legacy)": int(self.legacy_is_struggling),
            "Swinging": int(self.is_swinging),
            "Flow P90 (mm/s)": round(self.flow_p90_mm_s, 2),
            "Flow Entropy": round(self.flow_entropy, 3),
            "Coherence": round(self.coherence, 3),
            "Speed (mm/s)": round(self.speed_mm_s, 2),
            "Speed Std (mm/s)": round(self.speed_std_mm_s, 2),
            "Swing Score": round(self.swing_score, 3),
            "Struggle Score": round(self.struggle_score, 3),
            "Swing Margin": round(self.swing_margin, 3),
            "ACF Peak": round(self.acf_peak, 3),
            "LIS Reason": self.lis_reason,
            "LIS Confidence": self.lis_confidence,
            "Residual Motion": round(self.residual_motion, 4),
            "Peripheral Motion": round(self.peripheral_motion, 4),
            "High-Freq Motion": round(self.highfreq_motion, 4),
            "Shape Change": round(self.shape_change, 4),
            "Periodicity": round(self.periodicity, 4),
            "Global Motion": round(self.global_motion_norm, 4),
        }


@dataclass
class TSTMetrics:
    """Per-ROI summary metrics for one video (immobility / struggling)."""

    roi_id: int
    roi_name: str
    total_time: float = 0.0
    detected_time: float = 0.0
    uncertain_time: float = 0.0
    immobility_time: float = 0.0
    struggling_time: float = 0.0
    immobility_percent: float = 0.0
    struggling_percent: float = 0.0
    detected_rate_percent: float = 0.0
    uncertain_percent: float = 0.0
    immobility_episodes: int = 0
    struggling_episodes: int = 0
    immobility_frequency_per_min: float = 0.0
    struggling_frequency_per_min: float = 0.0
    latency_to_immobility_seconds: Optional[float] = None
    swing_frames: int = 0
    swing_percent: float = 0.0
    detected_frames: int = 0
    undetected_frames: int = 0
    total_frames: int = 0
    flow_thr_hi: float = 0.0
    flow_thr_lo: float = 0.0
    speed_std_thr_hi: float = 0.0
    speed_std_thr_lo: float = 0.0
    # User-adjustable minimum-duration thresholds (seconds) applied by the
    # worker's filter_min_duration post-pass; 0.0 = disabled (traceability).
    immobility_min_s: float = 0.0
    struggling_min_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ROI ID": self.roi_id,
            "ROI Name": self.roi_name,
            "Duration (s)": round(self.total_time, 2),
            "Detected Time (s)": round(self.detected_time, 2),
            "Uncertain Time (s)": round(self.uncertain_time, 2),
            "Immobility Time (s)": round(self.immobility_time, 2),
            "Struggling Time (s)": round(self.struggling_time, 2),
            "Immobility (%)": round(self.immobility_percent, 1),
            "Struggling (%)": round(self.struggling_percent, 1),
            "Detected Rate (%)": round(self.detected_rate_percent, 1),
            "Uncertain (%)": round(self.uncertain_percent, 1),
            "Immobility Episodes": self.immobility_episodes,
            "Struggling Episodes": self.struggling_episodes,
            "Immobility /min": round(self.immobility_frequency_per_min, 2),
            "Struggling /min": round(self.struggling_frequency_per_min, 2),
            "Latency to First Immobility (s)": (
                round(self.latency_to_immobility_seconds, 2)
                if self.latency_to_immobility_seconds is not None
                else None
            ),
            "Swing Frames": self.swing_frames,
            "Swing (%)": round(self.swing_percent, 1),
            "Detected Frames": self.detected_frames,
            "Undetected Frames": self.undetected_frames,
            "Total Frames": self.total_frames,
            "Flow Threshold Lo/Hi": f"{self.flow_thr_lo:.2f}/{self.flow_thr_hi:.2f}",
            "Speed-Std Threshold Lo/Hi": f"{self.speed_std_thr_lo:.2f}/{self.speed_std_thr_hi:.2f}",
            "Immobility Min (s)": self.immobility_min_s,
            "Struggling Min (s)": self.struggling_min_s,
        }


@dataclass
class TSTVideoResult:
    """Per-video analysis result (all ROIs)."""

    video_path: str
    video_name: str
    frame_data: List[TSTFrameData] = field(default_factory=list)
    roi_metrics: List[TSTMetrics] = field(default_factory=list)
    positions: Dict[int, List[Tuple[float, float]]] = field(default_factory=dict)
    roi_configs: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "completed"
