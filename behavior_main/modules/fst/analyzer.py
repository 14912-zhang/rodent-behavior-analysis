# -*- coding: utf-8 -*-
"""FST analyzer: drives one MouseScope ``ForcedSwimTracker`` per chamber.

Faithful port of ``MouseScope/services/forced_swim_session.py``'s per-video
pipeline: builds the shared (bg_subtractor, morph_processor, detector) triple
via :func:`modules.fst.vision.build_standard_processors`, feeds each frame to
every chamber's ``ForcedSwimTracker``, and derives the standard FST metrics
from ``build_summary()``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2

from .forced_swim import ForcedSwimTracker
from .models import FSTMetrics
from .roi_manager import FSTRoi
from .vision import begin_frame_cache, build_standard_processors


class FSTAnalyzer:
    """Owns one ForcedSwimTracker per ROI plus the shared vision processors."""

    def __init__(self, rois: List[FSTRoi], fps: float = 30.0,
                 params: Optional[Dict[str, Any]] = None,
                 video_path: str = "") -> None:
        self.rois = rois
        self.fps = float(fps or 30.0)
        params = params or {}
        self.video_path = video_path or ""

        # Tracker / threshold parameters (port of forced_swim_session._build_trackers).
        self.auto_threshold = bool(params.get("auto_threshold", True))
        self.immobility_threshold = params.get("immobility_threshold")
        self.immobility_high_threshold = params.get("immobility_high_threshold")
        self.threshold_sensitivity = float(params.get("threshold_sensitivity", 0.0) or 0.0)
        self.smoothing_window_s = float(params.get("smoothing_window_s", 0.5) or 0.5)
        self.min_immobility_duration_s = float(
            params.get("min_immobility_duration_s", 1.0) or 1.0)
        self.min_active_duration_s = float(params.get("min_active_duration_s", 0.3) or 0.3)
        self.gap_merge_s = float(params.get("gap_merge_s", 0.5) or 0.5)

        # Vision / processing parameters (port of build_standard_processors defaults).
        self.vision_config: Dict[str, Any] = {
            "bg_method": str(params.get("bg_method", "threshold") or "threshold"),
            "gray_threshold": float(params.get("gray_threshold", 127) or 127),
            "invert": bool(params.get("invert", False)),
            "erosion_iter": int(params.get("erosion_iter", 1) or 1),
            "dilation_iter": int(params.get("dilation_iter", 2) or 2),
            "min_area": float(params.get("min_area", 80) or 80),
            "max_area": float(params.get("max_area", 50000) or 50000),
        }
        self.bg_subtractor, self.morph_processor, self.detector = \
            build_standard_processors(self.video_path, self.vision_config)

        self.trackers: Dict[int, ForcedSwimTracker] = {}
        self._roi_names: Dict[int, str] = {}
        for roi in rois:
            rid = int(roi.roi_id)
            self._roi_names[rid] = str(roi.name or f"ROI {rid}")
            self.trackers[rid] = ForcedSwimTracker(
                roi_points=roi.points,
                fps=self.fps,
                roi_id=rid,
                roi_name=self._roi_names[rid],
                auto_threshold=self.auto_threshold,
                immobility_threshold=self.immobility_threshold,
                immobility_high_threshold=self.immobility_high_threshold,
                threshold_sensitivity=self.threshold_sensitivity,
                smoothing_window_s=self.smoothing_window_s,
                min_immobility_duration_s=self.min_immobility_duration_s,
                min_active_duration_s=self.min_active_duration_s,
                gap_merge_s=self.gap_merge_s,
            )

    # ---------------------------------------------------------------- frames

    def update(self, frame, current_time: float, frame_id: int,
               dt_s: Optional[float] = None, record: bool = True
               ) -> Tuple[Dict[int, ForcedSwimTracker], Dict[int, Dict[str, Any]]]:
        """Feed one frame to every chamber tracker.

        Returns ``(trackers, results)`` keyed by ``roi_id``; ``results[rid]`` is
        the tracker's per-frame dict (state / motion_score / contour / bbox /
        centroid) ready for :func:`modules.fst.forced_swim.draw_forced_swim_results`.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        begin_frame_cache(self.bg_subtractor, frame_id)
        results: Dict[int, Dict[str, Any]] = {}
        for roi in self.rois:
            rid = int(roi.roi_id)
            results[rid] = self.trackers[rid].update(
                frame,
                float(current_time),
                gray,
                self.bg_subtractor,
                self.morph_processor,
                self.detector,
                record=record,
                frame_index=frame_id,
                dt_s=dt_s,
            )
        return self.trackers, results

    def auto_configure(self, fallback_threshold: float = 0.08) -> None:
        """Auto-estimate immobility thresholds from the prepass samples."""
        for tracker in self.trackers.values():
            tracker.auto_configure_thresholds(fallback_threshold=fallback_threshold)
        for tracker in self.trackers.values():
            tracker.reset_runtime(clear_threshold=False)

    def finalize(self) -> None:
        for tracker in self.trackers.values():
            tracker.finalize_states()

    # -------------------------------------------------------------- results

    def frame_records(self) -> Dict[int, List[Dict[str, Any]]]:
        return {rid: list(t.frame_records) for rid, t in self.trackers.items()}

    def build_metrics(self) -> List[FSTMetrics]:
        metrics_list: List[FSTMetrics] = []
        for roi in self.rois:
            rid = int(roi.roi_id)
            s = self.trackers[rid].build_summary()
            metrics_list.append(FSTMetrics(
                roi_id=rid,
                roi_name=self._roi_names[rid],
                total_time_s=float(s.get("total_time_s", 0.0) or 0.0),
                total_frames=int(s.get("total_frames", 0) or 0),
                detected_frames=int(s.get("detected_frames", 0) or 0),
                detected_rate_percent=float(s.get("detected_rate_percent", 0.0) or 0.0),
                detected_time_s=float(s.get("detected_time_s", 0.0) or 0.0),
                immobility_time_s=float(s.get("immobility_time_s", 0.0) or 0.0),
                active_time_s=float(s.get("active_time_s", 0.0) or 0.0),
                uncertain_time_s=float(s.get("uncertain_time_s", 0.0) or 0.0),
                immobility_percent=float(s.get("immobility_percent", 0.0) or 0.0),
                active_percent=float(s.get("active_percent", 0.0) or 0.0),
                uncertain_percent=float(s.get("uncertain_percent", 0.0) or 0.0),
                immobility_percent_detected=float(
                    s.get("immobility_percent_detected", 0.0) or 0.0),
                immobility_bouts=int(s.get("immobility_bouts", 0) or 0),
                longest_immobility_bout_s=float(
                    s.get("longest_immobility_bout_s", 0.0) or 0.0),
                latency_to_immobility_s=(
                    float(s["latency_to_immobility_s"])
                    if s.get("latency_to_immobility_s") is not None else None),
                mean_motion_score=(
                    float(s["mean_motion_score"])
                    if s.get("mean_motion_score") is not None else None),
                max_motion_score=(
                    float(s["max_motion_score"])
                    if s.get("max_motion_score") is not None else None),
                immobility_threshold=float(s.get("immobility_threshold", 0.08) or 0.08),
                active_threshold=float(s.get("active_threshold", 0.108) or 0.108),
                auto_threshold=bool(s.get("auto_threshold", self.auto_threshold)),
                cylinder_diameter_cm=float(s.get("cylinder_diameter_cm", 10.0) or 10.0),
                cm_per_px=float(s.get("cm_per_px", 1.0) or 1.0),
            ))
        return metrics_list

    def build_time_bins(self, bin_seconds: float = 60.0) -> Dict[int, List[Dict[str, Any]]]:
        return {rid: t.build_time_bins(bin_seconds)
                for rid, t in self.trackers.items()}
