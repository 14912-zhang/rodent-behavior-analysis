# -*- coding: utf-8 -*-
"""TST analyzer: drives the frozen legacy + LIS trackers per ROI.

The heavy detection logic lives in ``tst_legacy.py`` / ``tst_lis.py`` (ported
unchanged). This module is the adapter that:

- builds one ``TSTLegacyMouseTracker`` and one ``TSTLISFeatureTracker`` per ROI,
  wired to the shared background-subtraction processors (``segmentation.py``)
  through the ``bg_subtractor`` / ``morphology_processor`` / ``detector`` interface;
- forwards each frame to every tracker and flattens their outputs into the
  per-frame log rows that ``apply_tst_lis_labels`` consumes;
- assembles per-ROI :class:`TSTMetrics` from the final LIS labels + the legacy
  summary (swing, episodes, latency).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..runs import split_runs
from .models import TSTMetrics
from .roi_manager import TSTRoi
from .segmentation import begin_frame_cache, build_tst_processors
from .tst_legacy import TSTLegacyMouseTracker, TSTLegacyOpticalFlowAnalyzer
from .tst_lis import TSTLISConfig, TSTLISFeatureTracker

_LIS_FEATURE_KEYS = (
    "global_motion_norm",
    "residual_motion",
    "core_motion",
    "peripheral_motion",
    "peripheral_core_ratio",
    "shape_change",
    "highfreq_motion",
    "periodicity",
    "area_ratio",
    "body_length",
    "bbox_w",
    "bbox_h",
    "aspect_ratio",
    "solidity",
    "extent",
)


def filter_min_duration(logs: List[Dict[str, Any]], fps: float,
                        min_immobile_s: float = 0.0,
                        min_struggle_s: float = 0.0) -> Dict[int, Dict[str, Any]]:
    """Post-pass AFTER ``apply_tst_lis_labels``, BEFORE ``build_metrics``.

    Applies the user-adjustable minimum-duration thresholds to the FINAL
    per-frame labels so only episodes sustained for at least the configured
    number of seconds count:

    - ``min_immobile_s``: a short immobile run (gap) flanked by struggling is
      absorbed into the surrounding struggle (gap-fill). A lone all-immobile
      timeline has no struggling neighbor and is left unchanged.
    - ``min_struggle_s``: a struggling run shorter than the threshold is
      flipped to immobile, including at the start/end of the session (a brief
      struggle flicker is noise, not a bout).

    Phase A (gap-fill) runs before Phase B (flip) to avoid contradictions: a
    short struggling run sandwiched between short immobile runs gets merged
    into a single long struggling run before Phase B re-measures it.

    Mutates ONLY ``row["is_struggling"]``; every other field (legacy labels,
    LIS features, timestamps) is preserved. Returns per-ROI episode/latency
    overrides (``{roi_id: {...}}``) recomputed from the filtered labels so the
    episode counts stay consistent with the filtered times; returns ``{}`` when
    both thresholds are ``<= 0`` (disabled - legacy episode values are kept).
    """
    fps = float(fps or 30.0)
    if min_immobile_s <= 0 and min_struggle_s <= 0:
        return {}
    overrides: Dict[int, Dict[str, Any]] = {}
    roi_ids = sorted({int(r.get("roi_id", -1)) for r in logs})
    for roi_id in roi_ids:
        rows = sorted(
            (r for r in logs if int(r.get("roi_id", -1)) == roi_id),
            key=lambda r: (float(r.get("time", 0.0) or 0.0), int(r.get("frame", 0) or 0)),
        )
        if not rows:
            continue
        # Phase A - gap-fill short immobile runs that have a struggling neighbor.
        if min_immobile_s > 0:
            runs = split_runs(rows, fps, value_key="is_struggling")
            for i, run in enumerate(runs):
                if run["value"] or run["duration_s"] >= min_immobile_s:
                    continue
                prev_struggling = i > 0 and runs[i - 1]["value"]
                next_struggling = i < len(runs) - 1 and runs[i + 1]["value"]
                if prev_struggling or next_struggling:
                    for row in run["rows"]:
                        row["is_struggling"] = True
        # Phase B - suppress short struggling runs (re-split after Phase A).
        if min_struggle_s > 0:
            runs = split_runs(rows, fps, value_key="is_struggling")
            for run in runs:
                if run["value"] and run["duration_s"] < min_struggle_s:
                    for row in run["rows"]:
                        row["is_struggling"] = False
        # Recompute episodes / latency from the filtered labels.
        runs = split_runs(rows, fps, value_key="is_struggling")
        overrides[roi_id] = _derive_episode_metrics(rows, runs, fps)
    return overrides


def _derive_episode_metrics(rows: List[Dict[str, Any]],
                            runs: List[Dict[str, Any]],
                            fps: float) -> Dict[str, Any]:
    """Transition-based per-ROI episode summary from a filtered label series.

    Mirrors the frozen legacy tracker's ``_update_immobility_stats`` so that
    episode values are bit-identical to the current output when the duration
    filter is disabled: the first detected frame never starts an episode,
    episodes increment only on a state transition between detected runs, and a
    run boundary caused by a time gap (undetected frames) does not increment.
    Latency is the elapsed seconds from the first detected row to the first
    transition into immobility (None if the session never transitions into
    immobility after a non-immobile state).
    """
    total_time = len(rows) / fps
    first_time = float(rows[0].get("time", 0.0) or 0.0)
    immobility_episodes = 0
    struggling_episodes = 0
    latency: Optional[float] = None
    prev_value: Optional[bool] = None
    for run in runs:
        value = bool(run["value"])
        if prev_value is not None and prev_value != value:
            if value:
                struggling_episodes += 1
            else:
                immobility_episodes += 1
                if latency is None:
                    latency = run["start_time"] - first_time
        prev_value = value
    minutes = max(total_time / 60.0, 1.0 / 60.0)
    return {
        "immobility_episodes": immobility_episodes,
        "struggling_episodes": struggling_episodes,
        "immobility_frequency_per_min": immobility_episodes / minutes,
        "struggling_frequency_per_min": struggling_episodes / minutes,
        "latency_to_immobility_seconds": latency,
    }


class TSTAnalyzer:
    """Owns the per-ROI trackers for one video and accumulates the frame log."""

    def __init__(
        self,
        rois: List[TSTRoi],
        fps: float = 30.0,
        pixel_to_mm: float = 1.0,
        seg_config: Optional[Dict[str, Any]] = None,
        behavior_thresholds: Optional[Dict[str, float]] = None,
        lis_config: Optional[TSTLISConfig] = None,
    ) -> None:
        self.rois = rois
        self.fps = float(fps or 30.0)
        self.pixel_to_mm = float(pixel_to_mm or 1.0)
        behavior_thresholds = behavior_thresholds or {}
        # User-adjustable minimum-duration thresholds (seconds) for immobile /
        # struggling episodes; stamped into TSTMetrics for traceability. The
        # actual filtering happens in filter_min_duration (worker post-pass).
        self._immobility_min_s = float(behavior_thresholds.get("immobility_min_s", 0.0) or 0.0)
        self._struggling_min_s = float(behavior_thresholds.get("struggling_min_s", 0.0) or 0.0)
        # Per-ROI background subtractor (each ROI may have its own tuned gray
        # threshold); morphology + detector are shared (global params).
        self._morph, self._detector = None, None
        self._bg_subtractors: Dict[int, Any] = {}
        self.legacy_trackers: Dict[int, TSTLegacyMouseTracker] = {}
        self.lis_trackers: Dict[int, TSTLISFeatureTracker] = {}
        self._roi_names: Dict[int, str] = {}
        for roi in rois:
            rid = int(roi.roi_id)
            name = str(roi.name or f"ROI {rid}")
            self._roi_names[rid] = name
            threshold = roi.gray_threshold if roi.gray_threshold is not None else seg_config.get("gray_threshold", 127) if seg_config else 127
            bg_subtractor, morph, detector = build_tst_processors(seg_config, gray_threshold=threshold)
            self._bg_subtractors[rid] = bg_subtractor
            self._morph, self._detector = morph, detector
            polygon = np.asarray(roi.points, dtype=np.int32)
            flow_analyzer = TSTLegacyOpticalFlowAnalyzer(fps=self.fps, pixel_to_mm=self.pixel_to_mm)
            self.legacy_trackers[rid] = TSTLegacyMouseTracker(
                roi_polygon=polygon,
                roi_id=rid,
                bg_subtractor=bg_subtractor,
                morphology_processor=morph,
                detector=detector,
                flow_analyzer=flow_analyzer,
                fps=self.fps,
                pixel_to_mm=self.pixel_to_mm,
                roi_name=name,
                time_config=None,
                flow_thr_hi=float(behavior_thresholds.get("flow_thr_hi", 50.0)),
                flow_thr_lo=float(behavior_thresholds.get("flow_thr_lo", 35.0)),
                speed_std_thr_hi=float(behavior_thresholds.get("speed_std_thr_hi", 40.0)),
                speed_std_thr_lo=float(behavior_thresholds.get("speed_std_thr_lo", 20.0)),
            )
            self.lis_trackers[rid] = TSTLISFeatureTracker(
                roi_polygon=polygon,
                roi_id=rid,
                bg_subtractor=bg_subtractor,
                morphology_processor=morph,
                detector=detector,
                fps=self.fps,
                pixel_to_mm=self.pixel_to_mm,
                roi_name=name,
                time_config=None,
                config=lis_config,
            )

    def begin_frame(self, frame_token: Any) -> None:
        """Mark a new frame so each bg-subtraction frame cache can dedup ROIs."""
        for bg_subtractor in self._bg_subtractors.values():
            begin_frame_cache(bg_subtractor, frame_token)

    def update(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        current_time: float,
        dt_s: float,
        frame_id: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Feed one frame to every ROI tracker.

        Returns ``(rows, states)``:
        - ``rows`` - per-frame log dicts (only for detected frames), flattened
          into the schema ``apply_tst_lis_labels`` expects;
        - ``states`` - lightweight per-ROI live state for preview drawing.
        """
        rows: List[Dict[str, Any]] = []
        states: List[Dict[str, Any]] = []
        for roi in self.rois:
            rid = int(roi.roi_id)
            legacy = self.legacy_trackers[rid].update(
                frame, current_time=current_time, gray=gray, dt_s=dt_s,
            )
            lis = self.lis_trackers[rid].update(
                frame, current_time=current_time, gray=gray, dt_s=dt_s,
            )
            detected = bool(legacy.get("detected", False)) or bool(lis.get("detected", False))
            centroid = legacy.get("centroid") or lis.get("centroid")
            contour = legacy.get("contour")
            if contour is None:
                contour = lis.get("contour")
            states.append({
                "roi_id": rid,
                "roi_name": self._roi_names[rid],
                "detected": detected,
                "centroid": centroid,
                "contour": contour,
                "is_struggling": bool(legacy.get("is_struggling", False)),
                "is_swinging": bool(legacy.get("is_swinging", False)),
            })
            if detected:
                rows.append(self._make_log_row(frame_id, current_time, dt_s, legacy, lis))
        return rows, states

    def _make_log_row(
        self,
        frame_id: int,
        current_time: float,
        dt_s: float,
        legacy: Dict[str, Any],
        lis: Dict[str, Any],
    ) -> Dict[str, Any]:
        lis_features = lis.get("tst_lis") or {}
        swing_state = legacy.get("swing_state") or {}
        legacy_flow = legacy.get("flow") or {}
        row: Dict[str, Any] = {
            "frame": int(frame_id),
            "time": round(float(current_time), 3),
            "roi_id": int(lis.get("roi_id", legacy.get("roi_id", 0))),
            "roi_name": str(lis.get("roi_name", legacy.get("roi_name", ""))),
            "detected": True,
            "is_struggling": bool(legacy.get("is_struggling", False)),
            "legacy_is_struggling": bool(legacy.get("is_struggling", False)),
            "is_swinging": bool(legacy.get("is_swinging", False)),
            "behavior_algorithm": "tst_lis",
            "is_in_stats_window": bool(lis.get("is_in_stats_window", True)),
            "dt_s": round(float(lis.get("dt_s", dt_s) or dt_s), 6),
            "speed_mm_s": round(float(lis.get("speed", 0.0) or 0.0), 2),
            "decision_flow_p90_mm_s": round(float(lis.get("flow_p90", 0.0) or 0.0), 2),
            "speed_std_mm_s": round(float(lis.get("speed_std", 0.0) or 0.0), 2),
            "flow_p90_mm_s": round(float(legacy_flow.get("flow_p90_mm_s", lis.get("flow_p90", 0.0)) or 0.0), 2),
            "flow_entropy": round(float(lis.get("flow_entropy", 1.0) or 1.0), 3),
            "coherence": round(float(lis.get("coherence", 0.0) or 0.0), 3),
            "flow_over_speed": round(float(lis.get("flow_over_speed", 0.0) or 0.0), 3),
            "flow_over_speed_std": round(float(lis.get("flow_over_speed_std", 0.0) or 0.0), 3),
            "acf_peak": round(float(lis.get("acf_peak", 0.0) or 0.0), 3),
            "swing_score": round(float(swing_state.get("swing_score", 0.0) or 0.0), 3),
            "struggle_score": round(float(swing_state.get("struggle_score", 0.0) or 0.0), 3),
            "swing_margin": round(float(swing_state.get("swing_margin", 0.0) or 0.0), 3),
        }
        for key in _LIS_FEATURE_KEYS:
            row[f"lis_{key}"] = round(float(lis_features.get(key, 0.0) or 0.0), 6)
        row["lis_segmentation_bad"] = bool(lis_features.get("segmentation_bad", False))
        row["lis_climbing_suspected"] = bool(lis_features.get("climbing_suspected", False))
        row["lis_available"] = bool(lis_features.get("tst_lis_available", False))
        return row

    def build_metrics(
        self,
        logs: List[Dict[str, Any]],
        thresholds_by_roi: Dict[int, Dict[str, Any]],
        fps: Optional[float] = None,
        duration_overrides: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> List[TSTMetrics]:
        """Per-ROI summary: immobility/struggling from the FINAL LIS labels in
        ``logs`` (post ``apply_tst_lis_labels``), swing/episodes/latency from the
        frozen legacy summary.

        ``duration_overrides`` (from :func:`filter_min_duration`) replaces the
        episode/frequency/latency values with ones recomputed from the
        min-duration-filtered labels, keeping episodes consistent with the
        filtered times. When absent, the legacy episode values are used.
        """
        fps = float(fps or self.fps)
        metrics_list: List[TSTMetrics] = []
        for roi in self.rois:
            rid = int(roi.roi_id)
            legacy_summary = self.legacy_trackers[rid].get_immobility_summary(fps)
            ov = (duration_overrides or {}).get(rid)
            if ov:
                immobility_episodes = int(ov.get("immobility_episodes", 0) or 0)
                struggling_episodes = int(ov.get("struggling_episodes", 0) or 0)
                immobility_frequency_per_min = float(ov.get("immobility_frequency_per_min", 0.0) or 0.0)
                struggling_frequency_per_min = float(ov.get("struggling_frequency_per_min", 0.0) or 0.0)
                latency_to_immobility_seconds = ov.get("latency_to_immobility_seconds")
            else:
                immobility_episodes = int(legacy_summary.get("immobility_episodes", 0) or 0)
                struggling_episodes = int(legacy_summary.get("struggling_episodes", 0) or 0)
                immobility_frequency_per_min = float(legacy_summary.get("immobility_frequency_per_min", 0.0) or 0.0)
                struggling_frequency_per_min = float(legacy_summary.get("struggling_frequency_per_min", 0.0) or 0.0)
                latency_to_immobility_seconds = legacy_summary.get("latency_to_immobility_seconds")
            roi_rows = [
                r for r in logs
                if int(r.get("roi_id", -1)) == rid
                and bool(r.get("is_in_stats_window", True))
            ]
            detected_frames = len(roi_rows)
            struggling_frames = sum(1 for r in roi_rows if bool(r.get("is_struggling", False)))
            swing_frames = sum(1 for r in roi_rows if bool(r.get("is_swinging", False)))
            total_frames = int(legacy_summary.get("total_frames", detected_frames) or detected_frames)
            total_time = float(legacy_summary.get("total_time_seconds", 0.0) or 0.0)
            if total_time <= 0:
                total_time = sum(max(float(r.get("dt_s", 0.0) or 0.0), 0.0) for r in roi_rows)
            frame_duration = total_time / max(float(total_frames), 1.0)
            uncertain_frames = max(total_frames - detected_frames, 0)
            immobility_frames = max(detected_frames - struggling_frames, 0)
            metrics = TSTMetrics(
                roi_id=rid,
                roi_name=self._roi_names.get(rid, f"ROI {rid}"),
                total_time=total_time,
                detected_time=detected_frames * frame_duration,
                uncertain_time=uncertain_frames * frame_duration,
                immobility_time=immobility_frames * frame_duration,
                struggling_time=struggling_frames * frame_duration,
                immobility_percent=(immobility_frames / max(total_frames, 1)) * 100,
                struggling_percent=(struggling_frames / max(total_frames, 1)) * 100,
                detected_rate_percent=(detected_frames / max(total_frames, 1)) * 100,
                uncertain_percent=(uncertain_frames / max(total_frames, 1)) * 100,
                immobility_episodes=immobility_episodes,
                struggling_episodes=struggling_episodes,
                immobility_frequency_per_min=immobility_frequency_per_min,
                struggling_frequency_per_min=struggling_frequency_per_min,
                latency_to_immobility_seconds=latency_to_immobility_seconds,
                immobility_min_s=self._immobility_min_s,
                struggling_min_s=self._struggling_min_s,
                swing_frames=swing_frames,
                swing_percent=(swing_frames / max(total_frames, 1)) * 100,
                detected_frames=detected_frames,
                undetected_frames=uncertain_frames,
                total_frames=total_frames,
                flow_thr_hi=float(legacy_summary.get("flow_thr_hi", 0.0) or 0.0),
                flow_thr_lo=float(legacy_summary.get("flow_thr_lo", 0.0) or 0.0),
                speed_std_thr_hi=float(legacy_summary.get("speed_std_thr_hi", 0.0) or 0.0),
                speed_std_thr_lo=float(legacy_summary.get("speed_std_thr_lo", 0.0) or 0.0),
            )
            metrics_list.append(metrics)
        return metrics_list

    def get_positions(self) -> Dict[int, List[Tuple[float, float]]]:
        """ROI id -> centroid trajectory (full-frame coordinates)."""
        return {
            rid: [tuple(float(v) for v in pt) for pt in tracker.trajectory]
            for rid, tracker in self.legacy_trackers.items()
        }
