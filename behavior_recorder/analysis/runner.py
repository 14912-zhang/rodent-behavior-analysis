# -*- coding: utf-8 -*-
"""ParadigmRunner: build a paradigm's analysis thread and accumulate results.

The runner owns one analysis run (a list of videos under one paradigm). It
constructs the worker via the spec's factory, exposes the worker's results
keyed by video path, and produces the artifacts the AnalyzeTab needs for the
data table and Excel export (summary rows + per-video trajectory frames).
"""

from __future__ import annotations

from typing import List, Optional

from .registry import ParadigmSpec


class ParadigmRunner:
    """Wraps a paradigm analysis thread and its accumulated results."""

    def __init__(self, spec: ParadigmSpec, video_paths: List[str],
                 model_path: str, roi_payload,
                 confidence: Optional[float] = None,
                 time_range=None, preview_interval: int = 30,
                 parent=None) -> None:
        self.spec = spec
        self.video_paths = list(video_paths)
        self.model_path = model_path
        self.roi_payload = roi_payload
        self.confidence = confidence if confidence is not None \
            else spec.default_confidence
        self.time_range = time_range
        self.preview_interval = preview_interval

        self.worker = spec.build_worker(
            self.video_paths, model_path, roi_payload,
            confidence=self.confidence, time_range=time_range,
            preview_interval=preview_interval, parent=parent)
        # The worker fills this dict as videos complete; keyed by video path.
        self.results = self.worker.results

    # -- control -----------------------------------------------------------

    def start(self) -> None:
        self.worker.start()

    def stop(self) -> None:
        self.worker.stop()

    def is_running(self) -> bool:
        return self.worker.isRunning()

    def wait(self, timeout: int = 5000) -> None:
        self.worker.wait(timeout)

    # -- results -----------------------------------------------------------

    def completed_results(self) -> list:
        """Results with status 'completed', in video order."""
        by_path = {r.video_path: r for r in self.results.values()}
        out = []
        for path in self.video_paths:
            r = by_path.get(path)
            if r is not None and getattr(r, "status", "") == "completed":
                out.append(r)
        return out

    def summary_rows(self) -> List[dict]:
        """One dict per completed video for the Excel Summary sheet."""
        return [self.spec.summary_row(r) for r in self.completed_results()]

    def trajectory_frames(self) -> dict:
        """{video_name: DataFrame} for the per-video Excel trajectory sheets."""
        frames = {}
        for r in self.completed_results():
            try:
                df = self.spec.trajectory_df(r)
                if df is not None and not df.empty:
                    frames[r.video_name] = df
            except Exception:
                pass
        return frames

    def positions_for(self, video_path: str):
        """[(x, y)] trajectory positions for ``video_path`` (or [])."""
        r = self.results.get(video_path)
        if r is None:
            return []
        try:
            return self.spec.positions_of(r) or []
        except Exception:
            return []

    def speeds_for(self, video_path: str) -> List[float]:
        r = self.results.get(video_path)
        if r is None:
            return []
        try:
            return self.spec.speeds_of(r) or []
        except Exception:
            return []

    def zones_for(self, video_path: str, frame_shape) -> list:
        """Zone dicts for matplotlib overlays on ``video_path``."""
        try:
            return self.spec.display_zones(
                self.roi_payload, video_path, self.video_paths, frame_shape) or []
        except Exception:
            return []
