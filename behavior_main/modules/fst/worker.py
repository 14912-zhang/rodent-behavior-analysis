# -*- coding: utf-8 -*-
"""FST Module - Analysis Worker Thread.

Runs the MouseScope ``ForcedSwimTracker`` pipeline (via ``modules.fst.analyzer``)
over each video: background subtraction + optical-flow motion scoring per frame,
with an optional auto-threshold prepass. Ports the per-video loop of
``MouseScope/services/forced_swim_session.py``.
"""

import contextlib
import os
import sys

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from typing import Dict, List, Optional, Tuple

from .analyzer import FSTAnalyzer
from .forced_swim import draw_forced_swim_results
from .models import FSTFrameData, FSTVideoResult
from .roi_manager import FSTRoiManager


@contextlib.contextmanager
def _suppress_cv2_stderr():
    """Silence C-level stderr to avoid ffmpeg decoding warnings from OpenCV."""
    sys.stderr.flush()
    old_fd = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(old_fd, 2)
        os.close(old_fd)


class FSTAnalysisThread(QThread):
    progress = pyqtSignal(int, str)
    video_finished = pyqtSignal(object, str)
    all_finished = pyqtSignal()
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    preview_frame = pyqtSignal(np.ndarray, str, int)

    def __init__(self, video_paths: List[str],
                 roi_data_by_video: dict, params: dict,
                 time_range: Optional[Tuple[float, float]] = None,
                 preview_interval: int = 30,
                 parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.roi_data_by_video = roi_data_by_video or {}
        self.params = params or {}
        self.time_range = time_range
        self.preview_interval = preview_interval
        self._is_running = True
        self._is_paused = False
        self.results: Dict[str, FSTVideoResult] = {}

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False

    def stop(self):
        self._is_running = False

    # ------------------------------------------------------------------ run

    def run(self):
        total = len(self.video_paths)
        try:
            for vidx, video_path in enumerate(self.video_paths):
                if not self._is_running:
                    break
                self._process_video(vidx, total, video_path)
        except Exception as exc:
            import traceback
            self.log.emit(f"Error: {str(exc)}")
            self.log.emit(traceback.format_exc())
            self.error.emit(str(exc))
        if self._is_running:
            self.all_finished.emit()
            self.log.emit(f"All videos completed! Total: {len(self.results)}")

    # ------------------------------------------------------------ per video

    def _open_video(self, video_path):
        with _suppress_cv2_stderr():
            cap = cv2.VideoCapture(video_path)
        return cap

    def _window_frames(self, cap, start_frame: int, end_frame: int):
        """Set the capture to ``start_frame`` and yield (frame, frame_no) in
        ``[start_frame, end_frame]`` in order, honouring pause/stop."""
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_no = start_frame
        while self._is_running:
            while self._is_paused and self._is_running:
                self.msleep(50)
            with _suppress_cv2_stderr():
                ret, frame = cap.read()
            if not ret:
                break
            yield frame, frame_no
            frame_no += 1
            if frame_no > end_frame:
                break

    def _process_video(self, vidx: int, total: int, video_path: str):
        name = os.path.basename(video_path)
        self.log.emit(f"[{vidx + 1}/{total}] Processing: {name}")
        cap = self._open_video(video_path)
        if not cap.isOpened():
            self.log.emit(f"Warning: Cannot open video: {video_path}")
            return
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = 0

        start_frame = 0
        end_frame = max(total_frames - 1, 0)
        if self.time_range is not None:
            start_sec, end_sec = self.time_range
            start_frame = int(start_sec * fps)
            end_frame = min(int(end_sec * fps), max(total_frames - 1, 0))
        if end_frame < start_frame:
            end_frame = start_frame

        roi_data = self.roi_data_by_video.get(video_path, {})
        roi_manager = FSTRoiManager.from_dict(roi_data)
        if not roi_manager.is_calibrated or not roi_manager.rois:
            cap.release()
            self.log.emit(f"Warning: No ROIs configured for video: {name}")
            return

        analyzer = FSTAnalyzer(roi_manager.rois, fps=fps,
                               params=self.params, video_path=video_path)
        window_size = max(end_frame - start_frame + 1, 1)

        # Auto-threshold prepass (port of forced_swim_session): feed every
        # window frame once (record=False) to collect motion-score samples.
        needs_auto = analyzer.auto_threshold and any(
            t.immobility_threshold is None
            for t in analyzer.trackers.values())
        if needs_auto:
            self.log.emit("Estimating FST immobility thresholds…")
            prev = None
            for frame, frame_no in self._window_frames(cap, start_frame, end_frame):
                if not self._is_running:
                    break
                current_time = frame_no / fps
                dt = (current_time - prev) if prev is not None else 1.0 / fps
                analyzer.update(frame, current_time, frame_no, dt_s=dt, record=False)
                prev = current_time
            analyzer.auto_configure()
            self.log.emit("FST immobility thresholds estimated.")
            cap.release()
            cap = self._open_video(video_path)
        if not self._is_running:
            cap.release()
            return

        # Main pass: score + record every window frame.
        processed = 0
        prev = None
        for frame, frame_no in self._window_frames(cap, start_frame, end_frame):
            if not self._is_running:
                break
            current_time = frame_no / fps
            dt = (current_time - prev) if prev is not None else 1.0 / fps
            trackers, results = analyzer.update(
                frame, current_time, frame_no, dt_s=dt, record=True)
            prev = current_time
            processed += 1
            if processed % self.preview_interval == 0:
                display = draw_forced_swim_results(
                    frame, [(trackers[rid], results[rid]) for rid in results])
                self.preview_frame.emit(display, name, frame_no)
            if processed % 30 == 0:
                video_progress = processed / max(window_size, 1)
                overall = int(((vidx + video_progress) / max(total, 1)) * 100)
                self.progress.emit(overall, name)
        cap.release()
        if not self._is_running:
            return

        analyzer.finalize()
        metrics = analyzer.build_metrics()
        frame_data: List[FSTFrameData] = []
        for rid, records in analyzer.frame_records().items():
            for row in records:
                if not row.get("in_stats_window", True):
                    continue
                frame_data.append(self._to_frame_data(row, rid))
        frame_data.sort(key=lambda fd: (fd.frame, fd.roi_id))
        result = FSTVideoResult(
            video_path=video_path,
            video_name=name,
            fps=fps,
            frame_data=frame_data,
            roi_metrics=metrics,
            roi_configs=[r.to_dict() for r in roi_manager.rois],
        )
        self.results[video_path] = result
        self.video_finished.emit(result, video_path)
        self.log.emit(
            f"Done: {name} - {len(frame_data)} rows, {len(metrics)} ROI(s), "
            f"{processed} frames analyzed"
        )

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _to_frame_data(row: dict, roi_id: int) -> FSTFrameData:
        return FSTFrameData(
            frame=int(row.get("frame", 0) or 0),
            time_sec=float(row.get("time_s", 0.0) or 0.0),
            roi_id=int(roi_id),
            roi_name=str(row.get("roi_name", "") or ""),
            detected=bool(row.get("detected", False)),
            state=str(row.get("state", "uncertain") or "uncertain"),
            motion_score=(
                float(row["motion_score"]) if row.get("motion_score") is not None else None),
            smoothed_motion_score=(
                float(row["smoothed_motion_score"])
                if row.get("smoothed_motion_score") is not None else None),
            threshold_low=float(row.get("threshold_low", 0.08) or 0.08),
            threshold_high=float(row.get("threshold_high", 0.108) or 0.108),
            centroid_x=(
                float(row["centroid_x"]) if row.get("centroid_x") is not None else None),
            centroid_y=(
                float(row["centroid_y"]) if row.get("centroid_y") is not None else None),
            speed_cm_s=float(row.get("speed_cm_s", 0.0) or 0.0),
            flow_p90_cm_s=float(row.get("flow_p90_cm_s", 0.0) or 0.0),
            area_px=(float(row["area_px"]) if row.get("area_px") is not None else None),
            in_stats_window=bool(row.get("in_stats_window", True)),
        )
