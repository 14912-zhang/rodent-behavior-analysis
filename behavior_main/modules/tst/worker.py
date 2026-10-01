# -*- coding: utf-8 -*-
"""TST Module - Analysis Worker Thread.

Runs the frozen legacy + LIS trackers over each video with background-subtraction
mouse segmentation (``segmentation.py``). One pass over frames (flow needs every
frame), then ``apply_tst_lis_labels`` assigns the final LIS labels and per-ROI
summary metrics are assembled.
"""

import contextlib
import os
import sys

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from typing import Dict, List, Optional, Tuple

from .analyzer import TSTAnalyzer, filter_min_duration
from .models import TSTFrameData, TSTVideoResult
from .roi_manager import TSTRoiManager
from .tst_lis import apply_tst_lis_labels


@contextlib.contextmanager
def _suppress_cv2_stderr():
    """Suppress C-level stderr to silence ffmpeg decoding warnings
    emitted by OpenCV's video backend during VideoCapture open / seek / read."""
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


class TSTAnalysisThread(QThread):
    progress = pyqtSignal(int, str)
    video_finished = pyqtSignal(object, str)
    all_finished = pyqtSignal()
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    preview_frame = pyqtSignal(np.ndarray, str, int)

    def __init__(self, video_paths: List[str],
                 roi_data_by_video: dict, seg_config: dict,
                 behavior_thresholds: dict,
                 time_range: Optional[Tuple[float, float]] = None,
                 preview_interval: int = 30,
                 parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.roi_data_by_video = roi_data_by_video or {}
        self.seg_config = seg_config or {}
        self.behavior_thresholds = behavior_thresholds or {}
        self.time_range = time_range
        self.preview_interval = preview_interval
        self._is_running = True
        self._is_paused = False
        self.results: Dict[str, TSTVideoResult] = {}

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False

    def stop(self):
        self._is_running = False

    # ------------------------------------------------------------------ run

    def run(self):
        try:
            from .gpu_backend import init_gpu
            init_gpu()
        except Exception:
            pass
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

    def _process_video(self, vidx: int, total: int, video_path: str):
        name = os.path.basename(video_path)
        self.log.emit(f"[{vidx + 1}/{total}] Processing: {name}")
        with _suppress_cv2_stderr():
            cap = cv2.VideoCapture(video_path)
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
            if start_frame > 0:
                with _suppress_cv2_stderr():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        if end_frame < start_frame:
            end_frame = start_frame
        frames_to_process = end_frame - start_frame + 1

        roi_data = self.roi_data_by_video.get(video_path, {})
        roi_manager = TSTRoiManager.from_dict(roi_data)
        if not roi_manager.is_calibrated or not roi_manager.rois:
            cap.release()
            self.log.emit(f"Warning: No ROIs configured for video: {name}")
            return

        analyzer = TSTAnalyzer(
            roi_manager.rois,
            fps=fps,
            pixel_to_mm=roi_manager.pixel_to_mm,
            seg_config=self.seg_config,
            behavior_thresholds=self.behavior_thresholds,
        )
        logs: List[dict] = []
        processed = 0
        while self._is_running:
            while self._is_paused and self._is_running:
                self.msleep(50)
            with _suppress_cv2_stderr():
                ret, frame = cap.read()
            if not ret:
                break
            try:
                current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            except Exception:
                current_frame = start_frame + processed
            if current_frame > end_frame:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            analyzer.begin_frame(current_frame)
            current_time = current_frame / fps
            dt_s = 1.0 / fps
            rows, states = analyzer.update(frame, gray, current_time, dt_s, current_frame)
            logs.extend(rows)
            processed += 1

            if processed % self.preview_interval == 0:
                display = roi_manager.draw_on_frame(frame)
                self._draw_states(display, states)
                self.preview_frame.emit(display, name, current_frame)
            if processed % 30 == 0:
                video_progress = processed / max(frames_to_process, 1)
                overall = int(((vidx + video_progress) / max(total, 1)) * 100)
                self.progress.emit(overall, name)
        cap.release()
        if not self._is_running:
            return

        self.log.emit(f"[{vidx + 1}/{total}] Post-processing LIS labels: {name}")
        thresholds_by_roi: Dict[int, dict] = {}
        if logs:
            try:
                thresholds_by_roi = apply_tst_lis_labels(logs, fps=fps)
            except Exception as exc:
                import traceback
                self.log.emit(f"Warning: LIS labeling failed: {exc}")
                self.log.emit(traceback.format_exc())
        # User-adjustable minimum-duration thresholds: filter the FINAL labels
        # (episodes must sustain >= N seconds to count) and recompute the
        # episode/latency metrics from the filtered labels so episodes stay
        # consistent with the filtered times. Disabled when both mins are 0.
        duration_overrides: Dict[int, dict] = {}
        if logs:
            try:
                duration_overrides = filter_min_duration(
                    logs, fps=fps,
                    min_immobile_s=float(self.behavior_thresholds.get("immobility_min_s", 0.0) or 0.0),
                    min_struggle_s=float(self.behavior_thresholds.get("struggling_min_s", 0.0) or 0.0),
                )
            except Exception as exc:
                import traceback
                self.log.emit(f"Warning: min-duration filtering failed: {exc}")
                self.log.emit(traceback.format_exc())
        metrics = analyzer.build_metrics(logs, thresholds_by_roi, fps=fps,
                                         duration_overrides=duration_overrides)
        frame_data = [self._to_frame_data(row) for row in logs]
        result = TSTVideoResult(
            video_path=video_path,
            video_name=name,
            frame_data=frame_data,
            roi_metrics=metrics,
            positions=analyzer.get_positions(),
            roi_configs=[
                {"roi_id": r.roi_id, "name": r.name, "points": r.points}
                for r in roi_manager.rois
            ],
        )
        self.results[video_path] = result
        self.video_finished.emit(result, video_path)
        self.log.emit(
            f"Done: {name} - {len(frame_data)} detected rows, "
            f"{len(metrics)} ROI(s), {processed} frames analyzed"
        )

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _draw_states(frame: np.ndarray, states: List[dict]) -> None:
        """Draw live per-ROI state (legacy labels) on the preview frame."""
        for st in states:
            centroid = st.get("centroid")
            if not centroid:
                continue
            cx, cy = int(float(centroid[0])), int(float(centroid[1]))
            struggling = bool(st.get("is_struggling", False))
            swinging = bool(st.get("is_swinging", False))
            if swinging:
                color = (0, 165, 255)  # orange
                label = "Swing"
            elif struggling:
                color = (0, 0, 255)  # red
                label = "Struggling"
            else:
                color = (0, 255, 0)  # green
                label = "Immobile"
            contour = st.get("contour")
            if contour is not None:
                try:
                    cv2.drawContours(frame, [np.asarray(contour, dtype=np.int32)], -1, color, 1)
                except Exception:
                    pass
            cv2.circle(frame, (cx, cy), 5, color, -1)
            text = f"{st.get('roi_name', '')}: {label}"
            cv2.putText(frame, text, (cx + 8, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    @staticmethod
    def _to_frame_data(row: dict) -> TSTFrameData:
        return TSTFrameData(
            frame=int(row.get("frame", 0)),
            time_sec=float(row.get("time", 0.0) or 0.0),
            roi_id=int(row.get("roi_id", 0)),
            roi_name=str(row.get("roi_name", "")),
            detected=bool(row.get("detected", True)),
            is_struggling=bool(row.get("is_struggling", False)),
            legacy_is_struggling=bool(row.get("legacy_is_struggling", False)),
            is_swinging=bool(row.get("is_swinging", False)),
            flow_p90_mm_s=float(row.get("flow_p90_mm_s", 0.0) or 0.0),
            flow_entropy=float(row.get("flow_entropy", 1.0) or 1.0),
            coherence=float(row.get("coherence", 0.0) or 0.0),
            speed_mm_s=float(row.get("speed_mm_s", 0.0) or 0.0),
            speed_std_mm_s=float(row.get("speed_std_mm_s", 0.0) or 0.0),
            swing_score=float(row.get("swing_score", 0.0) or 0.0),
            struggle_score=float(row.get("struggle_score", 0.0) or 0.0),
            swing_margin=float(row.get("swing_margin", 0.0) or 0.0),
            acf_peak=float(row.get("acf_peak", 0.0) or 0.0),
            lis_reason=str(row.get("lis_reason", "state_persistence") or "state_persistence"),
            lis_confidence=str(row.get("lis_confidence", "medium") or "medium"),
            residual_motion=float(row.get("lis_residual_motion", 0.0) or 0.0),
            peripheral_motion=float(row.get("lis_peripheral_motion", 0.0) or 0.0),
            highfreq_motion=float(row.get("lis_highfreq_motion", 0.0) or 0.0),
            shape_change=float(row.get("lis_shape_change", 0.0) or 0.0),
            periodicity=float(row.get("lis_periodicity", 0.0) or 0.0),
            global_motion_norm=float(row.get("lis_global_motion_norm", 0.0) or 0.0),
        )
