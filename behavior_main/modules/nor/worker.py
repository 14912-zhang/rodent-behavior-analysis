#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NOR Module - Analysis Worker Thread"""

import os
import sys
import contextlib
import cv2
import numpy as np
from typing import Optional, Tuple, List
from PyQt5.QtCore import QThread, pyqtSignal

from .roi_manager import NORZoneManager
from .analyzer import NORAnalyzer
from .models import NORVideoResult

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


@contextlib.contextmanager
def _suppress_cv2_stderr():
    """Suppress C-level stderr to silence ffmpeg decoding warnings
    (e.g. 'marker does not match f_code') emitted by OpenCV's video backend
    during VideoCapture open / seek / read on certain mpeg4 files."""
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


class NORAnalysisThread(QThread):
    progress = pyqtSignal(int, str)
    video_finished = pyqtSignal(object, str)
    all_finished = pyqtSignal()
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    preview_frame = pyqtSignal(np.ndarray, str, int)

    def __init__(self, video_paths: List[str], model_path: str,
                 zone_data_by_video: dict, confidence: float = 0.08,
                 time_range: Optional[Tuple[float, float]] = None,
                 preview_interval: int = 30,
                 parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.model_path = model_path
        self.zone_data_by_video = zone_data_by_video or {}
        self.confidence = confidence
        self.time_range = time_range
        self.preview_interval = preview_interval
        self._is_running = True
        self._is_paused = False
        self.results: dict = {}

    def pause(self):
        self._is_paused = True

    def resume(self):
        self._is_paused = False

    def run(self):
        try:
            if not YOLO_AVAILABLE:
                self.log.emit("Error: YOLO not installed. pip install ultralytics")
                return
            self.log.emit("Loading model: " + self.model_path)
            model = YOLO(self.model_path)

            total_videos = len(self.video_paths)
            for vid_idx, video_path in enumerate(self.video_paths):
                if not self._is_running:
                    break
                video_name = os.path.basename(video_path)
                self.log.emit(f"[{vid_idx + 1}/{total_videos}] Processing: {video_name}")

                with _suppress_cv2_stderr():
                    cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    self.log.emit(f"  Error: Cannot open {video_path}")
                    continue

                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if fps <= 0:
                    self.log.emit(f"  Error: Invalid FPS for {video_name}")
                    cap.release()
                    continue

                start_frame = 0
                end_frame = total_frames
                if self.time_range:
                    start_sec, end_sec = self.time_range
                    start_frame = int(start_sec * fps)
                    end_frame = min(int(end_sec * fps), total_frames)
                    if start_frame > 0:
                        with _suppress_cv2_stderr():
                            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

                zd = self.zone_data_by_video.get(video_path, {})
                zones = NORZoneManager.from_dict(zd)
                if not zones.zones:
                    self.log.emit(f"  Warning: No object zones for {video_name}, skipping")
                    cap.release()
                    continue
                analyzer = NORAnalyzer(zones, fps)
                frame_id = start_frame
                preview_counter = 0

                while self._is_running and frame_id < end_frame:
                    while self._is_paused and self._is_running:
                        self.msleep(50)
                    if not self._is_running:
                        break

                    with _suppress_cv2_stderr():
                        ret, frame = cap.read()
                    if not ret:
                        break

                    results = model(frame, conf=self.confidence, verbose=False)
                    if results and results[0].keypoints is not None:
                        kpts = results[0].keypoints
                        if kpts.xy is not None and len(kpts.xy) > 0:
                            nose = kpts.xy[0][0].cpu().numpy()
                            nose_x, nose_y = float(nose[0]), float(nose[1])
                            conf = 1.0
                            if kpts.conf is not None and len(kpts.conf) > 0:
                                conf = float(kpts.conf[0][0].cpu().numpy())
                            analyzer.add_detection(frame_id, nose_x, nose_y, conf)

                    if self.preview_interval > 0 and preview_counter % self.preview_interval == 0:
                        display = zones.draw_on_frame(frame)
                        if analyzer.positions:
                            last = analyzer.positions[-1]
                            cv2.circle(display, (int(last[0]), int(last[1])), 5, (0, 0, 255), -1)
                            if len(analyzer.positions) > 1:
                                pts = [(int(p[0]), int(p[1])) for p in analyzer.positions[-50:]]
                                for i in range(1, len(pts)):
                                    cv2.line(display, pts[i-1], pts[i], (255, 200, 0), 1)
                        self.preview_frame.emit(display, video_name, frame_id)

                    preview_counter += 1
                    processed = frame_id - start_frame
                    total_to_process = end_frame - start_frame
                    video_progress = processed / max(total_to_process, 1)
                    overall = int(((vid_idx + video_progress) / total_videos) * 100)
                    self.progress.emit(overall, video_name)
                    frame_id += 1

                cap.release()
                metrics = analyzer.calculate_metrics()
                result = NORVideoResult(
                    video_path=video_path,
                    video_name=video_name,
                    metrics=metrics,
                    frame_data=analyzer.frame_data,
                    positions=analyzer.positions,
                    status="completed",
                )
                self.results[video_path] = result
                self.video_finished.emit(result, video_path)
                self.log.emit(f"  Done: {video_name} "
                              f"(DI={metrics.discrimination_index:.3f}, "
                              f"novel={metrics.novel_time_sec:.1f}s)")

            self.all_finished.emit()
            self.log.emit(f"All videos completed! Total: {len(self.results)}")

        except Exception as e:
            self.log.emit(f"Error: {str(e)}")
            import traceback
            self.log.emit(traceback.format_exc())
            self.error.emit(str(e))

    def stop(self):
        self._is_running = False
