#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EPM Analyzer - Analysis Worker Thread
Fast preview mode - no real-time tracking display
"""

import os
import cv2
import numpy as np
from typing import Optional, Tuple
from PyQt5.QtCore import QThread, pyqtSignal

from roi_manager import ROIManager
from analyzer import TrackingAnalyzer
from models import VideoResult

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class AnalysisThread(QThread):
    """Background analysis thread - fast preview mode"""
    progress = pyqtSignal(int, str)
    video_finished = pyqtSignal(object, str)
    all_finished = pyqtSignal()
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    # Fast preview: emit a frame every N frames for display
    preview_frame = pyqtSignal(np.ndarray, str, int)

    def __init__(self, video_paths: list, model_path: str,
                 roi_manager: ROIManager, confidence: float = 0.5,
                 time_range: Optional[Tuple[float, float]] = None, preview_interval: int = 30,
                 auto_scale_roi: bool = True,
                 per_video_adjustments: dict = None,
                 max_lost_frames: int = 30,
                 parent=None):
        """
        Args:
            video_paths: List of video file paths
            model_path: YOLO model path
            roi_manager: Base ROI manager
            confidence: Detection confidence threshold
            time_range: (start_sec, end_sec) for partial analysis, None for full video
            preview_interval: Emit preview frame every N frames (0 = no preview)
            auto_scale_roi: Whether to scale the base ROI to each video's frame size
            per_video_adjustments: {video_index: {scale, rotate, offset_x, offset_y}} for per-video ROI tuning
            max_lost_frames: Max frames to hold last known position when tracking is lost
        """
        super().__init__(parent)
        self.video_paths = video_paths
        self.model_path = model_path
        self.base_roi = roi_manager
        self.confidence = confidence
        self.time_range = time_range
        self.preview_interval = preview_interval
        self.auto_scale_roi = auto_scale_roi
        self.per_video_adjustments = per_video_adjustments or {}
        self.max_lost_frames = max_lost_frames
        self._is_running = True
        self.results: dict = {}

    def _get_roi_for_video(self, frame_shape: Tuple[int, int], video_index: int) -> ROIManager:
        roi = self.base_roi.get_roi_for_frame(frame_shape, auto_scale=self.auto_scale_roi)
        adjustments = self.per_video_adjustments.get(video_index, {})
        if adjustments:
            roi = roi.transform(
                scale_factor=adjustments.get('scale', 1.0),
                rotation_angle=adjustments.get('rotate', 0.0),
                offset_x=adjustments.get('offset_x', 0.0),
                offset_y=adjustments.get('offset_y', 0.0)
            )
        return roi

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

                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    self.log.emit(f"Error: Cannot open video {video_path}")
                    continue

                # Get video dimensions and scale ROI
                frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                roi = self._get_roi_for_video((frame_h, frame_w), vid_idx)
                analyzer = TrackingAnalyzer(roi)

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0:
                    self.log.emit(f"Error: Invalid FPS ({fps}) for {video_name}")
                    cap.release()
                    continue

                # Time range handling
                start_frame = 0
                end_frame = total_frames
                if self.time_range and len(self.time_range) == 2:
                    start_sec, end_sec = self.time_range
                    start_frame = int(start_sec * fps)
                    end_frame = min(int(end_sec * fps), total_frames)
                    if start_frame > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                    self.log.emit(f"  Time range: {start_sec}s - {end_sec}s (frames {start_frame}-{end_frame})")

                # ====== TRACKING LOSS FALLBACK STATE ======
                last_valid_track = None  # (cx, cy, conf, frame_id)
                lost_frame_count = 0

                frame_id = start_frame
                preview_counter = 0
                while self._is_running and frame_id < end_frame:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    preview_emitted = False
                    track_added = False
                    current_cx, current_cy, current_conf = None, None, None
                    is_fallback = False

                    results = model.track(frame, persist=True, conf=self.confidence, verbose=False)
                    if results and results[0].boxes is not None and results[0].boxes.id is not None:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        confs = results[0].boxes.conf.cpu().numpy()

                        if len(confs) > 0:
                            # ====== ROI FILTER: Only track mice inside ROI zones ======
                            valid_indices = []
                            for i, box in enumerate(boxes):
                                x1, y1, x2, y2 = box
                                cx = (x1 + x2) / 2
                                cy = (y1 + y2) / 2
                                if roi.get_zone_at(cx, cy) is not None:
                                    valid_indices.append(i)

                            if len(valid_indices) > 0:
                                valid_boxes = boxes[valid_indices]
                                valid_confs = confs[valid_indices]
                                best_idx = np.argmax(valid_confs)
                                x1, y1, x2, y2 = valid_boxes[best_idx]
                                current_cx = (x1 + x2) / 2
                                current_cy = (y1 + y2) / 2
                                current_conf = float(valid_confs[best_idx])
                                timestamp = frame_id / fps
                                analyzer.add_frame(frame_id, timestamp, current_cx, current_cy, current_conf)
                                track_added = True
                                lost_frame_count = 0
                                last_valid_track = (current_cx, current_cy, current_conf, frame_id)

                    # ====== TRACKING LOSS FALLBACK: use last known position ======
                    if not track_added and last_valid_track is not None and lost_frame_count < self.max_lost_frames:
                        current_cx, current_cy, current_conf, _ = last_valid_track
                        timestamp = frame_id / fps
                        # Confidence decays linearly during fallback
                        fallback_conf = current_conf * (1.0 - lost_frame_count / self.max_lost_frames)
                        analyzer.add_frame(frame_id, timestamp, current_cx, current_cy, fallback_conf)
                        lost_frame_count += 1
                        is_fallback = True
                    elif not track_added:
                        # Truly lost, reset
                        lost_frame_count = 0
                        last_valid_track = None

                    # Fast preview: emit every N frames
                    if self.preview_interval > 0 and preview_counter % self.preview_interval == 0:
                        display_frame = roi.draw_on_image(frame.copy(), alpha=0.2)
                        if track_added and current_cx is not None:
                            # Normal tracking: green dot + red trajectory
                            cv2.circle(display_frame, (int(current_cx), int(current_cy)), 5, (0, 255, 0), -1)
                            if len(analyzer.tracks) > 1:
                                points = [(int(t.x), int(t.y)) for t in analyzer.tracks[-50:]]
                                for i in range(1, len(points)):
                                    cv2.line(display_frame, points[i-1], points[i], (0, 0, 255), 2)
                        elif is_fallback and current_cx is not None:
                            # Fallback tracking: orange dot + red warning circle + gray trajectory
                            cv2.circle(display_frame, (int(current_cx), int(current_cy)), 5, (0, 165, 255), -1)
                            cv2.circle(display_frame, (int(current_cx), int(current_cy)), 15, (0, 0, 255), 2)
                            if len(analyzer.tracks) > 1:
                                points = [(int(t.x), int(t.y)) for t in analyzer.tracks[-50:]]
                                for i in range(1, len(points)):
                                    cv2.line(display_frame, points[i-1], points[i], (128, 128, 128), 1)
                        self.preview_frame.emit(display_frame, video_name, frame_id)
                        preview_emitted = True

                    if self.preview_interval > 0 and preview_counter % self.preview_interval == 0 and not preview_emitted:
                        display_frame = roi.draw_on_image(frame.copy(), alpha=0.2)
                        self.preview_frame.emit(display_frame, video_name, frame_id)

                    preview_counter += 1

                    # Progress calculation
                    processed = frame_id - start_frame
                    total_to_process = end_frame - start_frame
                    video_progress = processed / max(total_to_process, 1)
                    overall_progress = int(((vid_idx + video_progress) / total_videos) * 100)
                    self.progress.emit(overall_progress, video_name)
                    frame_id += 1

                cap.release()
                metrics = analyzer.calculate_metrics()
                self.results[video_path] = VideoResult(
                    video_path=video_path,
                    video_name=video_name,
                    metrics=metrics,
                    analyzer=analyzer,
                    status="completed"
                )
                self.video_finished.emit(metrics, video_path)
                self.log.emit(f"Completed: {video_name} (OE={metrics.open_arm_entries}, OT={metrics.open_arm_time:.1f}s)")

            self.all_finished.emit()
            self.log.emit(f"All videos completed! Total: {len(self.results)}")

        except Exception as e:
            self.log.emit(f"Error: {str(e)}")
            import traceback
            self.log.emit(traceback.format_exc())
            self.error.emit(str(e))

    def stop(self):
        self._is_running = False