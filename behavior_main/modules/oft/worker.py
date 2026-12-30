#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - Analysis Worker Thread"""

import os
import cv2
import numpy as np
from typing import Optional, Tuple, List
from PyQt5.QtCore import QThread, pyqtSignal

from .roi_manager import OFTRoiManager
from .analyzer import OFTAnalyzer
from .models import OFTVideoResult, OFTMetrics
from .event_analysis import (
    build_event_rows, build_type_summary, load_camts_csv, load_event_csv,
    resolve_events,
)

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class OFTAnalysisThread(QThread):
    progress = pyqtSignal(int, str)
    video_finished = pyqtSignal(object, str)
    all_finished = pyqtSignal()
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    preview_frame = pyqtSignal(np.ndarray, str, int)

    def __init__(self, video_paths: List[str], model_path: str,
                 video_rois: dict, confidence: float = 0.25,
                 iou_threshold: float = 0.45,
                 time_range: Optional[Tuple[float, float]] = None,
                 interval_sec: float = 0.0,
                 preview_interval: int = 30,
                 enable_events: bool = False,
                 event_files: Optional[dict] = None,
                 parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.model_path = model_path
        self.video_rois = video_rois
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.time_range = time_range
        self.interval_sec = interval_sec
        self.preview_interval = preview_interval
        self.enable_events = bool(enable_events)
        # {video_path: (event_csv, camts_csv)}
        self.event_files = dict(event_files or {})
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

                roi_data = self.video_rois.get(video_path)
                if not roi_data:
                    self.log.emit(f"  Warning: No ROI for {video_name}, attempting auto-detect")
                    roi_data = self._auto_detect_roi(video_path)
                    if not roi_data:
                        self.log.emit(f"  Error: Cannot detect ROI for {video_name}, skipping")
                        continue

                roi = OFTRoiManager.from_dict(roi_data)

                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    self.log.emit(f"  Error: Cannot open video {video_path}")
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
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                    self.log.emit(f"  Time range: {start_sec}s - {end_sec}s")

                analyzer = OFTAnalyzer(roi, fps)
                frame_id = start_frame
                preview_counter = 0

                # Event segmentation: load this video's Event/CamTS pair and
                # resolve its clock once, before the frame loop.
                event_clock = None
                events = []
                event_info = None
                event_warnings = []
                if self.enable_events:
                    pair = self.event_files.get(video_path) or (None, None)
                    event_csv = pair[0] if len(pair) > 0 else None
                    camts_csv = pair[1] if len(pair) > 1 else None
                    if not event_csv:
                        self.log.emit(f"  Event segmentation skipped for {video_name}: "
                                      "missing Event CSV")
                    else:
                        try:
                            event_file = load_event_csv(event_csv)
                            if camts_csv:
                                event_clock = load_camts_csv(camts_csv,
                                                             video_fps=fps)
                            else:
                                # No camera clock: relative-second events can
                                # still align on frame_index/fps.
                                self.log.emit(f"  CamTS not found for {video_name}; "
                                              "using the frame clock")
                            events, event_info = resolve_events(
                                event_file.events, event_clock,
                                duration=total_frames / fps if fps > 0 else 0.0,
                                video_fps=fps)
                            event_warnings = (list(event_file.warnings) +
                                              list(event_clock.warnings))
                            for warning in event_warnings:
                                self.log.emit(f"  Event: {warning}")
                            self.log.emit(f"  Event clock: {event_info.description}")
                        except Exception as exc:
                            self.log.emit(f"  Event analysis error for {video_name}: {exc}")
                            event_clock = None
                            events = []

                while self._is_running and frame_id < end_frame:
                    while self._is_paused and self._is_running:
                        self.msleep(50)
                    if not self._is_running:
                        break

                    ret, frame = cap.read()
                    if not ret:
                        break

                    if frame_id % OFTAnalyzer.FRAME_SKIP != 0:
                        frame_id += 1
                        continue

                    results = model(frame, conf=self.confidence,
                                    iou=self.iou_threshold, verbose=False)
                    if results and len(results) > 0 and len(results[0].boxes) > 0:
                        box = results[0].boxes[0]
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        cx = (x1 + x2) / 2
                        cy = (y1 + y2) / 2
                        camera_time = (event_clock.frame_abs.get(frame_id)
                                       if event_clock else None)
                        relative_time = (event_clock.frame_times.get(frame_id)
                                         if event_clock else None)
                        analyzer.process_detection(
                            frame_id, cx, cy,
                            camera_time=camera_time, relative_time=relative_time)

                    if self.preview_interval > 0 and preview_counter % self.preview_interval == 0:
                        display = roi.draw_on_frame(frame)
                        if analyzer.positions:
                            last_pos = analyzer.positions[-1]
                            cv2.circle(display, (int(last_pos[0]), int(last_pos[1])), 5, (0, 255, 0), -1)
                            if len(analyzer.positions) > 1:
                                pts = [(int(p[0]), int(p[1])) for p in analyzer.positions[-50:]]
                                for i in range(1, len(pts)):
                                    cv2.line(display, pts[i-1], pts[i], (0, 0, 255), 2)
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
                interval_rows = []
                if self.interval_sec > 0:
                    start_s = self.time_range[0] if self.time_range else 0.0
                    end_s = self.time_range[1] if self.time_range else None
                    interval_rows = analyzer.build_interval_rows(self.interval_sec, start_s, end_s)

                event_rows = []
                event_type_rows = []
                if self.enable_events and events and event_clock is not None:
                    event_rows, agg_warnings = build_event_rows(
                        video_name, analyzer.frame_data, events, event_info)
                    event_type_rows = build_type_summary(event_rows)
                    event_warnings.extend(agg_warnings)
                    for warning in agg_warnings:
                        self.log.emit(f"  Event: {warning}")
                    self.log.emit(f"  Events: {len(event_rows)} row(s), "
                                  f"{len(event_type_rows)} type(s) for {video_name}")

                result = OFTVideoResult(
                    video_path=video_path,
                    video_name=video_name,
                    metrics=metrics,
                    frame_data=analyzer.frame_data,
                    interval_rows=interval_rows,
                    speeds=analyzer.speeds,
                    positions=analyzer.positions,
                    status="completed",
                    event_rows=event_rows,
                    event_type_rows=event_type_rows,
                    event_info=event_info,
                    event_warnings=event_warnings,
                    roi_data=dict(roi_data),
                )
                self.results[video_path] = result
                self.video_finished.emit(result, video_path)
                self.log.emit(f"  Completed: {video_name} "
                              f"(dist={metrics.total_distance_cm:.1f}cm, "
                              f"center={metrics.center_time_percent:.1f}%)")

            self.all_finished.emit()
            self.log.emit(f"All videos completed! Total: {len(self.results)}")

        except Exception as e:
            self.log.emit(f"Error: {str(e)}")
            import traceback
            self.log.emit(traceback.format_exc())
            self.error.emit(str(e))

    def _auto_detect_roi(self, video_path: str) -> Optional[dict]:
        from .auto_roi import detect_open_field
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        for _ in range(5):
            ret, frame = cap.read()
            if not ret:
                break
            result = detect_open_field(frame)
            if result:
                cap.release()
                x, y, w, h = result['bbox']
                return {
                    'square_area': (x, y, w),
                    'arena_corners': None,
                    'arena_size_px': 650,
                    'arena_size_cm': 40.0,
                    'scale_cm_per_pixel': 40.0 / w if w > 0 else 1.0,
                }
        cap.release()
        return None

    def stop(self):
        self._is_running = False
