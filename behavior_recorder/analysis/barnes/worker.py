#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Barnes Maze Module - Analysis Worker Thread"""

import os
import cv2
import numpy as np
from typing import Optional, Tuple, List
from PyQt5.QtCore import QThread, pyqtSignal

from .roi_manager import BarnesRoiManager
from .analyzer import BarnesAnalyzer
from .models import BarnesVideoResult

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class BarnesAnalysisThread(QThread):
    progress = pyqtSignal(int, str)
    video_finished = pyqtSignal(object, str)
    all_finished = pyqtSignal()
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    preview_frame = pyqtSignal(np.ndarray, str, int)

    def __init__(self, video_paths: List[str], model_path: str,
                 roi_data_by_video: dict, confidence: float = 0.25,
                 iou_threshold: float = 0.45,
                 time_range: Optional[Tuple[float, float]] = None,
                 preview_interval: int = 30,
                 parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.model_path = model_path
        self.roi_data_by_video = roi_data_by_video or {}
        self.confidence = confidence
        self.iou_threshold = iou_threshold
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
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

                roi = BarnesRoiManager.from_dict(self.roi_data_by_video.get(video_path, {}))
                if not roi.is_calibrated:
                    self.log.emit(f"  Warning: No ROI for {video_name}, skipping")
                    cap.release()
                    continue
                analyzer = BarnesAnalyzer(roi, fps)
                frame_id = start_frame
                preview_counter = 0

                while self._is_running and frame_id < end_frame:
                    while self._is_paused and self._is_running:
                        self.msleep(50)
                    if not self._is_running:
                        break

                    ret, frame = cap.read()
                    if not ret:
                        break

                    cropped, off_x, off_y = roi.crop_to_arena(frame)
                    results = model(cropped, conf=self.confidence,
                                    iou=self.iou_threshold, verbose=False)

                    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                        box = results[0].boxes[0]
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        cx = (x1 + x2) / 2 + off_x
                        cy = (y1 + y2) / 2 + off_y
                        conf = float(box.conf[0].cpu().numpy())
                        analyzer.add_detection(frame_id, cx, cy, conf)

                    if self.preview_interval > 0 and preview_counter % self.preview_interval == 0:
                        display = roi.draw_on_frame(frame)
                        if analyzer.positions:
                            pts = [(int(p[0]), int(p[1])) for p in analyzer.positions[-50:]]
                            for i in range(1, len(pts)):
                                cv2.line(display, pts[i-1], pts[i], (0, 0, 255), 2)
                            last = analyzer.positions[-1]
                            cv2.circle(display, (int(last[0]), int(last[1])), 5, (0, 255, 0), -1)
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
                result = BarnesVideoResult(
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
                              f"(dist={metrics.total_distance_cm:.1f}cm, "
                              f"eff={metrics.path_efficiency:.2f})")

            self.all_finished.emit()
            self.log.emit(f"All videos completed! Total: {len(self.results)}")

        except Exception as e:
            self.log.emit(f"Error: {str(e)}")
            import traceback
            self.log.emit(traceback.format_exc())
            self.error.emit(str(e))

    def stop(self):
        self._is_running = False


# =====================================================================
# Uniform API for the standalone Recorder's generic AnalyzeTab.
#
# roi_payload is the per-video dict returned by BarnesRoiDialog
# (get_roi_data() / get_video_rois(), keyed by exact video path), which
# is already JSON-serializable and consumed directly by BarnesAnalysisThread.
# =====================================================================


def calibrate_roi(video_paths, parent=None):
    from PyQt5.QtWidgets import QDialog, QMessageBox
    from .dialogs import BarnesRoiDialog
    dlg = BarnesRoiDialog(video_paths, parent=parent)
    if dlg.exec_() != QDialog.Accepted:
        return None
    roi = dlg.get_roi_data()
    if roi and len(video_paths) > 1:
        # This payload is keyed by one video path only, so the rest of the
        # batch would be skipped without the user noticing.
        QMessageBox.information(
            parent, "Single-video ROI",
            "Barnes ROI is stored for the video shown in the calibration "
            "dialog only; the other videos in the list will be skipped. "
            "Calibrate and analyze them one at a time.")
    return roi


def build_worker(video_paths, model_path, roi_payload, confidence=0.25,
                 time_range=None, preview_interval=30, parent=None):
    return BarnesAnalysisThread(
        video_paths, model_path, roi_payload or {},
        confidence=confidence, iou_threshold=0.45, time_range=time_range,
        preview_interval=preview_interval, parent=parent)


def roi_payload_to_dict(roi_payload):
    return roi_payload or {}


def roi_payload_from_dict(data):
    return data or {}


def display_zones(roi_payload, video_path, video_paths, frame_shape):
    from .roi_manager import BarnesRoiManager
    roi = BarnesRoiManager.from_dict((roi_payload or {}).get(video_path, {}))
    if roi.circle_center is None:
        return []
    cx, cy = roi.circle_center
    return [{'circle': (cx, cy, roi.circle_radius), 'color': '#34d399'}]


def positions_of(result):
    return result.positions


def speeds_of(result):
    return []


def summary_row(result):
    row = {'Video': result.video_name, 'Status': result.status}
    row.update(result.metrics.to_dict())
    return row


def trajectory_df(result):
    import pandas as pd
    rows = []
    for fd in result.frame_data:
        rows.append({
            'frame': fd.frame,
            'time': fd.time_sec,
            'x_px': fd.x_px,
            'y_px': fd.y_px,
            'x_cm': fd.x_cm,
            'y_cm': fd.y_cm,
            'confidence': fd.confidence,
            'distance_cm': fd.distance_cm,
            'velocity_cm_s': fd.velocity_cm_s,
        })
    return pd.DataFrame(rows)


# =====================================================================
# Live-analysis glue for the Record tab's LiveAnalysisThread.
#
# Mirrors BarnesAnalysisThread.run()'s per-frame code (detection :109-119,
# preview overlay :121-129, result build :140-148) so live mode analyzes
# camera frames identically to how offline mode analyzes video files.
# =====================================================================


def build_live_roi(roi_payload, video_path, frame_shape):
    roi = BarnesRoiManager.from_dict((roi_payload or {}).get(video_path, {}))
    return roi if roi.is_calibrated else None


def make_analyzer(roi, fps):
    return BarnesAnalyzer(roi, fps)


def detect(model, frame, roi, confidence, state=None):
    """First box inside the cropped arena, offset back to full frame."""
    cropped, off_x, off_y = roi.crop_to_arena(frame)
    results = model(cropped, conf=confidence, iou=0.45, verbose=False)
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        box = results[0].boxes[0]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cx = (x1 + x2) / 2 + off_x
        cy = (y1 + y2) / 2 + off_y
        conf = float(box.conf[0].cpu().numpy())
        return {"x": cx, "y": cy, "conf": conf, "fallback": False}
    return None


def ingest(analyzer, frame_id, timestamp, x, y, conf):
    analyzer.add_detection(frame_id, x, y, conf)


def draw_overlay(frame, roi, analyzer):
    """Circular arena + recent trail + current position (mirror :121-129)."""
    display = roi.draw_on_frame(frame)
    if analyzer.positions:
        pts = [(int(p[0]), int(p[1])) for p in analyzer.positions[-50:]]
        for i in range(1, len(pts)):
            cv2.line(display, pts[i - 1], pts[i], (0, 0, 255), 2)
        last = analyzer.positions[-1]
        cv2.circle(display, (int(last[0]), int(last[1])), 5, (0, 255, 0), -1)
    return display


def build_result(video_path, video_name, analyzer, status="completed"):
    from .models import BarnesVideoResult
    return BarnesVideoResult(
        video_path=video_path, video_name=video_name,
        metrics=analyzer.calculate_metrics(),
        frame_data=analyzer.frame_data, positions=analyzer.positions,
        status=status)
