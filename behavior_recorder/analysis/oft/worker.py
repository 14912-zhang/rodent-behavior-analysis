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
                        analyzer.process_detection(frame_id, cx, cy)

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

                result = OFTVideoResult(
                    video_path=video_path,
                    video_name=video_name,
                    metrics=metrics,
                    frame_data=analyzer.frame_data,
                    interval_rows=interval_rows,
                    speeds=analyzer.speeds,
                    positions=analyzer.positions,
                    status="completed",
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
                # The arena size is unknown here; 40 cm is the usual OFT field,
                # so distances/speeds are only valid for a 40 cm arena. Say so
                # instead of letting the numbers look authoritative.
                self.log.emit("  Auto-detected arena: assuming a 40.0 cm field "
                              "(calibrate the ROI to set the real arena size)")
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


# =====================================================================
# Uniform API for the standalone Recorder's generic AnalyzeTab.
#
# roi_payload is the per-video dict returned by OFTRoiDialog.get_video_rois()
# (keyed by exact video path), which is already JSON-serializable and is
# consumed directly by OFTAnalysisThread.
# =====================================================================


def calibrate_roi(video_paths, parent=None):
    from PyQt5.QtWidgets import QDialog
    from .dialogs import OFTRoiDialog
    dlg = OFTRoiDialog(video_paths, parent=parent)
    if dlg.exec_() != QDialog.Accepted:
        return None
    return dlg.get_video_rois()


def build_worker(video_paths, model_path, roi_payload, confidence=0.25,
                 time_range=None, preview_interval=30, parent=None):
    return OFTAnalysisThread(
        video_paths, model_path, roi_payload or {},
        confidence=confidence, iou_threshold=0.45, time_range=time_range,
        interval_sec=0.0, preview_interval=preview_interval, parent=parent)


def roi_payload_to_dict(roi_payload):
    return roi_payload or {}


def roi_payload_from_dict(data):
    return data or {}


def display_zones(roi_payload, video_path, video_paths, frame_shape):
    from .roi_manager import OFTRoiManager
    roi = OFTRoiManager.from_dict((roi_payload or {}).get(video_path, {}))
    zones = []
    if roi.square_area:
        x, y, side = roi.square_area
        zones.append({'x1': x, 'y1': y, 'x2': x + side, 'y2': y + side,
                      'color': '#34d399'})
    for cell in roi.center_cells:
        cx, cy, cw, ch = cell
        zones.append({'x1': cx, 'y1': cy, 'x2': cx + cw, 'y2': cy + ch,
                      'color': '#fbbf24'})
    return zones


def positions_of(result):
    return result.positions


def speeds_of(result):
    return result.speeds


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
            'x': fd.position[0] if fd.position else None,
            'y': fd.position[1] if fd.position else None,
            'in_center': fd.in_center,
            'distance_cm': fd.step_dist_cm,
        })
    return pd.DataFrame(rows)


# =====================================================================
# Live-analysis glue for the Record tab's LiveAnalysisThread.
#
# Mirrors OFTAnalysisThread.run()'s per-frame code (detection :117-128,
# preview overlay :130-139, result build :157-166) so live mode analyzes
# camera frames identically to how offline mode analyzes video files.
# OFT's FRAME_SKIP gate is replaced by the thread's detection_stride.
# =====================================================================


def build_live_roi(roi_payload, video_path, frame_shape):
    roi = OFTRoiManager.from_dict((roi_payload or {}).get(video_path, {}))
    return roi if roi.is_calibrated else None


def make_analyzer(roi, fps):
    return OFTAnalyzer(roi, fps)


def detect(model, frame, roi, confidence, state=None):
    """First detection box's center (mirror :121-128)."""
    results = model(frame, conf=confidence, iou=0.45, verbose=False)
    if results and len(results) > 0 and len(results[0].boxes) > 0:
        box = results[0].boxes[0]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        conf = float(box.conf[0].cpu().numpy())
        return {"x": cx, "y": cy, "conf": conf, "fallback": False}
    return None


def ingest(analyzer, frame_id, timestamp, x, y, conf):
    analyzer.process_detection(frame_id, x, y)


def draw_overlay(frame, roi, analyzer):
    """Arena grid + current position + recent trail (mirror :130-139)."""
    display = roi.draw_on_frame(frame)
    if analyzer.positions:
        last_pos = analyzer.positions[-1]
        cv2.circle(display, (int(last_pos[0]), int(last_pos[1])), 5,
                   (0, 255, 0), -1)
        if len(analyzer.positions) > 1:
            pts = [(int(p[0]), int(p[1])) for p in analyzer.positions[-50:]]
            for i in range(1, len(pts)):
                cv2.line(display, pts[i - 1], pts[i], (0, 0, 255), 2)
    return display


def build_result(video_path, video_name, analyzer, status="completed"):
    from .models import OFTVideoResult
    return OFTVideoResult(
        video_path=video_path, video_name=video_name,
        metrics=analyzer.calculate_metrics(),
        frame_data=analyzer.frame_data, interval_rows=[],
        speeds=analyzer.speeds, positions=analyzer.positions, status=status)
