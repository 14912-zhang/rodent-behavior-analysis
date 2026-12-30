#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - Tracking Analyzer (Kalman Filter, Metrics)"""

import cv2
import numpy as np
from typing import List, Optional, Tuple

from .models import OFTFrameData, OFTMetrics, IntervalRow
from .roi_manager import OFTRoiManager


class OFTAnalyzer:
    """Analyzes tracking data for open field test."""

    FRAME_SKIP = 5
    RESTING_THRESHOLD_CM = 0.8
    RESTING_WINDOW = 4

    def __init__(self, roi: OFTRoiManager, fps: float = 30.0):
        self.roi = roi
        self.fps = fps
        # One processed sample stands for FRAME_SKIP video frames. Center and
        # resting time must use this interval (the legacy code credited 3/fps
        # against a 5-frame stride, capping those percentages near 60%).
        self.step_dt_sec = (self.FRAME_SKIP / fps) if fps > 0 else 0.0
        self.frame_data: List[OFTFrameData] = []
        self.positions: List[Tuple[float, float]] = []
        self.speeds: List[float] = []
        self.kf: Optional[cv2.KalmanFilter] = None
        self._is_first_detection = True
        self._last_position: Optional[Tuple[float, float]] = None
        self._position_history: List[Tuple[float, float]] = []
        self._init_kalman()

    def _init_kalman(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0

    def process_detection(self, frame_index: int, raw_x: float, raw_y: float,
                          camera_time: Optional[float] = None,
                          relative_time: Optional[float] = None) -> Optional[OFTFrameData]:
        if self.kf is None:
            return None

        measured = np.array([[np.float32(raw_x)], [np.float32(raw_y)]])

        if self._is_first_detection:
            self.kf.statePre = np.array(
                [[np.float32(raw_x)], [np.float32(raw_y)], [0], [0]], np.float32)
            self.kf.statePost = np.array(
                [[np.float32(raw_x)], [np.float32(raw_y)], [0], [0]], np.float32)
            self.kf.predict()
            self.kf.correct(measured)
            self._is_first_detection = False
        else:
            self.kf.predict()
            self.kf.correct(measured)

        smooth_x = int(self.kf.statePost[0, 0])
        smooth_y = int(self.kf.statePost[1, 0])
        raw_position = (smooth_x, smooth_y)

        corrected_position = self.roi.get_corrected_position(raw_position)

        if not self.roi.is_in_square_area(raw_position):
            return None

        time_sec = frame_index / self.fps if self.fps > 0 else 0.0

        self._position_history.append(corrected_position)

        is_resting = False
        if len(self._position_history) >= self.RESTING_WINDOW:
            ref_pos = self._position_history[-self.RESTING_WINDOW]
            dx = corrected_position[0] - ref_pos[0]
            dy = corrected_position[1] - ref_pos[1]
            move_dist_cm = np.sqrt(dx * dx + dy * dy) * self.roi.scale_cm_per_pixel
            if move_dist_cm < self.RESTING_THRESHOLD_CM:
                is_resting = True

        if is_resting and self._last_position is not None:
            current_position = self._last_position
        else:
            current_position = corrected_position

        in_center = self.roi.is_in_center_area(raw_position)

        step_dist = 0.0
        step_center_dist = 0.0
        step_center_time = 0.0

        if self._last_position:
            dx = current_position[0] - self._last_position[0]
            dy = current_position[1] - self._last_position[1]
            dist_px = np.sqrt(dx**2 + dy**2)
            step_dist = dist_px * self.roi.scale_cm_per_pixel

            if in_center:
                step_center_dist = step_dist
                step_center_time = self.step_dt_sec

        self._last_position = current_position

        speed = 0.0
        if self.frame_data:
            dt = time_sec - self.frame_data[-1].time_sec
            if dt > 0:
                speed = step_dist / dt

        fd = OFTFrameData(
            frame=frame_index + 1,
            frame_index=frame_index,
            time_sec=time_sec,
            position=current_position,
            in_center=in_center,
            is_resting=is_resting,
            step_dist_cm=step_dist,
            step_center_dist_cm=step_center_dist,
            step_center_time_sec=step_center_time,
            timestamp=camera_time if camera_time is not None else time_sec,
            relative_time=(
                relative_time if relative_time is not None else time_sec),
        )
        self.frame_data.append(fd)
        self.positions.append(raw_position)
        self.speeds.append(speed)
        return fd

    def calculate_metrics(self) -> OFTMetrics:
        m = OFTMetrics()
        if not self.frame_data:
            return m
        m.total_time = self.frame_data[-1].time_sec - self.frame_data[0].time_sec
        m.trajectory_points = len(self.frame_data)
        for fd in self.frame_data:
            m.total_distance_cm += fd.step_dist_cm
            m.center_distance_cm += fd.step_center_dist_cm
            m.center_time_sec += fd.step_center_time_sec
            if fd.is_resting:
                m.resting_time_sec += self.step_dt_sec
        if m.total_distance_cm > 0:
            m.center_distance_percent = (m.center_distance_cm / m.total_distance_cm) * 100
        if m.total_time > 0:
            m.center_time_percent = (m.center_time_sec / m.total_time) * 100
            m.avg_speed_cm_s = m.total_distance_cm / m.total_time
            m.resting_percent = (m.resting_time_sec / m.total_time) * 100
        if self.speeds:
            m.max_speed_cm_s = max(self.speeds)
        return m

    def build_interval_rows(self, interval_sec: float,
                            start_sec: float = 0.0,
                            end_sec: Optional[float] = None) -> List[IntervalRow]:
        if not self.frame_data or interval_sec <= 0:
            return []
        if end_sec is None:
            end_sec = self.frame_data[-1].time_sec
        rows = []
        seg_start = start_sec
        seg_idx = 1
        while seg_start < end_sec:
            seg_end = min(seg_start + interval_sec, end_sec)
            row = IntervalRow(segment=seg_idx, start_sec=seg_start, end_sec=seg_end)
            seg_frames = [fd for fd in self.frame_data
                          if seg_start <= fd.time_sec < seg_end]
            for fd in seg_frames:
                row.distance_cm += fd.step_dist_cm
                row.center_distance_cm += fd.step_center_dist_cm
                row.center_time_sec += fd.step_center_time_sec
            duration = seg_end - seg_start
            if row.distance_cm > 0:
                row.center_distance_pct = (row.center_distance_cm / row.distance_cm) * 100
            if duration > 0:
                row.center_time_pct = (row.center_time_sec / duration) * 100
                row.avg_speed_cm_s = row.distance_cm / duration
            rows.append(row)
            seg_start = seg_end
            seg_idx += 1
        return rows

    def get_trajectory_data(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.positions:
            return np.array([]), np.array([])
        arr = np.array(self.positions)
        return arr[:, 0], arr[:, 1]

    def clear(self):
        self.frame_data.clear()
        self.positions.clear()
        self.speeds.clear()
        self._is_first_detection = True
        self._last_position = None
        self._position_history.clear()
        self._init_kalman()
