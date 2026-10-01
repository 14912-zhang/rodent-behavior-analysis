#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - Arena Hough Calibrator (Perspective Correction)"""

import cv2
import numpy as np
from typing import Optional, Tuple


class ArenaHoughCalibrator:
    """Detects arena corners via Hough lines and computes perspective transform."""

    def __init__(self, arena_size=650, canny_low=50, canny_high=150,
                 hough_threshold=30, min_line_length=100, max_line_gap=50):
        self.arena_size = arena_size
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.hough_threshold = hough_threshold
        self.min_line_length = min_line_length
        self.max_line_gap = max_line_gap
        self.M: Optional[np.ndarray] = None
        self.M_inv: Optional[np.ndarray] = None
        self.corners: Optional[np.ndarray] = None

    def detect_arena_from_frame(self, frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, self.hough_threshold,
                                minLineLength=self.min_line_length,
                                maxLineGap=self.max_line_gap)
        if lines is None or len(lines) < 4:
            return False

        horizontal = []
        vertical = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 30 or angle > 150:
                horizontal.append(line[0])
            elif 60 < angle < 120:
                vertical.append(line[0])

        if len(horizontal) < 2 or len(vertical) < 2:
            return False

        h_lines = sorted(horizontal, key=lambda l: (l[1] + l[3]) / 2)
        v_lines = sorted(vertical, key=lambda l: (l[0] + l[2]) / 2)

        top_line = h_lines[0]
        bottom_line = h_lines[-1]
        left_line = v_lines[0]
        right_line = v_lines[-1]

        tl = self._line_intersection(top_line, left_line)
        tr = self._line_intersection(top_line, right_line)
        br = self._line_intersection(bottom_line, right_line)
        bl = self._line_intersection(bottom_line, left_line)

        if any(p is None for p in [tl, tr, br, bl]):
            return False

        self.corners = np.array([tl, tr, br, bl], dtype=np.float32)
        return True

    def calibrate_from_frame(self, frame: np.ndarray) -> bool:
        if not self.detect_arena_from_frame(frame):
            return False
        dst = np.array([
            [0, 0],
            [self.arena_size - 1, 0],
            [self.arena_size - 1, self.arena_size - 1],
            [0, self.arena_size - 1],
        ], dtype=np.float32)
        self.M = cv2.getPerspectiveTransform(self.corners, dst)
        self.M_inv = np.linalg.inv(self.M)
        return True

    def correct_image(self, image: np.ndarray) -> np.ndarray:
        if self.M is None:
            return image
        return cv2.warpPerspective(image, self.M,
                                   (self.arena_size, self.arena_size))

    def transform_point(self, point: Tuple[float, float]) -> Tuple[float, float]:
        if self.M is None:
            return point
        pt = np.array([point[0], point[1], 1.0], dtype=np.float64)
        result = self.M @ pt
        if abs(result[2]) < 1e-10:
            return point
        return (result[0] / result[2], result[1] / result[2])

    def inv_transform_point(self, point: Tuple[float, float]) -> Tuple[float, float]:
        if self.M_inv is None:
            return point
        pt = np.array([point[0], point[1], 1.0], dtype=np.float64)
        result = self.M_inv @ pt
        if abs(result[2]) < 1e-10:
            return point
        return (result[0] / result[2], result[1] / result[2])

    def is_inside_arena(self, point: Tuple[float, float]) -> bool:
        if self.M is None:
            return True
        cx, cy = self.transform_point(point)
        return 0 <= cx < self.arena_size and 0 <= cy < self.arena_size

    def compute_bounding_square(self) -> Optional[Tuple[int, int, int]]:
        if self.corners is None:
            return None
        xs = self.corners[:, 0]
        ys = self.corners[:, 1]
        x = int(np.min(xs))
        y = int(np.min(ys))
        side = int(max(np.max(xs) - np.min(xs), np.max(ys) - np.min(ys)))
        return (x, y, side)

    def draw_overlay(self, frame: np.ndarray, grid_divisions: int = 4) -> np.ndarray:
        if self.corners is None:
            return frame
        pts = self.corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], True, (0, 255, 0), 2)

        for i in range(1, grid_divisions):
            frac = i / grid_divisions
            for j in range(4):
                p1 = self.corners[j]
                p2 = self.corners[(j + 1) % 4]
                pt = p1 + (p2 - p1) * frac
                opp1 = self.corners[(j + 3) % 4]
                opp2 = self.corners[(j + 2) % 4]
                pt_opp = opp1 + (opp2 - opp1) * frac
                cv2.line(frame, tuple(pt.astype(int)), tuple(pt_opp.astype(int)),
                         (128, 128, 128), 1)
        return frame

    @staticmethod
    def _line_intersection(line1, line2):
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-10:
            return None
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        ix = x1 + t * (x2 - x1)
        iy = y1 + t * (y2 - y1)
        return (float(ix), float(iy))
