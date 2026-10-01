#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Barnes Maze Module - Circular Arena ROI Manager"""

import cv2
import numpy as np
from typing import Optional, Tuple


class BarnesRoiManager:
    """Manages circular arena ROI for Barnes Maze."""

    def __init__(self):
        self.circle_center: Optional[Tuple[int, int]] = None
        self.circle_radius: int = 0
        self.detection_area: Optional[Tuple[int, int, int, int]] = None
        self.disk_diameter_cm: float = 75.0
        self.scale_cm_per_pixel: float = 1.0
        self.is_calibrated: bool = False

    def set_circle(self, center: Tuple[int, int], radius: int):
        self.circle_center = center
        self.circle_radius = radius
        cx, cy = center
        self.detection_area = (cx - radius, cy - radius, cx + radius, cy + radius)
        self.is_calibrated = True

    def compute_scale(self, disk_diameter_cm: float):
        self.disk_diameter_cm = disk_diameter_cm
        if self.circle_radius > 0:
            diameter_px = self.circle_radius * 2
            self.scale_cm_per_pixel = disk_diameter_cm / diameter_px

    def is_inside_arena(self, x: float, y: float) -> bool:
        if self.circle_center is None:
            return False
        cx, cy = self.circle_center
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        return dist <= self.circle_radius

    def crop_to_arena(self, frame: np.ndarray) -> Tuple[np.ndarray, int, int]:
        if self.detection_area is None:
            return frame, 0, 0
        x1, y1, x2, y2 = self.detection_area
        h, w = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        cropped = frame[y1:y2, x1:x2]
        mask = np.zeros(cropped.shape[:2], dtype=np.uint8)
        cx = self.circle_center[0] - x1
        cy = self.circle_center[1] - y1
        cv2.circle(mask, (cx, cy), self.circle_radius, 255, -1)
        masked = cv2.bitwise_and(cropped, cropped, mask=mask)
        return masked, x1, y1

    def draw_on_frame(self, frame: np.ndarray) -> np.ndarray:
        img = frame.copy()
        if self.circle_center:
            cv2.circle(img, self.circle_center, self.circle_radius, (0, 255, 0), 2)
            cv2.circle(img, self.circle_center, 3, (0, 0, 255), -1)
        return img

    @staticmethod
    def auto_detect_disk(frame: np.ndarray) -> Optional[Tuple[Tuple[int, int], int]]:
        """Detect white circular disk using Hough circles + contour fallback."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        h, w = gray.shape
        median_val = np.median(blurred)
        low = int(max(0, 0.66 * median_val))
        high = int(min(255, 1.33 * median_val))
        edges = cv2.Canny(blurred, low, high)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges_dilated = cv2.morphologyEx(edges, cv2.MORPH_DILATE, kernel)

        min_r = max(20, int(min(w, h) * 0.08))
        max_r = max(50, int(min(w, h) * 0.60))
        circles = cv2.HoughCircles(
            edges_dilated, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=int(min_r * 0.8),
            param1=high if high > 0 else 100, param2=30,
            minRadius=min_r, maxRadius=max_r)
        if circles is not None:
            circles = np.round(circles[0]).astype(int)
            best = None
            best_r = 0
            for (cx, cy, r) in circles:
                if cx - r < 0 or cx + r >= w or cy - r < 0 or cy + r >= h:
                    continue
                mask = np.zeros(gray.shape, dtype=np.uint8)
                cv2.circle(mask, (cx, cy), r, 255, -1)
                mean_val = cv2.mean(gray, mask=mask)[0]
                if mean_val > 130 and r > best_r:
                    best = (cx, cy, r)
                    best_r = r
            if best:
                return ((best[0], best[1]), best[2])

        _, binary = cv2.threshold(blurred, 160, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            (cx, cy), r = cv2.minEnclosingCircle(largest)
            if r > min_r and area > (np.pi * (r * 0.5) ** 2):
                circularity = area / (np.pi * r * r) if r > 0 else 0
                mask = np.zeros(gray.shape, dtype=np.uint8)
                cv2.drawContours(mask, [largest], -1, 255, -1)
                mean_val = cv2.mean(gray, mask=mask)[0]
                if circularity > 0.5 and mean_val > 120:
                    return ((int(cx), int(cy)), int(r))
        return None

    def to_dict(self) -> dict:
        return {
            'circle_center': self.circle_center,
            'circle_radius': self.circle_radius,
            'disk_diameter_cm': self.disk_diameter_cm,
            'scale_cm_per_pixel': self.scale_cm_per_pixel,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'BarnesRoiManager':
        mgr = cls()
        center = data.get('circle_center')
        radius = data.get('circle_radius', 0)
        if center and radius > 0:
            mgr.set_circle(tuple(center), radius)
        mgr.disk_diameter_cm = data.get('disk_diameter_cm', 75.0)
        mgr.scale_cm_per_pixel = data.get('scale_cm_per_pixel', 1.0)
        return mgr
