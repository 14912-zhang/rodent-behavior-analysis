#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - Automatic ROI Detection (Projection Method)"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def detect_open_field(img, edge_ratio=0.25, margin=3, sigma=5):
    """Detect open field arena using gradient projection.

    Returns dict with bbox, center, area, corners or None if detection fails.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    h, w = gray.shape

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

    proj_x = np.sum(magnitude, axis=0)
    proj_y = np.sum(magnitude, axis=1)

    proj_x_smooth = gaussian_filter1d(proj_x, sigma=sigma)
    proj_y_smooth = gaussian_filter1d(proj_y, sigma=sigma)

    edge_w = int(w * edge_ratio)
    edge_h = int(h * edge_ratio)

    left_region = proj_x_smooth[:edge_w]
    right_region = proj_x_smooth[-edge_w:]
    top_region = proj_y_smooth[:edge_h]
    bottom_region = proj_y_smooth[-edge_h:]

    if len(left_region) == 0 or len(right_region) == 0:
        return None
    if len(top_region) == 0 or len(bottom_region) == 0:
        return None

    left = int(np.argmax(left_region))
    right = w - edge_w + int(np.argmax(right_region))
    top = int(np.argmax(top_region))
    bottom = h - edge_h + int(np.argmax(bottom_region))

    left += margin
    top += margin
    right -= margin
    bottom -= margin

    if right <= left or bottom <= top:
        return None

    bw = right - left
    bh = bottom - top
    side = min(bw, bh)
    cx = left + bw // 2
    cy = top + bh // 2
    x = cx - side // 2
    y = cy - side // 2

    return {
        'bbox': (x, y, side, side),
        'center': (cx, cy),
        'area': side * side,
        'corners': [
            [float(x), float(y)],
            [float(x + side), float(y)],
            [float(x + side), float(y + side)],
            [float(x), float(y + side)],
        ],
    }


def draw_detection(img, result, color=(0, 255, 0), thickness=2, show_info=True):
    """Draw detection result on image."""
    if result is None:
        return img
    x, y, w, h = result['bbox']
    cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
    cx, cy = result['center']
    cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)
    if show_info:
        cv2.putText(img, f"{w}x{h}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img
