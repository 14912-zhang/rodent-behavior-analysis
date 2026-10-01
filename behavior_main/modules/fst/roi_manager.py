# -*- coding: utf-8 -*-
"""ROI management for the FST module (multiple swim chambers per video).

Mirrors the TST module's manager: FST ROIs are **rectangles** drawn with the
TST-style rectangle tool. The motion detector is pixel-based (no mm/pixel
calibration), so no diameter / waterline fields are needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROI_HEX = [
    "#f472b6", "#38bdf8", "#34d399", "#fbbf24",
    "#a78bfa", "#f87171", "#60a5fa", "#facc15",
]

_ROI_HEX_TO_BGR = {
    "#f472b6": (182, 114, 244), "#38bdf8": (248, 189, 56), "#34d399": (153, 211, 52),
    "#fbbf24": (36, 191, 251), "#a78bfa": (250, 139, 167), "#f87171": (113, 113, 248),
    "#60a5fa": (250, 165, 96), "#facc15": (21, 204, 250),
}


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    if hex_color in _ROI_HEX_TO_BGR:
        return _ROI_HEX_TO_BGR[hex_color]
    hex_color = hex_color.lstrip("#")
    return (int(hex_color[4:6], 16), int(hex_color[2:4], 16), int(hex_color[0:2], 16))


def _to_rect_points(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Normalize any >=2-point ROI to a 4-corner rectangle polygon."""
    if len(points) < 2:
        return []
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


@dataclass
class FSTRoi:
    """One swim chamber, stored as a 4-corner rectangle polygon."""

    roi_id: int
    name: str
    points: List[Tuple[float, float]] = field(default_factory=list)
    color_hex: str = "#f472b6"

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        """(x1, y1, x2, y2) bounding box of the ROI."""
        xs = [float(p[0]) for p in self.points]
        ys = [float(p[1]) for p in self.points]
        return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))

    @property
    def polygon(self) -> np.ndarray:
        return np.asarray(self.points, dtype=np.int32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roi_id": self.roi_id,
            "name": self.name,
            "points": [[float(px), float(py)] for px, py in self.points],
        }


class FSTRoiManager:
    """Holds the rectangle ROIs for one video (pixel-based, no scale)."""

    def __init__(self) -> None:
        self.rois: List[FSTRoi] = []
        self.is_calibrated: bool = False

    def add_roi(self, name: str, points: List[Tuple[float, float]]) -> FSTRoi:
        rect_points = _to_rect_points(points)
        if not rect_points:
            raise ValueError("ROI needs at least 2 points")
        roi_id = len(self.rois) + 1
        if any(r.name == name for r in self.rois):
            name = f"{name}_{roi_id}"
        roi = FSTRoi(
            roi_id=roi_id,
            name=name,
            points=rect_points,
            color_hex=ROI_HEX[(roi_id - 1) % len(ROI_HEX)],
        )
        self.rois.append(roi)
        self.is_calibrated = True
        return roi

    def remove_roi(self, roi_id: int) -> None:
        self.rois = [r for r in self.rois if r.roi_id != roi_id]
        for i, r in enumerate(self.rois):
            r.roi_id = i + 1
            r.color_hex = ROI_HEX[i % len(ROI_HEX)]

    def clear(self) -> None:
        self.rois.clear()
        self.is_calibrated = False

    def get(self, roi_id: int) -> Optional[FSTRoi]:
        for r in self.rois:
            if r.roi_id == roi_id:
                return r
        return None

    def draw_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """Copy ``frame`` and draw every ROI rectangle + name label."""
        display = frame.copy()
        for roi in self.rois:
            x1, y1, x2, y2 = roi.rect
            color = _hex_to_bgr(roi.color_hex)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display, roi.name, (x1, max(10, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return display

    def to_dict(self) -> Dict[str, Any]:
        return {"rois": [r.to_dict() for r in self.rois]}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "FSTRoiManager":
        mgr = cls()
        if not isinstance(data, dict):
            return mgr
        for roi_item in data.get("rois", []) or []:
            if not isinstance(roi_item, dict):
                continue
            points = _to_rect_points(roi_item.get("points", []) or [])
            if not points:
                continue
            name = str(roi_item.get("name", f"ROI {len(mgr.rois) + 1}"))
            roi = mgr.add_roi(name, points)
            rid = roi_item.get("roi_id")
            if isinstance(rid, int):
                roi.roi_id = rid
        mgr.is_calibrated = len(mgr.rois) > 0
        return mgr
