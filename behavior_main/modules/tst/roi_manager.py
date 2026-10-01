# -*- coding: utf-8 -*-
"""ROI management for the TST module (multiple suspension chambers per video).

A TST video can contain several chambers (one mouse each). Each chamber is one
polygon ROI. ROIs are stored per video in the widget (NOR-style), and the
mm/pixel scale converts optical-flow pixels to mm/s inside the trackers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROI_HEX = [
    "#e53e3e", "#3182ce", "#38a169", "#dd6b20", "#805ad5",
    "#d53f8c", "#2b6cb0", "#975a16",
]

_ROI_HEX_TO_BGR = {
    "#e53e3e": (78, 62, 229), "#3182ce": (206, 130, 49), "#38a169": (105, 161, 56),
    "#dd6b20": (32, 107, 221), "#805ad5": (213, 90, 128), "#d53f8c": (140, 63, 213),
    "#2b6cb0": (176, 108, 43), "#975a16": (22, 90, 151),
}


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    if hex_color in _ROI_HEX_TO_BGR:
        return _ROI_HEX_TO_BGR[hex_color]
    hex_color = hex_color.lstrip("#")
    return (int(hex_color[4:6], 16), int(hex_color[2:4], 16), int(hex_color[0:2], 16))


@dataclass
class TSTRoi:
    """One suspension-chamber polygon."""

    roi_id: int
    name: str
    points: List[Tuple[float, float]] = field(default_factory=list)
    color_hex: str = "#e53e3e"
    gray_threshold: Optional[float] = None  # per-ROI override; None -> global

    @property
    def polygon(self) -> np.ndarray:
        return np.asarray(self.points, dtype=np.int32)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "roi_id": self.roi_id,
            "name": self.name,
            "points": [[float(px), float(py)] for px, py in self.points],
        }
        if self.gray_threshold is not None:
            d["gray_threshold"] = float(self.gray_threshold)
        return d


class TSTRoiManager:
    """Holds the list of polygon ROIs plus the mm/pixel scale for one video."""

    def __init__(self) -> None:
        self.rois: List[TSTRoi] = []
        self.pixel_to_mm: float = 1.0
        self.is_calibrated: bool = False

    def add_roi(self, name: str, points: List[Tuple[float, float]]) -> TSTRoi:
        roi_id = len(self.rois) + 1
        if any(r.name == name for r in self.rois):
            name = f"{name}_{roi_id}"
        roi = TSTRoi(
            roi_id=roi_id,
            name=name,
            points=[(float(px), float(py)) for px, py in points],
            color_hex=ROI_HEX[(roi_id - 1) % len(ROI_HEX)],
        )
        self.rois.append(roi)
        return roi

    def remove_roi(self, roi_id: int) -> None:
        self.rois = [r for r in self.rois if r.roi_id != roi_id]
        for i, r in enumerate(self.rois):
            r.roi_id = i + 1
            r.color_hex = ROI_HEX[i % len(ROI_HEX)]

    def clear(self) -> None:
        self.rois.clear()
        self.is_calibrated = False

    def draw_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """Copy ``frame`` and draw every ROI polygon + name label."""
        display = frame.copy()
        for roi in self.rois:
            if len(roi.points) < 3:
                continue
            color = _hex_to_bgr(roi.color_hex)
            cv2.polylines(display, [roi.polygon], isClosed=True, color=color, thickness=2)
            xs = [float(p[0]) for p in roi.points]
            ys = [float(p[1]) for p in roi.points]
            label_x = int(min(xs))
            label_y = int(min(ys)) - 6
            cv2.putText(
                display, roi.name, (label_x, max(10, label_y)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )
        return display

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pixel_to_mm": float(self.pixel_to_mm),
            "rois": [r.to_dict() for r in self.rois],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TSTRoiManager":
        mgr = cls()
        if not isinstance(data, dict):
            return mgr
        mgr.pixel_to_mm = float(data.get("pixel_to_mm", 1.0) or 1.0)
        for roi_item in data.get("rois", []) or []:
            if not isinstance(roi_item, dict):
                continue
            points = roi_item.get("points", []) or []
            if len(points) < 3:
                continue
            name = str(roi_item.get("name", f"ROI {len(mgr.rois) + 1}"))
            roi = mgr.add_roi(name, points)
            thr = roi_item.get("gray_threshold")
            if thr is not None:
                try:
                    roi.gray_threshold = float(thr)
                except (TypeError, ValueError):
                    pass
        mgr.is_calibrated = len(mgr.rois) > 0
        return mgr
