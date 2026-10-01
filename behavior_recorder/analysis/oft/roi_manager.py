#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - ROI Manager (Grid, Hit-Testing, Perspective)"""

import cv2
import numpy as np
from typing import List, Optional, Tuple

from .arena_calibrator import ArenaHoughCalibrator


class OFTRoiManager:
    """Manages the open field arena ROI: square area, 4x4 grid, center zone."""

    CENTER_CELLS = [5, 6, 9, 10]

    def __init__(self):
        self.square_area: Optional[Tuple[int, int, int]] = None  # (x, y, side)
        self.grid_cells: List[Tuple[int, int, int, int]] = []
        self.center_cells: List[Tuple[int, int, int, int]] = []
        self.arena_corners: Optional[np.ndarray] = None
        self.arena_size_px: int = 650
        self.calibrator: Optional[ArenaHoughCalibrator] = None
        self.scale_cm_per_pixel: float = 1.0
        self.arena_size_cm: float = 40.0
        self.is_calibrated: bool = False

    def set_square_area(self, x: int, y: int, side: int):
        self.square_area = (x, y, side)
        self.is_calibrated = True
        self.create_grid_cells()

    def set_arena_corners(self, corners, arena_size_px=650):
        self.arena_corners = np.array(corners, dtype=np.float32)
        self.arena_size_px = arena_size_px
        self.calibrator = ArenaHoughCalibrator(arena_size=arena_size_px)
        self.calibrator.corners = self.arena_corners
        dst = np.array([
            [0, 0], [arena_size_px - 1, 0],
            [arena_size_px - 1, arena_size_px - 1], [0, arena_size_px - 1],
        ], dtype=np.float32)
        self.calibrator.M = cv2.getPerspectiveTransform(self.arena_corners, dst)
        self.calibrator.M_inv = np.linalg.inv(self.calibrator.M)
        bbox = self.calibrator.compute_bounding_square()
        if bbox:
            self.square_area = bbox
        self.is_calibrated = True
        self.create_grid_cells()

    def compute_scale(self, arena_size_cm: float):
        self.arena_size_cm = arena_size_cm
        if self.calibrator and self.calibrator.M is not None:
            self.scale_cm_per_pixel = arena_size_cm / self.arena_size_px
        elif self.square_area:
            _, _, side = self.square_area
            if side > 0:
                self.scale_cm_per_pixel = arena_size_cm / side

    def create_grid_cells(self):
        self.grid_cells = []
        self.center_cells = []
        if self.calibrator and self.calibrator.M is not None:
            self._create_grid_perspective()
        elif self.square_area:
            self._create_grid_traditional()

    def _create_grid_traditional(self):
        x, y, side = self.square_area
        cell_w = side // 4
        cell_h = side // 4
        for row in range(4):
            for col in range(4):
                cx = x + col * cell_w
                cy = y + row * cell_h
                self.grid_cells.append((cx, cy, cell_w, cell_h))
        for idx in self.CENTER_CELLS:
            self.center_cells.append(self.grid_cells[idx])

    def _create_grid_perspective(self):
        cell_size = self.arena_size_px // 4
        for row in range(4):
            for col in range(4):
                corr_x = col * cell_size
                corr_y = row * cell_size
                tl = self.calibrator.inv_transform_point((corr_x, corr_y))
                tr = self.calibrator.inv_transform_point((corr_x + cell_size, corr_y))
                br = self.calibrator.inv_transform_point((corr_x + cell_size, corr_y + cell_size))
                bl = self.calibrator.inv_transform_point((corr_x, corr_y + cell_size))
                xs = [tl[0], tr[0], br[0], bl[0]]
                ys = [tl[1], tr[1], br[1], bl[1]]
                self.grid_cells.append((int(min(xs)), int(min(ys)),
                                        int(max(xs) - min(xs)), int(max(ys) - min(ys))))
        for idx in self.CENTER_CELLS:
            self.center_cells.append(self.grid_cells[idx])

    def get_corrected_position(self, raw_position: Tuple[float, float]) -> Tuple[float, float]:
        if self.calibrator and self.calibrator.M is not None:
            return self.calibrator.transform_point(raw_position)
        return raw_position

    def is_in_square_area(self, point: Tuple[float, float]) -> bool:
        if self.calibrator and self.calibrator.M is not None:
            return self.calibrator.is_inside_arena(point)
        if self.square_area is None:
            return False
        x, y, side = self.square_area
        px, py = point
        return x <= px <= x + side and y <= py <= y + side

    def is_in_center_area(self, point: Tuple[float, float]) -> bool:
        if self.calibrator and self.calibrator.M is not None:
            cx, cy = self.calibrator.transform_point(point)
            cell_size = self.arena_size_px // 4
            return (cell_size <= cx <= 3 * cell_size and
                    cell_size <= cy <= 3 * cell_size)
        for cell in self.center_cells:
            cx, cy, cw, ch = cell
            if cx <= point[0] <= cx + cw and cy <= point[1] <= cy + ch:
                return True
        return False

    def draw_on_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.calibrator and self.calibrator.corners is not None:
            return self.calibrator.draw_overlay(frame.copy(), grid_divisions=4)
        if self.square_area is None:
            return frame
        img = frame.copy()
        x, y, side = self.square_area
        cv2.rectangle(img, (x, y), (x + side, y + side), (0, 255, 0), 2)
        cell_w = side // 4
        cell_h = side // 4
        for i in range(1, 4):
            cv2.line(img, (x + i * cell_w, y), (x + i * cell_w, y + side), (128, 128, 128), 1)
            cv2.line(img, (x, y + i * cell_h), (x + side, y + i * cell_h), (128, 128, 128), 1)
        for cell in self.center_cells:
            cx, cy, cw, ch = cell
            cv2.rectangle(img, (cx, cy), (cx + cw, cy + ch), (255, 100, 0), 2)
        cv2.putText(img, "CENTER", (x + side // 2 - 30, y + side // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)
        return img

    def to_dict(self) -> dict:
        corners_list = None
        if self.arena_corners is not None:
            corners_list = self.arena_corners.tolist()
        return {
            'square_area': self.square_area,
            'arena_corners': corners_list,
            'arena_size_px': self.arena_size_px,
            'arena_size_cm': self.arena_size_cm,
            'scale_cm_per_pixel': self.scale_cm_per_pixel,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'OFTRoiManager':
        mgr = cls()
        mgr.arena_size_cm = data.get('arena_size_cm', 40.0)
        mgr.arena_size_px = data.get('arena_size_px', 650)
        mgr.scale_cm_per_pixel = data.get('scale_cm_per_pixel', 1.0)
        corners = data.get('arena_corners')
        if corners:
            mgr.set_arena_corners(corners, mgr.arena_size_px)
        elif data.get('square_area'):
            x, y, side = data['square_area']
            mgr.set_square_area(x, y, side)
        mgr.compute_scale(mgr.arena_size_cm)
        return mgr
