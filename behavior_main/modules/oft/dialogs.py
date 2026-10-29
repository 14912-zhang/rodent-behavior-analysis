#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - ROI Calibration Dialog"""

import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QSpinBox, QDoubleSpinBox, QGroupBox, QScrollArea,
    QWidget, QSplitter, QSlider, QComboBox, QDialogButtonBox
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap

from .roi_manager import OFTRoiManager
from .auto_roi import detect_open_field, draw_detection
from .arena_calibrator import ArenaHoughCalibrator


class OFTRoiDialog(QDialog):
    """Interactive ROI calibration for Open Field Test."""

    def __init__(self, video_paths, parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.current_index = 0
        self.video_rois = {}
        self.original_image = None
        self.display_image = None
        self._drawing = False
        self._draw_start = None
        self._draw_end = None
        self._temp_roi = None
        self._corner_capture = False
        self._manual_corners = []  # pixel coords, clicked TL, TR, BR, BL

        self.setWindowTitle("OFT ROI Calibration")
        self.setMinimumSize(1200, 800)
        self._setup_ui()
        self._load_current_video()

    def _setup_ui(self):
        layout = QHBoxLayout(self)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        self.image_label = QLabel()
        self.image_label.setMinimumSize(800, 650)
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self._on_mouse_press
        self.image_label.mouseMoveEvent = self._on_mouse_move
        self.image_label.mouseReleaseEvent = self._on_mouse_release
        left_layout.addWidget(self.image_label)

        self.status_label = QLabel("Draw a square around the arena, or use Auto Detect")
        self.status_label.setStyleSheet("color: #e94560; font-weight: bold; padding: 5px;")
        left_layout.addWidget(self.status_label)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(12)

        nav_group = QGroupBox("Video Navigation")
        nav_layout = QHBoxLayout(nav_group)
        self.btn_prev = QPushButton("Previous")
        self.btn_prev.clicked.connect(self._prev_video)
        nav_layout.addWidget(self.btn_prev)
        self.index_label = QLabel(f"1 / {len(self.video_paths)}")
        self.index_label.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.index_label)
        self.btn_next = QPushButton("Next")
        self.btn_next.clicked.connect(self._next_video)
        nav_layout.addWidget(self.btn_next)
        right_layout.addWidget(nav_group)

        self.video_name_label = QLabel(os.path.basename(self.video_paths[0]))
        self.video_name_label.setStyleSheet("color: #64748b; font-size: 11px;")
        self.video_name_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.video_name_label)

        detect_group = QGroupBox("Auto Detect (Projection)")
        detect_layout = QGridLayout(detect_group)
        detect_layout.addWidget(QLabel("Edge Ratio:"), 0, 0)
        self.edge_ratio_spin = QDoubleSpinBox()
        self.edge_ratio_spin.setRange(0.05, 0.5)
        self.edge_ratio_spin.setValue(0.25)
        self.edge_ratio_spin.setSingleStep(0.05)
        detect_layout.addWidget(self.edge_ratio_spin, 0, 1)
        detect_layout.addWidget(QLabel("Margin:"), 1, 0)
        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 30)
        self.margin_spin.setValue(3)
        detect_layout.addWidget(self.margin_spin, 1, 1)
        detect_layout.addWidget(QLabel("Sigma:"), 2, 0)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(1.0, 20.0)
        self.sigma_spin.setValue(5.0)
        self.sigma_spin.setSingleStep(1.0)
        detect_layout.addWidget(self.sigma_spin, 2, 1)
        self.btn_auto_detect = QPushButton("Auto Detect Arena")
        self.btn_auto_detect.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #047857; }")
        self.btn_auto_detect.clicked.connect(self._auto_detect)
        detect_layout.addWidget(self.btn_auto_detect, 3, 0, 1, 2)
        right_layout.addWidget(detect_group)

        hough_group = QGroupBox("Perspective Correction (Hough)")
        hough_layout = QVBoxLayout(hough_group)
        self.btn_hough = QPushButton("Detect Corners (Hough)")
        self.btn_hough.setStyleSheet(
            "QPushButton { background-color: #fbbf24; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #f59e0b; }")
        self.btn_hough.clicked.connect(self._hough_detect)
        hough_layout.addWidget(self.btn_hough)
        right_layout.addWidget(hough_group)

        manual_group = QGroupBox("Manual Calibration (4 Corners)")
        manual_layout = QVBoxLayout(manual_group)
        self.btn_mark_corners = QPushButton("Mark 4 Corners")
        self.btn_mark_corners.setStyleSheet(
            "QPushButton { background-color: #0ea5e9; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #0284c7; }")
        self.btn_mark_corners.clicked.connect(self._start_corner_capture)
        manual_layout.addWidget(self.btn_mark_corners)
        manual_help = QLabel(
            "Click the arena corners in order:\n"
            "Top-Left, Top-Right, Bottom-Right, Bottom-Left.\n"
            "Builds the same perspective calibration as\n"
            "Hough detect, but from your clicks.")
        manual_help.setWordWrap(True)
        manual_help.setStyleSheet("color: #64748b; font-size: 11px;")
        manual_layout.addWidget(manual_help)
        right_layout.addWidget(manual_group)

        param_group = QGroupBox("Arena Parameters")
        param_layout = QGridLayout(param_group)
        param_layout.addWidget(QLabel("Arena Size (cm):"), 0, 0)
        self.arena_size_spin = QDoubleSpinBox()
        self.arena_size_spin.setRange(10.0, 200.0)
        self.arena_size_spin.setValue(40.0)
        self.arena_size_spin.setSingleStep(5.0)
        param_layout.addWidget(self.arena_size_spin, 0, 1)
        self.scale_label = QLabel("Scale: --")
        self.scale_label.setStyleSheet("color: #0284c7;")
        param_layout.addWidget(self.scale_label, 1, 0, 1, 2)
        right_layout.addWidget(param_group)

        apply_btn = QPushButton("Apply ROI to All Videos")
        apply_btn.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; "
            "border: none; border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #047857; }")
        apply_btn.clicked.connect(self._apply_to_all)
        right_layout.addWidget(apply_btn)

        help_text = QLabel(
            "Instructions:\n"
            "1. Draw a square on the image (click & drag)\n"
            "2. Or use Auto Detect / Hough Detect\n"
            "3. Set arena physical size (cm)\n"
            "4. Apply to all videos if same setup\n"
            "5. Click OK to confirm")
        help_text.setWordWrap(True)
        help_text.setStyleSheet("color: #64748b; font-size: 11px;")
        right_layout.addWidget(help_text)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        right_layout.addWidget(button_box)
        right_layout.addStretch()

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setWidget(right_widget)
        right_scroll.setMinimumWidth(350)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_scroll)
        splitter.setSizes([800, 350])
        layout.addWidget(splitter)

    def _load_current_video(self):
        path = self.video_paths[self.current_index]
        self._corner_capture = False
        self._manual_corners = []
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            self.status_label.setText("Error: Cannot read video frame")
            return
        self.original_image = frame
        self.index_label.setText(f"{self.current_index + 1} / {len(self.video_paths)}")
        self.video_name_label.setText(os.path.basename(path))
        self._temp_roi = self.video_rois.get(path)
        self._update_display()

    def _update_display(self):
        if self.original_image is None:
            return
        display = self.original_image.copy()
        if self._temp_roi:
            mgr = OFTRoiManager.from_dict(self._temp_roi)
            display = mgr.draw_on_frame(display)
        if self._corner_capture and self._manual_corners:
            pts = np.array(self._manual_corners, dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(display, [pts], len(pts) == 4, (0, 255, 255), 2)
            for i, pt in enumerate(self._manual_corners):
                cv2.circle(display, pt, 6, (0, 0, 255), -1)
                cv2.putText(display, self.CORNER_LABELS[i], (pt[0] + 8, pt[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if self._drawing and self._draw_start and self._draw_end:
            x1, y1 = self._draw_start
            x2, y2 = self._draw_end
            side = max(abs(x2 - x1), abs(y2 - y1))
            cv2.rectangle(display, (x1, y1), (x1 + side, y1 + side), (0, 255, 255), 2)
        self._show_image(display)

    def _show_image(self, img):
        h, w, ch = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        label_size = self.image_label.size()
        scaled = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)
        self.display_image = img

    def _label_to_image_coords(self, pos):
        if self.display_image is None or self.image_label.pixmap() is None:
            return None
        pixmap = self.image_label.pixmap()
        img_h, img_w = self.display_image.shape[:2]
        scale_x = img_w / pixmap.width()
        scale_y = img_h / pixmap.height()
        offset_x = (self.image_label.width() - pixmap.width()) // 2
        offset_y = (self.image_label.height() - pixmap.height()) // 2
        x = int((pos.x() - offset_x) * scale_x)
        y = int((pos.y() - offset_y) * scale_y)
        if 0 <= x < img_w and 0 <= y < img_h:
            return (x, y)
        return None

    CORNER_STEPS = [
        "Click TOP-LEFT corner",
        "Click TOP-RIGHT corner",
        "Click BOTTOM-RIGHT corner",
        "Click BOTTOM-LEFT corner",
    ]
    CORNER_LABELS = ["TL", "TR", "BR", "BL"]

    def _start_corner_capture(self):
        """Manual perspective calibration: click the 4 arena corners."""
        self._corner_capture = True
        self._manual_corners = []
        self.status_label.setText("Manual corners: " + self.CORNER_STEPS[0])
        self._update_display()

    def _finish_corner_capture(self):
        corners = [[float(x), float(y)] for x, y in self._manual_corners]
        area = self._quad_area(corners)
        if area < 100:
            self._manual_corners = []
            self.status_label.setText(
                "Manual corners: quad too small/degenerate - " + self.CORNER_STEPS[0])
            return
        arena_cm = self.arena_size_spin.value()
        mgr = OFTRoiManager()
        mgr.set_arena_corners(corners, arena_size_px=650)
        self._temp_roi = mgr.to_dict()
        self._temp_roi['arena_size_cm'] = arena_cm
        self._temp_roi['scale_cm_per_pixel'] = arena_cm / 650.0
        self._corner_capture = False
        self.status_label.setText(f"Manual corners set ({int(area)} px area)")
        self._update_scale_label()
        self._update_display()

    @staticmethod
    def _quad_area(corners):
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return 0.5 * abs(
            sum(xs[i] * ys[(i + 1) % 4] - xs[(i + 1) % 4] * ys[i] for i in range(4)))

    def _on_mouse_press(self, event):
        if self._corner_capture and event.button() == Qt.LeftButton:
            coords = self._label_to_image_coords(event.pos())
            if coords:
                self._manual_corners.append(coords)
                if len(self._manual_corners) >= 4:
                    self._finish_corner_capture()
                else:
                    self.status_label.setText(
                        "Manual corners: " + self.CORNER_STEPS[len(self._manual_corners)])
                self._update_display()
            return
        if event.button() == Qt.LeftButton:
            coords = self._label_to_image_coords(event.pos())
            if coords:
                self._drawing = True
                self._draw_start = coords
                self._draw_end = coords

    def _on_mouse_move(self, event):
        if self._drawing:
            coords = self._label_to_image_coords(event.pos())
            if coords:
                self._draw_end = coords
                self._update_display()

    def _on_mouse_release(self, event):
        if event.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            coords = self._label_to_image_coords(event.pos())
            if coords and self._draw_start:
                x1, y1 = self._draw_start
                x2, y2 = coords
                side = max(abs(x2 - x1), abs(y2 - y1))
                if side > 20:
                    self._temp_roi = {
                        'square_area': (min(x1, x2), min(y1, y2), side),
                        'arena_corners': None,
                        'arena_size_px': 650,
                        'arena_size_cm': self.arena_size_spin.value(),
                        'scale_cm_per_pixel': self.arena_size_spin.value() / side,
                    }
                    self.status_label.setText(f"ROI set: {side}px ({self.arena_size_spin.value()}cm)")
                    self._update_scale_label()
            self._draw_start = None
            self._draw_end = None
            self._update_display()

    def _auto_detect(self):
        if self.original_image is None:
            return
        result = detect_open_field(
            self.original_image,
            edge_ratio=self.edge_ratio_spin.value(),
            margin=self.margin_spin.value(),
            sigma=self.sigma_spin.value())
        if result:
            x, y, w, h = result['bbox']
            arena_cm = self.arena_size_spin.value()
            self._temp_roi = {
                'square_area': (x, y, w),
                'arena_corners': result['corners'],
                'arena_size_px': 650,
                'arena_size_cm': arena_cm,
                'scale_cm_per_pixel': arena_cm / w if w > 0 else 1.0,
            }
            self.status_label.setText(f"Auto detected: {w}px ({arena_cm}cm)")
            self._update_scale_label()
        else:
            self.status_label.setText("Detection failed - try adjusting parameters")
        self._update_display()

    def _hough_detect(self):
        if self.original_image is None:
            return
        calibrator = ArenaHoughCalibrator()
        if calibrator.calibrate_from_frame(self.original_image):
            bbox = calibrator.compute_bounding_square()
            arena_cm = self.arena_size_spin.value()
            self._temp_roi = {
                'square_area': bbox,
                'arena_corners': calibrator.corners.tolist(),
                'arena_size_px': calibrator.arena_size,
                'arena_size_cm': arena_cm,
                'scale_cm_per_pixel': arena_cm / calibrator.arena_size,
            }
            self.status_label.setText(f"Hough detected: {bbox[2]}px ({arena_cm}cm)")
            self._update_scale_label()
        else:
            self.status_label.setText("Hough detection failed - try Auto Detect instead")
        self._update_display()

    def _update_scale_label(self):
        if self._temp_roi:
            scale = self._temp_roi.get('scale_cm_per_pixel', 0)
            self.scale_label.setText(f"Scale: {scale:.4f} cm/px")

    def _apply_to_all(self):
        if not self._temp_roi:
            self.status_label.setText("No ROI to apply - detect or draw first")
            return
        for path in self.video_paths:
            self.video_rois[path] = dict(self._temp_roi)
        self.status_label.setText(f"ROI applied to all {len(self.video_paths)} videos")

    def _prev_video(self):
        self._save_current()
        self.current_index = (self.current_index - 1) % len(self.video_paths)
        self._load_current_video()

    def _next_video(self):
        self._save_current()
        self.current_index = (self.current_index + 1) % len(self.video_paths)
        self._load_current_video()

    def _save_current(self):
        if self._temp_roi:
            self.video_rois[self.video_paths[self.current_index]] = self._temp_roi

    def _on_accept(self):
        self._save_current()
        self.accept()

    def get_video_rois(self) -> dict:
        return self.video_rois
