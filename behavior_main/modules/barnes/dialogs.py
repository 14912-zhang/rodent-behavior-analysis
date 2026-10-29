#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Barnes Maze Module - ROI Calibration Dialog"""

import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QDoubleSpinBox, QSpinBox, QGroupBox, QScrollArea,
    QWidget, QSplitter, QDialogButtonBox, QMessageBox
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap

from .roi_manager import BarnesRoiManager


class BarnesRoiDialog(QDialog):
    """Interactive circular ROI calibration for Barnes Maze."""

    def __init__(self, video_paths, parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.current_index = 0
        self.roi_data = None  # current video's roi (transient)
        self.video_rois = {}  # per-video roi: {video_path: roi_dict}
        self.original_image = None
        self.display_image = None
        self._drawing = False
        self._center = None
        self._radius = 0
        self._two_click_mode = False
        self._pending_center = None

        self.setWindowTitle("Barnes Maze ROI Calibration")
        self.setMinimumSize(1100, 750)
        self._setup_ui()
        self._load_current_video()

    def _setup_ui(self):
        layout = QHBoxLayout(self)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        self.image_label = QLabel()
        self.image_label.setMinimumSize(750, 600)
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self._on_mouse_press
        self.image_label.mouseMoveEvent = self._on_mouse_move
        self.image_label.mouseReleaseEvent = self._on_mouse_release
        left_layout.addWidget(self.image_label)
        self.status_label = QLabel("Click center, drag to edge to define circle")
        self.status_label.setStyleSheet("color: #e94560; font-weight: bold; padding: 5px;")
        left_layout.addWidget(self.status_label)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(12)

        nav_group = QGroupBox("Video Navigation")
        nav_layout = QHBoxLayout(nav_group)
        btn_prev = QPushButton("Previous")
        btn_prev.clicked.connect(self._prev_video)
        nav_layout.addWidget(btn_prev)
        self.index_label = QLabel(f"1 / {len(self.video_paths)}")
        self.index_label.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.index_label)
        btn_next = QPushButton("Next")
        btn_next.clicked.connect(self._next_video)
        nav_layout.addWidget(btn_next)
        right_layout.addWidget(nav_group)

        self.video_name_label = QLabel(os.path.basename(self.video_paths[0]))
        self.video_name_label.setStyleSheet("color: #64748b; font-size: 11px;")
        self.video_name_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.video_name_label)

        detect_group = QGroupBox("Auto Detect")
        detect_layout = QVBoxLayout(detect_group)
        self.btn_auto = QPushButton("Auto Detect Disk")
        self.btn_auto.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #047857; }")
        self.btn_auto.clicked.connect(self._auto_detect)
        detect_layout.addWidget(self.btn_auto)
        right_layout.addWidget(detect_group)

        manual_group = QGroupBox("Manual Calibration")
        manual_layout = QVBoxLayout(manual_group)
        self.btn_two_click = QPushButton("Two-Click Circle")
        self.btn_two_click.setCheckable(True)
        self.btn_two_click.setStyleSheet(
            "QPushButton { background-color: #0ea5e9; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #0284c7; }")
        self.btn_two_click.toggled.connect(self._toggle_two_click)
        manual_layout.addWidget(self.btn_two_click)
        fine_grid = QGridLayout()
        fine_grid.addWidget(QLabel("Center X (px):"), 0, 0)
        self.spin_cx = QSpinBox()
        self.spin_cx.setRange(0, 100000)
        self.spin_cx.valueChanged.connect(self._on_fine_adjust)
        fine_grid.addWidget(self.spin_cx, 0, 1)
        fine_grid.addWidget(QLabel("Center Y (px):"), 1, 0)
        self.spin_cy = QSpinBox()
        self.spin_cy.setRange(0, 100000)
        self.spin_cy.valueChanged.connect(self._on_fine_adjust)
        fine_grid.addWidget(self.spin_cy, 1, 1)
        fine_grid.addWidget(QLabel("Radius (px):"), 2, 0)
        self.spin_r = QSpinBox()
        self.spin_r.setRange(0, 100000)
        self.spin_r.valueChanged.connect(self._on_fine_adjust)
        fine_grid.addWidget(self.spin_r, 2, 1)
        manual_layout.addLayout(fine_grid)
        manual_help = QLabel(
            "Two-Click: click the circle center, then\n"
            "click any point on its edge.\n"
            "Fine Adjust: nudge center/radius in pixels.")
        manual_help.setWordWrap(True)
        manual_help.setStyleSheet("color: #64748b; font-size: 11px;")
        manual_layout.addWidget(manual_help)
        right_layout.addWidget(manual_group)

        param_group = QGroupBox("Arena Parameters")
        param_layout = QGridLayout(param_group)
        param_layout.addWidget(QLabel("Disk Diameter (cm):"), 0, 0)
        self.diameter_spin = QDoubleSpinBox()
        self.diameter_spin.setRange(20.0, 300.0)
        self.diameter_spin.setValue(75.0)
        self.diameter_spin.setSingleStep(5.0)
        self.diameter_spin.valueChanged.connect(self._on_diameter_changed)
        param_layout.addWidget(self.diameter_spin, 0, 1)
        self.scale_label = QLabel("Scale: --")
        self.scale_label.setStyleSheet("color: #0284c7;")
        param_layout.addWidget(self.scale_label, 1, 0, 1, 2)
        right_layout.addWidget(param_group)

        self.btn_apply_all = QPushButton("Apply ROI to All Videos")
        self.btn_apply_all.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #047857; }")
        self.btn_apply_all.clicked.connect(self._apply_to_all)
        right_layout.addWidget(self.btn_apply_all)

        help_text = QLabel(
            "Instructions:\n"
            "1. Click at circle center\n"
            "2. Drag to edge to set radius\n"
            "3. Or use Auto Detect\n"
            "4. Set disk diameter (cm)\n"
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
        right_scroll.setMinimumWidth(320)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_scroll)
        splitter.setSizes([750, 320])
        layout.addWidget(splitter)

    def _load_current_video(self):
        path = self.video_paths[self.current_index]
        self._pending_center = None
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            self.status_label.setText("Error: Cannot read video")
            return
        self.original_image = frame
        self.index_label.setText(f"{self.current_index + 1} / {len(self.video_paths)}")
        self.video_name_label.setText(os.path.basename(path))
        # restore this video's own ROI (independent per video)
        saved = self.video_rois.get(path)
        if saved:
            self._center = saved.get('circle_center')
            self._radius = saved.get('circle_radius', 0)
            self.roi_data = saved
            self.diameter_spin.blockSignals(True)
            self.diameter_spin.setValue(saved.get('disk_diameter_cm', 75.0))
            self.diameter_spin.blockSignals(False)
            scale = saved.get('scale_cm_per_pixel', 0)
            self.scale_label.setText(f"Scale: {scale:.4f} cm/px" if scale else "Scale: --")
            self._sync_fine_adjust()
            self.status_label.setText(f"{os.path.basename(path)}: r={self._radius}px (saved)")
        else:
            self._center = None
            self._radius = 0
            self.roi_data = None
            self.scale_label.setText("Scale: --")
            self.status_label.setText(
                f"{os.path.basename(path)}: not calibrated - draw or auto-detect")
        self._update_display()

    def _update_display(self):
        if self.original_image is None:
            return
        display = self.original_image.copy()
        if self._center and self._radius > 0:
            cv2.circle(display, self._center, self._radius, (0, 255, 0), 2)
            cv2.circle(display, self._center, 3, (0, 0, 255), -1)
        if self._pending_center is not None:
            # center clicked, waiting for the edge click
            cv2.drawMarker(display, self._pending_center, (0, 165, 255),
                           cv2.MARKER_CROSS, 26, 2)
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

    def _toggle_two_click(self, checked):
        self._two_click_mode = checked
        self._pending_center = None
        if checked:
            self.status_label.setText("Two-Click: click the circle CENTER")

    def _apply_circle(self, center, radius):
        """Store the circle and rebuild roi_data/scale. Returns True on success."""
        if radius <= 10:
            return False
        diameter_cm = self.diameter_spin.value()
        scale = diameter_cm / (radius * 2)
        self._center = (int(center[0]), int(center[1]))
        self._radius = int(radius)
        self.roi_data = {
            'circle_center': self._center,
            'circle_radius': self._radius,
            'disk_diameter_cm': diameter_cm,
            'scale_cm_per_pixel': scale,
        }
        self._sync_fine_adjust()
        self.scale_label.setText(f"Scale: {scale:.4f} cm/px")
        return True

    def _sync_fine_adjust(self):
        if not self._center:
            return
        for spin, val in ((self.spin_cx, self._center[0]),
                          (self.spin_cy, self._center[1]),
                          (self.spin_r, self._radius)):
            spin.blockSignals(True)
            spin.setValue(int(val))
            spin.blockSignals(False)

    def _on_diameter_changed(self, _value=None):
        # The disk diameter belongs to the current video's ROI, so re-derive the
        # scale now instead of only on OK: otherwise the change is lost when the
        # user pages to the next video.
        if self._center and self._radius > 10:
            self._apply_circle(self._center, self._radius)

    def _on_fine_adjust(self, _value=None):
        if not self._center:
            return
        cx, cy, r = self.spin_cx.value(), self.spin_cy.value(), self.spin_r.value()
        if r <= 10:
            self.status_label.setText("Fine Adjust: radius too small (min 11 px)")
            self._sync_fine_adjust()
            return
        if self._apply_circle((cx, cy), r):
            self.status_label.setText(f"Circle: center=({cx}, {cy}) r={r}px")

    def _on_mouse_press(self, event):
        if self._two_click_mode and event.button() == Qt.LeftButton:
            coords = self._label_to_image_coords(event.pos())
            if coords:
                if self._pending_center is None:
                    self._pending_center = coords
                    self._center = coords
                    # keep the radius (shown as a preview) and the fine-adjust
                    # spins in step with the freshly clicked center
                    self._sync_fine_adjust()
                    self.status_label.setText("Two-Click: click the circle EDGE")
                    self._update_display()
                elif self._apply_circle(self._pending_center,
                                        int(np.hypot(coords[0] - self._pending_center[0],
                                                     coords[1] - self._pending_center[1]))):
                    self._two_click_mode = False
                    self._pending_center = None
                    self.btn_two_click.setChecked(False)
                    self.status_label.setText(
                        f"Circle: center={self._center} r={self._radius}px")
                else:
                    self.status_label.setText(
                        "Two-Click: radius too small - click farther from center")
            return
        if event.button() == Qt.LeftButton:
            coords = self._label_to_image_coords(event.pos())
            if coords:
                self._drawing = True
                self._center = coords
                self._radius = 0

    def _on_mouse_move(self, event):
        if self._drawing and self._center:
            coords = self._label_to_image_coords(event.pos())
            if coords:
                dx = coords[0] - self._center[0]
                dy = coords[1] - self._center[1]
                self._radius = int(np.sqrt(dx**2 + dy**2))
                self._update_display()

    def _on_mouse_release(self, event):
        if event.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            if self._center and self._apply_circle(self._center, self._radius):
                self.status_label.setText(f"Circle: center={self._center} r={self._radius}px")
            self._update_display()

    def _auto_detect(self):
        if self.original_image is None:
            return
        result = BarnesRoiManager.auto_detect_disk(self.original_image)
        if result:
            center, radius = result
            if self._apply_circle(center, radius):
                self.status_label.setText(f"Auto detected: center={self._center} r={self._radius}px")
        else:
            self.status_label.setText("Auto detection failed - draw manually")
        self._update_display()

    def _prev_video(self):
        self._save_current()
        self.current_index = (self.current_index - 1) % len(self.video_paths)
        self._load_current_video()

    def _next_video(self):
        self._save_current()
        self.current_index = (self.current_index + 1) % len(self.video_paths)
        self._load_current_video()

    def _save_current(self):
        if self.roi_data:
            self.video_rois[self.video_paths[self.current_index]] = dict(self.roi_data)

    def _apply_to_all(self):
        if not self.roi_data:
            self.status_label.setText("No ROI on current video to apply - draw or auto-detect first")
            return
        current = dict(self.roi_data)
        for path in self.video_paths:
            self.video_rois[path] = dict(current)
        self.status_label.setText(f"ROI applied to all {len(self.video_paths)} videos")

    def _on_accept(self):
        if self._pending_center is not None:
            # Two-click left mid-way: keep the clicked center (with the radius
            # in hand), or say so instead of dropping it silently.
            if self._radius > 10:
                self._apply_circle(self._pending_center, self._radius)
            else:
                QMessageBox.information(
                    self, "Two-Click incomplete",
                    "Click a point on the circle edge to set the radius - "
                    "a center click alone cannot define a circle.")
            self._pending_center = None
        if self.roi_data:
            self.roi_data['disk_diameter_cm'] = self.diameter_spin.value()
            if self._radius > 0:
                self.roi_data['scale_cm_per_pixel'] = (
                    self.diameter_spin.value() / (self._radius * 2))
        self._save_current()
        self.accept()

    def get_roi_data(self) -> dict:
        return self.roi_data

    def get_video_rois(self) -> dict:
        self._save_current()
        return self.video_rois
