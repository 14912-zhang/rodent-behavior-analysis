#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NOR Module - Multi-Object Zone Calibration Dialog (Circle + Rect + Drag)"""

import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QGroupBox, QScrollArea,
    QWidget, QSplitter, QDialogButtonBox, QComboBox,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QRadioButton, QButtonGroup
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap, QColor, QCursor

from .roi_manager import ZONE_COLORS, ZONE_HEX


class NORZoneDialog(QDialog):
    """Define N object zones (circle or rectangle), draggable, novel/familiar."""

    def __init__(self, video_paths, parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.current_index = 0
        self.original_image = None
        self.display_image = None
        self.zone_data = None
        # per-video zone lists: zones drawn on one video no longer auto-apply to others
        self._zones_by_video = [[] for _ in range(len(video_paths))]

        # drawing state
        self._drawing = False
        self._start_pt = None
        self._cur_pt = None

        # drag state
        self._dragging = False
        self._drag_zone_idx = -1
        self._drag_offset = (0, 0)

        self.setWindowTitle("NOR Zone Calibration (Multi-Object)")
        self.setMinimumSize(1100, 750)
        self._setup_ui()
        self._load_current_video()

    @property
    def _zones(self):
        """Zones for the currently displayed video (independent per video)."""
        return self._zones_by_video[self.current_index]

    def _setup_ui(self):
        layout = QHBoxLayout(self)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        self.image_label = QLabel()
        self.image_label.setMinimumSize(700, 550)
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self._on_mouse_press
        self.image_label.mouseMoveEvent = self._on_mouse_move
        self.image_label.mouseReleaseEvent = self._on_mouse_release
        left_layout.addWidget(self.image_label)
        self.status_label = QLabel("Draw zones on image. Drag existing zones to reposition.")
        self.status_label.setStyleSheet("color: #0284c7; font-weight: bold; padding: 5px;")
        left_layout.addWidget(self.status_label)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(10)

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

        obj_group = QGroupBox("New Object Zone")
        obj_layout = QVBoxLayout(obj_group)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name:"))
        self.name_edit = QLineEdit("Object_1")
        name_row.addWidget(self.name_edit)
        obj_layout.addLayout(name_row)

        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Type:"))
        self.type_combo = QComboBox()
        self.type_combo.addItems(["novel", "familiar"])
        type_row.addWidget(self.type_combo)
        obj_layout.addLayout(type_row)

        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("Shape:"))
        self.shape_group = QButtonGroup(self)
        self.radio_circle = QRadioButton("Circle")
        self.radio_circle.setChecked(True)
        self.radio_rect = QRadioButton("Rectangle")
        self.shape_group.addButton(self.radio_circle, 0)
        self.shape_group.addButton(self.radio_rect, 1)
        shape_row.addWidget(self.radio_circle)
        shape_row.addWidget(self.radio_rect)
        obj_layout.addLayout(shape_row)

        radius_row = QHBoxLayout()
        radius_row.addWidget(QLabel("Default Radius:"))
        self.radius_spin = QSpinBox()
        self.radius_spin.setRange(10, 500)
        self.radius_spin.setValue(60)
        radius_row.addWidget(self.radius_spin)
        obj_layout.addLayout(radius_row)

        self.btn_add_zone = QPushButton("Add Zone at Center")
        self.btn_add_zone.setStyleSheet(
            "QPushButton { background-color: #0284c7; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }")
        self.btn_add_zone.clicked.connect(self._add_zone_at_center)
        obj_layout.addWidget(self.btn_add_zone)
        right_layout.addWidget(obj_group)

        zone_list_group = QGroupBox("Defined Zones")
        zone_list_layout = QVBoxLayout(zone_list_group)
        self.zone_list = QListWidget()
        self.zone_list.setMaximumHeight(180)
        zone_list_layout.addWidget(self.zone_list)
        list_btn_row = QHBoxLayout()
        self.btn_remove_zone = QPushButton("Remove Selected")
        self.btn_remove_zone.clicked.connect(self._remove_selected_zone)
        list_btn_row.addWidget(self.btn_remove_zone)
        self.btn_clear_zones = QPushButton("Clear All")
        self.btn_clear_zones.clicked.connect(self._clear_zones)
        list_btn_row.addWidget(self.btn_clear_zones)
        zone_list_layout.addLayout(list_btn_row)
        right_layout.addWidget(zone_list_group)

        self.btn_apply_all = QPushButton("Apply Zones to All Videos")
        self.btn_apply_all.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #047857; }")
        self.btn_apply_all.clicked.connect(self._apply_zones_to_all)
        right_layout.addWidget(self.btn_apply_all)

        help_text = QLabel(
            "Instructions:\n"
            "1. Set name, type, shape\n"
            "2. Click+drag on image to draw\n"
            "   Circle: center + drag radius\n"
            "   Rect: drag corner to corner\n"
            "3. Drag existing zone to move it\n"
            "4. Click OK to confirm")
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
        right_scroll.setMinimumWidth(330)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_scroll)
        splitter.setSizes([700, 330])
        layout.addWidget(splitter)

    # --- Video navigation ---

    def _load_current_video(self):
        path = self.video_paths[self.current_index]
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            self.status_label.setText("Error: Cannot read video")
            return
        self.original_image = frame
        self.index_label.setText(f"{self.current_index + 1} / {len(self.video_paths)}")
        self.video_name_label.setText(os.path.basename(path))
        self._update_display()
        self._refresh_zone_list()
        n = len(self._zones)
        if n:
            self.status_label.setText(
                f"{os.path.basename(path)}: {n} zone(s) defined")
        else:
            self.status_label.setText(
                f"{os.path.basename(path)}: no zones yet - draw on image")

    def _prev_video(self):
        self.current_index = (self.current_index - 1) % len(self.video_paths)
        self._load_current_video()

    def _next_video(self):
        self.current_index = (self.current_index + 1) % len(self.video_paths)
        self._load_current_video()

    # --- Display ---

    def _update_display(self):
        if self.original_image is None:
            return
        display = self.original_image.copy()
        for i, z in enumerate(self._zones):
            color = ZONE_COLORS[i % len(ZONE_COLORS)]
            if z['shape'] == 'rect':
                x1, y1, x2, y2 = z['cx'], z['cy'], z['cx'] + z['width'], z['cy'] + z['height']
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                label = f"{z['name']} [{z['obj_type'][0].upper()}]"
                cv2.putText(display, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            else:
                cv2.circle(display, (z['cx'], z['cy']), z['radius'], color, 2)
                label = f"{z['name']} [{z['obj_type'][0].upper()}]"
                cv2.putText(display, label, (z['cx'] - 30, z['cy'] - z['radius'] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        # draw in-progress shape
        if self._drawing and self._start_pt and self._cur_pt:
            idx = len(self._zones)
            color = ZONE_COLORS[idx % len(ZONE_COLORS)]
            if self.radio_rect.isChecked():
                cv2.rectangle(display, self._start_pt, self._cur_pt, color, 1)
            else:
                dx = self._cur_pt[0] - self._start_pt[0]
                dy = self._cur_pt[1] - self._start_pt[1]
                r = int(np.sqrt(dx**2 + dy**2))
                cv2.circle(display, self._start_pt, r, color, 1)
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

    # --- Coordinate mapping ---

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

    # --- Hit testing for drag ---

    def _zone_hit_test(self, x, y):
        """Return index of zone containing (x,y), or -1."""
        for i in range(len(self._zones) - 1, -1, -1):
            z = self._zones[i]
            if z['shape'] == 'rect':
                x1, y1 = z['cx'], z['cy']
                x2, y2 = x1 + z['width'], y1 + z['height']
                if x1 <= x <= x2 and y1 <= y <= y2:
                    return i
            else:
                if np.sqrt((x - z['cx'])**2 + (y - z['cy'])**2) <= z['radius']:
                    return i
        return -1

    # --- Mouse events ---

    def _on_mouse_press(self, event):
        if event.button() != Qt.LeftButton:
            return
        coords = self._label_to_image_coords(event.pos())
        if not coords:
            return
        # check if clicking on existing zone -> start drag
        hit_idx = self._zone_hit_test(coords[0], coords[1])
        if hit_idx >= 0:
            self._dragging = True
            self._drag_zone_idx = hit_idx
            z = self._zones[hit_idx]
            if z['shape'] == 'rect':
                self._drag_offset = (coords[0] - z['cx'], coords[1] - z['cy'])
            else:
                self._drag_offset = (coords[0] - z['cx'], coords[1] - z['cy'])
            self.image_label.setCursor(QCursor(Qt.ClosedHandCursor))
            return
        # otherwise start drawing new shape
        self._drawing = True
        self._start_pt = coords
        self._cur_pt = coords

    def _on_mouse_move(self, event):
        coords = self._label_to_image_coords(event.pos())
        if not coords:
            return
        if self._dragging and self._drag_zone_idx >= 0:
            z = self._zones[self._drag_zone_idx]
            new_x = coords[0] - self._drag_offset[0]
            new_y = coords[1] - self._drag_offset[1]
            z['cx'] = max(0, new_x)
            z['cy'] = max(0, new_y)
            self._update_display()
        elif self._drawing and self._start_pt:
            self._cur_pt = coords
            self._update_display()
        else:
            # hover cursor feedback
            hit = self._zone_hit_test(coords[0], coords[1])
            if hit >= 0:
                self.image_label.setCursor(QCursor(Qt.OpenHandCursor))
            else:
                self.image_label.setCursor(QCursor(Qt.CrossCursor))

    def _on_mouse_release(self, event):
        if event.button() != Qt.LeftButton:
            return
        if self._dragging:
            self._dragging = False
            self._drag_zone_idx = -1
            self.image_label.setCursor(QCursor(Qt.CrossCursor))
            self._refresh_zone_list()
            self._update_display()
            return
        if self._drawing and self._start_pt:
            self._drawing = False
            end_pt = self._cur_pt if self._cur_pt else self._start_pt
            if self.radio_rect.isChecked():
                self._commit_rect(self._start_pt, end_pt)
            else:
                self._commit_circle(self._start_pt, end_pt)
            self._start_pt = None
            self._cur_pt = None
            self._update_display()

    # --- Zone creation ---

    def _commit_circle(self, center, end):
        dx = end[0] - center[0]
        dy = end[1] - center[1]
        radius = int(np.sqrt(dx**2 + dy**2))
        if radius < 5:
            radius = self.radius_spin.value()
        name = self._get_name()
        obj_type = self.type_combo.currentText()
        zone = {'name': name, 'obj_type': obj_type, 'shape': 'circle',
                'cx': center[0], 'cy': center[1], 'radius': radius}
        self._zones.append(zone)
        self._after_add(name, obj_type)

    def _commit_rect(self, start, end):
        x1 = min(start[0], end[0])
        y1 = min(start[1], end[1])
        x2 = max(start[0], end[0])
        y2 = max(start[1], end[1])
        w = x2 - x1
        h = y2 - y1
        if w < 5 or h < 5:
            s = self.radius_spin.value()
            w, h = s * 2, s * 2
            x1 = start[0] - s
            y1 = start[1] - s
        name = self._get_name()
        obj_type = self.type_combo.currentText()
        zone = {'name': name, 'obj_type': obj_type, 'shape': 'rect',
                'cx': x1, 'cy': y1, 'width': w, 'height': h}
        self._zones.append(zone)
        self._after_add(name, obj_type)

    def _add_zone_at_center(self):
        if self.original_image is None:
            return
        h, w = self.original_image.shape[:2]
        name = self._get_name()
        obj_type = self.type_combo.currentText()
        if self.radio_rect.isChecked():
            s = self.radius_spin.value()
            zone = {'name': name, 'obj_type': obj_type, 'shape': 'rect',
                    'cx': w // 2 - s, 'cy': h // 2 - s, 'width': s * 2, 'height': s * 2}
        else:
            zone = {'name': name, 'obj_type': obj_type, 'shape': 'circle',
                    'cx': w // 2, 'cy': h // 2, 'radius': self.radius_spin.value()}
        self._zones.append(zone)
        self._after_add(name, obj_type)
        self._update_display()

    def _get_name(self):
        name = self.name_edit.text().strip()
        if not name:
            name = f"Object_{len(self._zones) + 1}"
        return name

    def _after_add(self, name, obj_type):
        self._refresh_zone_list()
        self._update_display()
        self._auto_increment_name()
        self.status_label.setText(
            f"Added '{name}' ({obj_type}) - {len(self._zones)} zone(s) defined")

    def _auto_increment_name(self):
        current = self.name_edit.text().strip()
        if current.startswith("Object_"):
            try:
                num = int(current.split("_")[-1])
                self.name_edit.setText(f"Object_{num + 1}")
            except ValueError:
                pass

    # --- Zone list management ---

    def _refresh_zone_list(self):
        self.zone_list.clear()
        for i, z in enumerate(self._zones):
            color_hex = ZONE_HEX[i % len(ZONE_HEX)]
            if z['shape'] == 'rect':
                desc = (f"[{z['obj_type'].upper()}] {z['name']}  "
                        f"rect({z['cx']},{z['cy']}) {z['width']}x{z['height']}")
            else:
                desc = (f"[{z['obj_type'].upper()}] {z['name']}  "
                        f"circle({z['cx']},{z['cy']}) r={z['radius']}")
            item = QListWidgetItem(desc)
            item.setForeground(QColor(color_hex))
            self.zone_list.addItem(item)

    def _remove_selected_zone(self):
        row = self.zone_list.currentRow()
        if 0 <= row < len(self._zones):
            removed = self._zones.pop(row)
            self._refresh_zone_list()
            self._update_display()
            self.status_label.setText(f"Removed '{removed['name']}'")

    def _clear_zones(self):
        self._zones.clear()
        self._refresh_zone_list()
        self._update_display()
        self.status_label.setText("All zones cleared")

    def _apply_zones_to_all(self):
        """Copy current video's zones to every other video (optional convenience)."""
        if not self._zones:
            self.status_label.setText("No zones on current video to apply")
            return
        current = [dict(z) for z in self._zones]
        for i in range(len(self.video_paths)):
            if i != self.current_index:
                self._zones_by_video[i] = [dict(z) for z in current]
        self.status_label.setText(
            f"Applied {len(current)} zone(s) from current video to all other videos")

    # --- Accept ---

    def _on_accept(self):
        total = sum(len(zs) for zs in self._zones_by_video)
        if total == 0:
            QMessageBox.warning(self, "Warning", "Please define at least one object zone")
            return
        zone_data_by_video = {}
        for i, path in enumerate(self.video_paths):
            zones_out = []
            for zid, z in enumerate(self._zones_by_video[i]):
                d = {'zone_id': zid, 'name': z['name'], 'obj_type': z['obj_type'],
                     'shape': z['shape'], 'cx': z['cx'], 'cy': z['cy']}
                if z['shape'] == 'rect':
                    d['width'] = z['width']
                    d['height'] = z['height']
                else:
                    d['radius'] = z['radius']
                zones_out.append(d)
            zone_data_by_video[path] = {'zones': zones_out}
        self.zone_data = zone_data_by_video
        self.accept()

    def get_zone_data(self) -> dict:
        return self.zone_data
