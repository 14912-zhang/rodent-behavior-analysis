# -*- coding: utf-8 -*-
"""TST Module - Rectangle ROI Calibration Dialog (draw + drag-to-move).

Each video can contain several suspension chambers (one mouse each). Draw a
rectangle around each chamber by left-dragging; drag an existing rectangle to
move it; right-click cancels an in-progress rectangle. ROIs are stored as
4-corner polygons so the rest of the module (ROI masks, per-ROI gray-threshold
sliders, trackers) works unchanged. A per-video mm/pixel scale feeds the
flow-based mm/s units inside the trackers.
"""

import os

import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QDoubleSpinBox, QGroupBox, QWidget, QMessageBox, QListWidget,
    QListWidgetItem, QDialogButtonBox,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap, QCursor

from .roi_manager import ROI_HEX, _hex_to_bgr

_MIN_RECT = 5  # min rectangle width/height (px) accepted when drawing


class TSTRoiDialog(QDialog):
    """Define multiple rectangle ROIs per video plus the mm/pixel scale."""

    def __init__(self, video_paths, parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.current_index = 0
        self.original_image = None
        self.display_image = None
        self.roi_data = None

        # per-video state
        self._rois_by_video = [[] for _ in range(len(video_paths))]
        self._pixel_to_mm_by_video = [1.0 for _ in range(len(video_paths))]

        # rectangle-in-progress (current video only)
        self._drawing = False
        self._start_pt = None
        self._cur_pt = None
        # dragging an existing rectangle
        self._dragging = False
        self._drag_roi_idx = -1
        self._drag_anchor = None
        self._drag_start_rect = None

        self.setWindowTitle("TST ROI Calibration (Rectangle, Movable)")
        self.setMinimumSize(1100, 750)
        self._setup_ui()
        self._load_current_video()

    @property
    def _rois(self):
        return self._rois_by_video[self.current_index]

    @property
    def _next_roi_name(self):
        return f"ROI {len(self._rois) + 1}"

    # ------------------------------------------------------------------ UI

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
        self.status_label = QLabel(
            "Drag on empty area to draw a rectangle around each chamber. "
            "Drag an existing rectangle to move it. Right-click cancels.")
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

        draw_group = QGroupBox("ROI Drawing (Rectangle)")
        draw_layout = QVBoxLayout(draw_group)
        btn_delete_last = QPushButton("Delete Last ROI")
        btn_delete_last.clicked.connect(self._delete_last_roi)
        draw_layout.addWidget(btn_delete_last)
        btn_clear_all = QPushButton("Clear All ROIs")
        btn_clear_all.clicked.connect(self._clear_all_rois)
        draw_layout.addWidget(btn_clear_all)
        right_layout.addWidget(draw_group)

        scale_group = QGroupBox("Scale")
        scale_layout = QHBoxLayout(scale_group)
        scale_layout.addWidget(QLabel("mm per pixel:"))
        self.pixel_to_mm_spin = QDoubleSpinBox()
        self.pixel_to_mm_spin.setRange(0.001, 1000.0)
        self.pixel_to_mm_spin.setDecimals(4)
        self.pixel_to_mm_spin.setValue(1.0)
        self.pixel_to_mm_spin.valueChanged.connect(self._on_pixel_to_mm_changed)
        scale_layout.addWidget(self.pixel_to_mm_spin)
        scale_layout.addStretch()
        right_layout.addWidget(scale_group)

        apply_group = QGroupBox("Batch")
        apply_layout = QVBoxLayout(apply_group)
        btn_apply_all = QPushButton("Apply ROIs to All Videos")
        btn_apply_all.clicked.connect(self._apply_to_all)
        apply_layout.addWidget(btn_apply_all)
        right_layout.addWidget(apply_group)

        roi_list_group = QGroupBox("Current Video ROIs")
        roi_list_layout = QVBoxLayout(roi_list_group)
        self.roi_list = QListWidget()
        self.roi_list.itemClicked.connect(self._on_roi_list_click)
        roi_list_layout.addWidget(self.roi_list)
        right_layout.addWidget(roi_list_group)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("OK")
        buttons.button(QDialogButtonBox.Cancel).setText("Cancel")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        right_layout.addWidget(buttons)

        right_layout.addStretch()
        layout.addWidget(left_widget, 3)
        layout.addWidget(right_widget, 1)

    # ------------------------------------------------------------ navigation

    def _load_current_video(self):
        path = self.video_paths[self.current_index]
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        if ret:
            self.original_image = frame
        else:
            self.original_image = np.zeros((480, 640, 3), dtype=np.uint8)
        self._reset_drawing_state()
        self.index_label.setText(f"{self.current_index + 1} / {len(self.video_paths)}")
        self.video_name_label.setText(os.path.basename(path))
        self.pixel_to_mm_spin.blockSignals(True)
        self.pixel_to_mm_spin.setValue(self._pixel_to_mm_by_video[self.current_index])
        self.pixel_to_mm_spin.blockSignals(False)
        self._update_display()
        self._refresh_roi_list()
        self.status_label.setText(
            f"{os.path.basename(path)}: {len(self._rois)} ROI(s). "
            f"Drag a rectangle around each chamber."
        )

    def _prev_video(self):
        self.current_index = (self.current_index - 1) % len(self.video_paths)
        self._load_current_video()

    def _next_video(self):
        self.current_index = (self.current_index + 1) % len(self.video_paths)
        self._load_current_video()

    # --------------------------------------------------------------- display

    def _update_display(self):
        if self.original_image is None:
            return
        display = self.original_image.copy()
        for i, roi in enumerate(self._rois):
            color = _hex_to_bgr(ROI_HEX[i % len(ROI_HEX)])
            x1, y1, x2, y2 = self._rect_of(roi)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display, roi['name'], (x1, max(10, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        # rectangle in progress
        if self._drawing and self._start_pt and self._cur_pt:
            color = _hex_to_bgr(ROI_HEX[len(self._rois) % len(ROI_HEX)])
            cv2.rectangle(display, self._start_pt, self._cur_pt, color, 1)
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

    # ------------------------------------------------------------- rect utils

    @staticmethod
    def _rect_of(roi):
        """(x1, y1, x2, y2) of a ROI's 4 corner points (normalized)."""
        xs = [float(p[0]) for p in roi['points']]
        ys = [float(p[1]) for p in roi['points']]
        return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))

    @staticmethod
    def _set_roi_rect(roi, x1, y1, x2, y2):
        roi['points'] = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    def _commit_rect(self, x1, y1, x2, y2):
        self._rois.append({
            'name': self._next_roi_name,
            'points': [(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
        })

    def _roi_hit_test(self, x, y):
        """Index of the topmost ROI containing (x, y), or -1."""
        for i in range(len(self._rois) - 1, -1, -1):
            rx1, ry1, rx2, ry2 = self._rect_of(self._rois[i])
            if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                return i
        return -1

    def _reset_drawing_state(self):
        self._drawing = False
        self._start_pt = None
        self._cur_pt = None
        self._dragging = False
        self._drag_roi_idx = -1
        self._drag_anchor = None
        self._drag_start_rect = None

    # ----------------------------------------------------------- mouse events

    def _on_mouse_press(self, event):
        if event.button() == Qt.RightButton:
            # cancel in-progress rectangle
            self._drawing = False
            self._start_pt = None
            self._cur_pt = None
            self._update_display()
            return
        if event.button() != Qt.LeftButton:
            return
        coords = self._label_to_image_coords(event.pos())
        if not coords:
            return
        hit_idx = self._roi_hit_test(coords[0], coords[1])
        if hit_idx >= 0:
            self._dragging = True
            self._drag_roi_idx = hit_idx
            self._drag_anchor = coords
            self._drag_start_rect = self._rect_of(self._rois[hit_idx])
            self.image_label.setCursor(QCursor(Qt.ClosedHandCursor))
        else:
            self._drawing = True
            self._start_pt = coords
            self._cur_pt = coords
        self._update_display()

    def _on_mouse_move(self, event):
        coords = self._label_to_image_coords(event.pos())
        if not coords:
            return
        if self._dragging and self._drag_roi_idx >= 0:
            start_rect = self._drag_start_rect or (0, 0, 0, 0)
            anchor = self._drag_anchor or coords
            dx = coords[0] - anchor[0]
            dy = coords[1] - anchor[1]
            img_h, img_w = self.original_image.shape[:2]
            x1 = max(0, min(start_rect[0] + dx, img_w - 1))
            y1 = max(0, min(start_rect[1] + dy, img_h - 1))
            x2 = max(0, min(start_rect[2] + dx, img_w - 1))
            y2 = max(0, min(start_rect[3] + dy, img_h - 1))
            self._set_roi_rect(self._rois[self._drag_roi_idx], x1, y1, x2, y2)
            self._update_display()
        elif self._drawing:
            self._cur_pt = coords
            self._update_display()

    def _on_mouse_release(self, event):
        if self._drawing:
            if self._start_pt and self._cur_pt:
                x1, y1 = self._start_pt
                x2, y2 = self._cur_pt
                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1
                if (x2 - x1) >= _MIN_RECT and (y2 - y1) >= _MIN_RECT:
                    self._commit_rect(x1, y1, x2, y2)
                    self._refresh_roi_list()
                    self.status_label.setText(
                        f"{len(self._rois)} ROI(s). Drag the next rectangle or close.")
            self._drawing = False
            self._start_pt = None
            self._cur_pt = None
            self._update_display()
        elif self._dragging:
            self._dragging = False
            self._drag_roi_idx = -1
            self._drag_anchor = None
            self._drag_start_rect = None
            self.image_label.setCursor(QCursor(Qt.ArrowCursor))
            self._refresh_roi_list()

    # -------------------------------------------------------- ROI actions

    def _delete_last_roi(self):
        if self._rois:
            self._rois.pop()
            self._update_display()
            self._refresh_roi_list()

    def _clear_all_rois(self):
        self._rois.clear()
        self._reset_drawing_state()
        self._update_display()
        self._refresh_roi_list()

    def _on_roi_list_click(self, item):
        try:
            idx = int(item.text().split(":")[0].strip().split()[-1]) - 1
            roi = self._rois[idx]
            w = self._rect_of(roi)[2] - self._rect_of(roi)[0]
            h = self._rect_of(roi)[3] - self._rect_of(roi)[1]
            self.status_label.setText(f"Selected {roi['name']} ({w}x{h} px).")
        except Exception:
            pass

    # -------------------------------------------------------------- scale / batch

    def _on_pixel_to_mm_changed(self, value):
        self._pixel_to_mm_by_video[self.current_index] = float(value)

    def _apply_to_all(self):
        if not self._rois:
            self.status_label.setText("No ROIs on the current video to copy.")
            return
        template_rois = [dict(r) for r in self._rois]
        template_scale = self._pixel_to_mm_by_video[self.current_index]
        for i in range(len(self.video_paths)):
            self._rois_by_video[i] = [dict(r) for r in template_rois]
            self._pixel_to_mm_by_video[i] = template_scale
        self.status_label.setText("Copied current video ROIs + scale to all videos.")

    # ---------------------------------------------------------------- accept

    def _refresh_roi_list(self):
        self.roi_list.clear()
        for roi in self._rois:
            x1, y1, x2, y2 = self._rect_of(roi)
            item = QListWidgetItem(f"{roi['name']}: {x2 - x1}x{y2 - y1}")
            self.roi_list.addItem(item)

    def _on_accept(self):
        total = sum(len(rois) for rois in self._rois_by_video)
        if total == 0:
            QMessageBox.warning(self, "No ROI",
                                "Please draw at least one ROI rectangle.")
            return
        roi_data = {}
        for path, rois, scale in zip(self.video_paths, self._rois_by_video, self._pixel_to_mm_by_video):
            roi_data[path] = {
                "pixel_to_mm": float(scale),
                "rois": [
                    {"roi_id": i + 1, "name": r["name"],
                     "points": [[float(px), float(py)] for px, py in r["points"]]}
                    for i, r in enumerate(rois)
                ],
            }
        self.roi_data = roi_data
        self.accept()

    def get_roi_data(self):
        return self.roi_data
