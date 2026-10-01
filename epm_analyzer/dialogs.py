#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EPM Analyzer - Dialogs
ROI Calibration with mouse interactive zoom/rotate + multi-video navigation
"""

import math
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QHBoxLayout, QVBoxLayout, QWidget, QLabel, QPushButton,
    QGroupBox, QGridLayout, QSpinBox, QDoubleSpinBox, QTextEdit,
    QMessageBox, QDialogButtonBox, QSplitter, QRadioButton, QScrollArea
)
from PyQt5.QtCore import Qt, QEvent
from PyQt5.QtGui import QImage, QPixmap

from roi_manager import ROIManager
from models import Zone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FIELD_MODEL = os.path.join(SCRIPT_DIR, "model", "field.pt")


class ROICalibrationDialog(QDialog):
    """ROI interactive calibration dialog with mouse zoom/rotate + video navigation"""
    def __init__(self, video_paths: list, current_index: int = 0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ROI Calibration")
        self.setMinimumSize(1400, 1000)
        self.video_paths = video_paths
        self.current_index = current_index
        # Load current video frame
        self.original_image = self._load_frame(current_index)
        if self.original_image is None:
            raise ValueError(f"Cannot read frame from video: {video_paths[current_index]}")
        self.current_image = self.original_image.copy()
        self.display_image = self.original_image.copy()
        self.scale_factor = 1.0  # View zoom
        self.pan_x = 0
        self.pan_y = 0
        self.calibration_mode = "center"
        # Store points in relative coordinates (0-1) to support resolution switching
        self.center_point_rel = None
        self.scale_points_rel = []
        self.center_point = None
        self.scale_points = []
        self.base_roi_manager = ROIManager()  # Base ROI locked to calibration video
        self.base_params = {'scale': 1.0, 'rotate': 0.0, 'offset_x': 0.0, 'offset_y': 0.0}
        self.roi_scale_factor = 1.0
        self.rotation_angle = 0.0
        # Mouse interaction for ROI transform
        self._mouse_mode = "view"  # "view", "roi_scale", "roi_rotate", "roi_move"
        self._roi_drag_start = None
        self._roi_start_scale = 1.0
        self._roi_start_angle = 0.0
        self._roi_start_offset = (0.0, 0.0)
        self._view_drag_start = None
        self._view_start_pan = (0, 0)
        self.roi_offset_x = 0.0
        self.roi_offset_y = 0.0
        # Track which video was used for actual calibration (first center click)
        self._calibration_video_index = 0
        # Per-video extra adjustments (relative to auto-scaled base ROI)
        self.per_video_params = {}
        self._field_model = None
        self._setup_ui()
        self._update_nav_buttons()
        self._update_image()

    def _load_frame(self, index):
        """Load first frame from video at given index."""
        if 0 <= index < len(self.video_paths):
            cap = cv2.VideoCapture(self.video_paths[index])
            ret, frame = cap.read()
            cap.release()
            if ret:
                return frame
        return None

    def load_frame(self, index):
        """Public wrapper to load frame."""
        return self._load_frame(index)

    @property
    def calibration_video_index(self):
        """Return the video index used for calibration reference."""
        return self._calibration_video_index

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #1a1a2e; border: 2px solid #16213e;")
        self.image_label.setMinimumSize(900, 750)
        self.image_label.setMouseTracking(True)
        self.image_label.mousePressEvent = self._on_mouse_press
        self.image_label.mouseMoveEvent = self._on_mouse_move
        self.image_label.mouseReleaseEvent = self._on_mouse_release
        self.image_label.wheelEvent = self._on_wheel
        left_layout.addWidget(self.image_label)

        self.status_label = QLabel("Step 1: Click maze center point")
        self.status_label.setStyleSheet("color: #e94560; font-weight: bold; padding: 5px;")
        left_layout.addWidget(self.status_label)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(15)

        # Video Navigation
        nav_group = QGroupBox("Video Navigation (Preview ROI on different videos)")
        nav_group.setStyleSheet("QGroupBox { font-weight: bold; color: #38bdf8; }")
        nav_layout = QHBoxLayout(nav_group)
        self.btn_prev_video = QPushButton("Previous Video")
        self.btn_prev_video.setToolTip("Switch to previous video in the list")
        self.btn_prev_video.clicked.connect(self._prev_video)
        nav_layout.addWidget(self.btn_prev_video)
        
        self.video_index_label = QLabel(f"{self.current_index + 1} / {len(self.video_paths)}")
        self.video_index_label.setAlignment(Qt.AlignCenter)
        self.video_index_label.setStyleSheet("font-weight: bold; color: #e2e8f0;")
        nav_layout.addWidget(self.video_index_label)
        
        self.btn_next_video = QPushButton("Next Video")
        self.btn_next_video.setToolTip("Switch to next video in the list")
        self.btn_next_video.clicked.connect(self._next_video)
        nav_layout.addWidget(self.btn_next_video)
        right_layout.addWidget(nav_group)

        self.video_name_label = QLabel(os.path.basename(self.video_paths[self.current_index]))
        self.video_name_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.video_name_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.video_name_label)

        # Apply ROI to All
        apply_all_btn = QPushButton("Apply ROI to All Videos")
        apply_all_btn.setToolTip("Apply current video's ROI settings to all videos")
        apply_all_btn.setStyleSheet("""
            QPushButton { background-color: #34d399; color: white; font-weight: bold; 
                         border: none; border-radius: 5px; padding: 8px; }
            QPushButton:hover { background-color: #10b981; }
        """)
        apply_all_btn.clicked.connect(self._apply_roi_to_all)
        right_layout.addWidget(apply_all_btn)

        # Auto Detect ROI
        auto_roi_group = QGroupBox("Auto Detect ROI (field.pt)")
        auto_roi_group.setStyleSheet("QGroupBox { font-weight: bold; color: #fbbf24; }")
        auto_roi_layout = QGridLayout(auto_roi_group)
        auto_roi_layout.addWidget(QLabel("Confidence:"), 0, 0)
        self.field_conf_spin = QDoubleSpinBox()
        self.field_conf_spin.setRange(0.05, 1.0)
        self.field_conf_spin.setValue(0.25)
        self.field_conf_spin.setSingleStep(0.05)
        self.field_conf_spin.setDecimals(2)
        auto_roi_layout.addWidget(self.field_conf_spin, 0, 1)
        self.btn_auto_detect_roi = QPushButton("Auto Detect ROI")
        self.btn_auto_detect_roi.setToolTip("Detect maze regions using YOLO field model")
        self.btn_auto_detect_roi.setStyleSheet(
            "QPushButton { background-color: #fbbf24; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #f59e0b; }"
        )
        self.btn_auto_detect_roi.clicked.connect(self._auto_detect_roi)
        auto_roi_layout.addWidget(self.btn_auto_detect_roi, 1, 0, 1, 2)
        self.btn_swap_arms = QPushButton("Swap Open/Closed Arms")
        self.btn_swap_arms.setToolTip(
            "Swap open and closed arm labels (use when the fitted orientation is flipped)")
        self.btn_swap_arms.setStyleSheet(
            "QPushButton { background-color: #38bdf8; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 6px; }"
            "QPushButton:hover { background-color: #0ea5e9; }"
        )
        self.btn_swap_arms.clicked.connect(self._swap_open_closed_arms)
        auto_roi_layout.addWidget(self.btn_swap_arms, 2, 0, 1, 2)
        self.btn_auto_roi_all = QPushButton("Auto ROI All Videos")
        self.btn_auto_roi_all.setToolTip(
            "Detect maze contour via segmentation model and fit ROI for every video automatically "
            "(no center-point marking needed)")
        self.btn_auto_roi_all.setStyleSheet(
            "QPushButton { background-color: #34d399; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #10b981; }"
        )
        self.btn_auto_roi_all.clicked.connect(self._auto_roi_all_videos)
        auto_roi_layout.addWidget(self.btn_auto_roi_all, 3, 0, 1, 2)
        right_layout.addWidget(auto_roi_group)

        # Calibration steps
        step_group = QGroupBox("Calibration Steps")
        step_layout = QVBoxLayout(step_group)
        self.step1_btn = QRadioButton("1. Mark Center Point")
        self.step1_btn.setChecked(True)
        self.step2_btn = QRadioButton("2. Mark Scale (optional)")
        self.step3_btn = QRadioButton("3. Adjust & Confirm")
        step_layout.addWidget(self.step1_btn)
        step_layout.addWidget(self.step2_btn)
        step_layout.addWidget(self.step3_btn)
        right_layout.addWidget(step_group)

        # Maze parameters
        param_group = QGroupBox("Maze Parameters (mm)")
        param_layout = QGridLayout(param_group)
        param_layout.addWidget(QLabel("Center Size:"), 0, 0)
        self.center_size_spin = QSpinBox()
        self.center_size_spin.setRange(10, 200)
        self.center_size_spin.setValue(60)
        param_layout.addWidget(self.center_size_spin, 0, 1)
        param_layout.addWidget(QLabel("Arm Length:"), 1, 0)
        self.arm_length_spin = QSpinBox()
        self.arm_length_spin.setRange(50, 500)
        self.arm_length_spin.setValue(200)
        param_layout.addWidget(self.arm_length_spin, 1, 1)
        param_layout.addWidget(QLabel("Arm Width:"), 2, 0)
        self.arm_width_spin = QSpinBox()
        self.arm_width_spin.setRange(10, 150)
        self.arm_width_spin.setValue(60)
        param_layout.addWidget(self.arm_width_spin, 2, 1)
        right_layout.addWidget(param_group)

        # ROI Transform (Mouse + SpinBox)
        roi_transform_group = QGroupBox("ROI Transform (Mouse or Input)")
        roi_transform_group.setStyleSheet("QGroupBox { font-weight: bold; color: #f472b6; }")
        roi_transform_layout = QGridLayout(roi_transform_group)

        roi_transform_layout.addWidget(QLabel("Mouse Mode:"), 0, 0)
        self.mouse_mode_label = QLabel("View (scroll to zoom)")
        self.mouse_mode_label.setStyleSheet("color: #94a3b8;")
        roi_transform_layout.addWidget(self.mouse_mode_label, 0, 1)

        roi_transform_layout.addWidget(QLabel("ROI Scale:"), 1, 0)
        self.roi_scale_spin = QDoubleSpinBox()
        self.roi_scale_spin.setRange(0.1, 5.0)
        self.roi_scale_spin.setValue(1.0)
        self.roi_scale_spin.setSingleStep(0.1)
        self.roi_scale_spin.setDecimals(2)
        self.roi_scale_spin.valueChanged.connect(self._on_roi_scale_spin_changed)
        roi_transform_layout.addWidget(self.roi_scale_spin, 1, 1)

        roi_transform_layout.addWidget(QLabel("Rotation:"), 2, 0)
        self.roi_rotate_spin = QDoubleSpinBox()
        self.roi_rotate_spin.setRange(-180.0, 180.0)
        self.roi_rotate_spin.setValue(0.0)
        self.roi_rotate_spin.setSingleStep(5.0)
        self.roi_rotate_spin.setDecimals(1)
        self.roi_rotate_spin.valueChanged.connect(self._on_roi_rotate_spin_changed)
        roi_transform_layout.addWidget(self.roi_rotate_spin, 2, 1)

        roi_transform_layout.addWidget(QLabel("Move X (px):"), 3, 0)
        self.roi_offset_x_spin = QDoubleSpinBox()
        self.roi_offset_x_spin.setRange(-2000.0, 2000.0)
        self.roi_offset_x_spin.setValue(0.0)
        self.roi_offset_x_spin.setSingleStep(1.0)
        self.roi_offset_x_spin.setDecimals(1)
        self.roi_offset_x_spin.valueChanged.connect(self._on_roi_offset_spin_changed)
        roi_transform_layout.addWidget(self.roi_offset_x_spin, 3, 1)

        roi_transform_layout.addWidget(QLabel("Move Y (px):"), 4, 0)
        self.roi_offset_y_spin = QDoubleSpinBox()
        self.roi_offset_y_spin.setRange(-2000.0, 2000.0)
        self.roi_offset_y_spin.setValue(0.0)
        self.roi_offset_y_spin.setSingleStep(1.0)
        self.roi_offset_y_spin.setDecimals(1)
        self.roi_offset_y_spin.valueChanged.connect(self._on_roi_offset_spin_changed)
        roi_transform_layout.addWidget(self.roi_offset_y_spin, 4, 1)

        # Mouse mode buttons
        btn_layout = QHBoxLayout()
        self.btn_mode_view = QPushButton("View")
        self.btn_mode_view.setCheckable(True)
        self.btn_mode_view.setChecked(True)
        self.btn_mode_view.clicked.connect(lambda: self._set_mouse_mode("view"))
        btn_layout.addWidget(self.btn_mode_view)

        self.btn_mode_scale = QPushButton("Scale ROI")
        self.btn_mode_scale.setCheckable(True)
        self.btn_mode_scale.clicked.connect(lambda: self._set_mouse_mode("roi_scale"))
        btn_layout.addWidget(self.btn_mode_scale)

        self.btn_mode_rotate = QPushButton("Rotate ROI")
        self.btn_mode_rotate.setCheckable(True)
        self.btn_mode_rotate.clicked.connect(lambda: self._set_mouse_mode("roi_rotate"))
        btn_layout.addWidget(self.btn_mode_rotate)

        self.btn_mode_move = QPushButton("Move ROI")
        self.btn_mode_move.setCheckable(True)
        self.btn_mode_move.clicked.connect(lambda: self._set_mouse_mode("roi_move"))
        btn_layout.addWidget(self.btn_mode_move)
        roi_transform_layout.addLayout(btn_layout, 5, 0, 1, 2)

        self.btn_apply_transform = QPushButton("Apply Transform & Preview")
        self.btn_apply_transform.clicked.connect(self._apply_transform)
        self.btn_apply_transform.setStyleSheet("QPushButton { background-color: #f472b6; color: white; font-weight: bold; }")
        roi_transform_layout.addWidget(self.btn_apply_transform, 6, 0, 1, 2)
        right_layout.addWidget(roi_transform_group)

        # Scale settings
        scale_group = QGroupBox("Scale Settings")
        scale_layout = QGridLayout(scale_group)
        scale_layout.addWidget(QLabel("Known Distance (mm):"), 0, 0)
        self.known_distance = QSpinBox()
        self.known_distance.setRange(1, 1000)
        self.known_distance.setValue(300)
        scale_layout.addWidget(self.known_distance, 0, 1)
        self.auto_scale_btn = QPushButton("Auto Calculate Scale")
        self.auto_scale_btn.clicked.connect(self._auto_scale)
        scale_layout.addWidget(self.auto_scale_btn, 1, 0, 1, 2)
        right_layout.addWidget(scale_group)

        # Action buttons
        btn_layout2 = QHBoxLayout()
        self.preview_btn = QPushButton("Preview Regions")
        self.preview_btn.clicked.connect(self._preview_roi)
        btn_layout2.addWidget(self.preview_btn)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self._reset)
        btn_layout2.addWidget(self.reset_btn)
        right_layout.addLayout(btn_layout2)

        help_text = QTextEdit()
        help_text.setReadOnly(True)
        help_text.setMaximumHeight(120)
        help_text.setText("Steps:\n1. Click maze center (or skip — Auto ROI does it for you)\n2. Click scale bar endpoints (optional)\n3. Adjust ROI with mouse drag or spinboxes\n4. Use Previous/Next Video to preview ROI on all videos\n5. Click 'Apply ROI to All' to copy current settings to all videos\n6. Preview and confirm\n\nAuto ROI:\n- 'Auto Detect ROI': detect maze on current video (no center click needed)\n- 'Auto ROI All Videos': detect & fit all videos automatically\n- 'Swap Open/Closed Arms': fix flipped arm labels after auto-fit\n\nMouse: View=scroll zoom, Scale=drag up/down, Rotate=drag left/right")
        right_layout.addWidget(help_text)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        right_layout.addWidget(button_box)
        right_layout.addStretch()

        # Wrap right panel in scroll area
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setWidget(right_widget)
        right_scroll.setMinimumWidth(400)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_scroll)
        splitter.setSizes([900, 400])
        layout.addWidget(splitter)

        # Block mouse-wheel changes on all spinboxes, so scrolling the
        # panel never silently modifies parameter values.
        for spin in (self.field_conf_spin, self.center_size_spin,
                     self.arm_length_spin, self.arm_width_spin,
                     self.roi_scale_spin, self.roi_rotate_spin,
                     self.roi_offset_x_spin, self.roi_offset_y_spin,
                     self.known_distance):
            spin.installEventFilter(self)

    def eventFilter(self, obj, event):
        """Swallow wheel events on spinboxes (panel scroll must not change values)."""
        if event.type() == QEvent.Wheel and isinstance(obj, (QSpinBox, QDoubleSpinBox)):
            return True
        return super().eventFilter(obj, event)

    def _set_mouse_mode(self, mode):
        self._mouse_mode = mode
        self.btn_mode_view.setChecked(mode == "view")
        self.btn_mode_scale.setChecked(mode == "roi_scale")
        self.btn_mode_rotate.setChecked(mode == "roi_rotate")
        self.btn_mode_move.setChecked(mode == "roi_move")
        if mode == "view":
            self.mouse_mode_label.setText("View (scroll zoom, drag pan)")
        elif mode == "roi_scale":
            self.mouse_mode_label.setText("Scale ROI (drag up/down)")
        elif mode == "roi_rotate":
            self.mouse_mode_label.setText("Rotate ROI (drag left/right)")
        elif mode == "roi_move":
            self.mouse_mode_label.setText("Move ROI (drag to translate)")

    def _save_current_params(self):
        """Save current spinbox values to appropriate storage."""
        if self.calibration_mode != "done" or not self.center_point_rel:
            return
        if self.current_index == self._calibration_video_index:
            # On calibration video: these are base parameters
            self.base_params['scale'] = self.roi_scale_factor
            self.base_params['rotate'] = self.rotation_angle
            self.base_params['offset_x'] = self.roi_offset_x
            self.base_params['offset_y'] = self.roi_offset_y
            # Calibration video has no extra adjustments
            self.per_video_params[self.current_index] = {
                'scale': 1.0, 'rotate': 0.0, 'offset_x': 0.0, 'offset_y': 0.0
            }
        else:
            # On other videos: these are extra adjustments
            self.per_video_params[self.current_index] = {
                'scale': self.roi_scale_factor,
                'rotate': self.rotation_angle,
                'offset_x': self.roi_offset_x,
                'offset_y': self.roi_offset_y,
            }

    def _load_video_params(self, index):
        """Load parameters for the specified video into spinboxes."""
        if index == self._calibration_video_index:
            params = self.base_params
        else:
            params = self.per_video_params.get(index, {})
        
        if index == self._calibration_video_index:
            self.roi_scale_factor = self.base_params.get('scale', 1.0)
            self.rotation_angle = self.base_params.get('rotate', 0.0)
            self.roi_offset_x = self.base_params.get('offset_x', 0.0)
            self.roi_offset_y = self.base_params.get('offset_y', 0.0)
        else:
            self.roi_scale_factor = params.get('scale', 1.0)
            self.rotation_angle = params.get('rotate', 0.0)
            self.roi_offset_x = params.get('offset_x', 0.0)
            self.roi_offset_y = params.get('offset_y', 0.0)
        
        self.roi_scale_spin.blockSignals(True)
        self.roi_scale_spin.setValue(self.roi_scale_factor)
        self.roi_scale_spin.blockSignals(False)
        
        self.roi_rotate_spin.blockSignals(True)
        self.roi_rotate_spin.setValue(self.rotation_angle)
        self.roi_rotate_spin.blockSignals(False)
        
        self.roi_offset_x_spin.blockSignals(True)
        self.roi_offset_x_spin.setValue(self.roi_offset_x)
        self.roi_offset_x_spin.blockSignals(False)
        
        self.roi_offset_y_spin.blockSignals(True)
        self.roi_offset_y_spin.setValue(self.roi_offset_y)
        self.roi_offset_y_spin.blockSignals(False)

    def _rebuild_base_roi(self):
        """Rebuild base_roi_manager based on calibration video resolution."""
        if not self.center_point_rel:
            return
        cal_frame = self._load_frame(self._calibration_video_index)
        if cal_frame is None:
            return
        cal_h, cal_w = cal_frame.shape[:2]
        
        cal_center = (int(self.center_point_rel[0] * cal_w), int(self.center_point_rel[1] * cal_h))
        center_x = cal_center[0] + self.base_params['offset_x']
        center_y = cal_center[1] + self.base_params['offset_y']
        
        self.base_roi_manager = ROIManager()
        # Use the current dimension spinbox values (which hold the fitted
        # arm length/width after auto-detect); otherwise create_default_zones
        # would fall back to the class-level DEFAULT_CONFIG and discard the
        # fitted proportions on every rebuild.
        self.base_roi_manager.DEFAULT_CONFIG = {
            'center_size': self.center_size_spin.value(),
            'arm_length': self.arm_length_spin.value(),
            'arm_width': self.arm_width_spin.value(),
            'wall_height': ROIManager.DEFAULT_CONFIG['wall_height'],
        }

        if len(self.scale_points_rel) == 2:
            p1 = (int(self.scale_points_rel[0][0] * cal_w), int(self.scale_points_rel[0][1] * cal_h))
            p2 = (int(self.scale_points_rel[1][0] * cal_w), int(self.scale_points_rel[1][1] * cal_h))
            pixel_dist = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
            if pixel_dist > 1e-6:
                scale = self.known_distance.value() / pixel_dist
                self.base_roi_manager.scale_x = scale
                self.base_roi_manager.scale_y = scale
        else:
            self.base_roi_manager.scale_x = 1.0
            self.base_roi_manager.scale_y = 1.0
        
        self.base_roi_manager.origin_x = center_x
        self.base_roi_manager.origin_y = center_y
        self.base_roi_manager.create_default_zones(
            center_x, center_y,
            scale=self.base_roi_manager.scale_x,
            roi_scale=self.base_params['scale']
        )
        if abs(self.base_params['rotate']) > 0.01:
            self.base_roi_manager.rotate_zones(center_x, center_y, self.base_params['rotate'])
        
        self.base_roi_manager._calibration_frame_shape = (cal_h, cal_w)
        self.base_roi_manager.is_calibrated = True

    def _update_preview(self):
        """Update preview image with current ROI settings."""
        if not self.base_roi_manager or not self.base_roi_manager.is_calibrated:
            return
        current_h, current_w = self.original_image.shape[:2]
        
        # 1. Auto-scale base ROI to current frame resolution
        preview_roi = self.base_roi_manager.get_roi_for_frame((current_h, current_w), auto_scale=True)
        
        # 2. Apply per-video extra adjustments
        params = self.per_video_params.get(self.current_index, {})
        if params:
            preview_roi = preview_roi.transform(
                scale_factor=params.get('scale', 1.0),
                rotation_angle=params.get('rotate', 0.0),
                offset_x=params.get('offset_x', 0.0),
                offset_y=params.get('offset_y', 0.0)
            )
        
        self.current_image = preview_roi.draw_on_image(self.original_image.copy(), alpha=0.3)
        self._update_image()
        
        if self.current_index == self._calibration_video_index:
            self.status_label.setText(
                f"Base ROI: Scale {self.base_params['scale']:.2f}x | "
                f"Move ({self.base_params['offset_x']:.1f}, {self.base_params['offset_y']:.1f}) px | "
                f"Rotate {self.base_params['rotate']:.1f}°"
            )
        else:
            self.status_label.setText(
                f"Preview: {os.path.basename(self.video_paths[self.current_index])} | "
                f"Extra scale {params.get('scale', 1.0):.2f}x | "
                f"Extra move ({params.get('offset_x', 0.0):.1f}, {params.get('offset_y', 0.0):.1f}) px | "
                f"Extra rotate {params.get('rotate', 0.0):.1f}°"
            )

    def _apply_transform(self):
        """Apply transform and update preview."""
        if not self.center_point_rel:
            return
        
        if self.current_index == self._calibration_video_index:
            # Update base parameters and rebuild base ROI
            self.base_params['scale'] = self.roi_scale_factor
            self.base_params['rotate'] = self.rotation_angle
            self.base_params['offset_x'] = self.roi_offset_x
            self.base_params['offset_y'] = self.roi_offset_y
            self._rebuild_base_roi()
        else:
            # Save extra adjustments for current video
            self.per_video_params[self.current_index] = {
                'scale': self.roi_scale_factor,
                'rotate': self.rotation_angle,
                'offset_x': self.roi_offset_x,
                'offset_y': self.roi_offset_y,
            }
        
        self._update_preview()

    def _apply_roi_to_all(self):
        """Apply current video's ROI settings to all videos."""
        if not self.base_roi_manager or not self.base_roi_manager.is_calibrated:
            QMessageBox.warning(self, "Warning", "Please complete ROI calibration first")
            return
        self._save_current_params()
        if self.current_index == self._calibration_video_index:
            # Reset all extra adjustments to default (base ROI is the standard)
            for i in range(len(self.video_paths)):
                if i != self._calibration_video_index:
                    self.per_video_params[i] = {
                        'scale': 1.0, 'rotate': 0.0, 'offset_x': 0.0, 'offset_y': 0.0,
                    }
            QMessageBox.information(self, "Applied", "Base ROI settings applied to all videos (no extra adjustments)")
        else:
            # Copy current video's extra adjustments to all other videos
            current_params = self.per_video_params.get(self.current_index, {}).copy()
            for i in range(len(self.video_paths)):
                if i != self._calibration_video_index:
                    self.per_video_params[i] = current_params.copy()
            QMessageBox.information(self, "Applied", f"Current video's extra adjustments applied to all other videos")

    def _auto_detect_roi(self):
        """Auto-detect ROI on the current video.

        Works with or without a user-marked center point.  When the field
        model is a segmentation model the maze contour is used for fitting;
        otherwise falls back to the bounding-box approach.
        """
        if not os.path.isfile(DEFAULT_FIELD_MODEL):
            QMessageBox.warning(self, "Warning",
                                f"Field model not found: {DEFAULT_FIELD_MODEL}")
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            QMessageBox.warning(self, "Warning",
                                "Please install ultralytics: pip install ultralytics")
            return
        try:
            if self._field_model is None:
                self._field_model = YOLO(DEFAULT_FIELD_MODEL)

            frame_h, frame_w = self.original_image.shape[:2]
            results = self._field_model(
                self.original_image, verbose=False, conf=self.field_conf_spin.value())

            model_names = self._field_model.names
            if len(model_names) == 1:
                # Single-class model: prefer contour fitting, fall back to bbox.
                fitted = self._fit_zones_from_contour(results, frame_w, frame_h)
                if fitted:
                    status = (f"Auto-fitted ROI from segmentation contour "
                              f"(conf={self.field_conf_spin.value():.2f})")
                elif self._fit_zones_from_field_box(results, frame_w, frame_h):
                    status = (f"Auto-fitted ROI to detected field box "
                              f"(conf={self.field_conf_spin.value():.2f})")
                else:
                    QMessageBox.warning(self, "Warning",
                                        "No maze field detected. Try lowering the confidence threshold.")
                    return
            else:
                # Multi-class model: map per-zone detections directly.
                zones, err = self._map_detections_to_zones(results, frame_w, frame_h)
                if not zones:
                    QMessageBox.warning(self, "Warning",
                                        err or "No maze regions detected. "
                                               "Try lowering the confidence threshold.")
                    return
                self._apply_detected_zones(zones, frame_w, frame_h)
                status = (f"Auto-detected {len(zones)} ROI zones "
                          f"(conf={self.field_conf_spin.value():.2f})")

            self.calibration_mode = "done"
            self.step3_btn.setChecked(True)
            self._calibration_video_index = self.current_index
            # For single-class path the fit methods already stored the detected
            # roi_scale / angle in base_params; only reset the offset.
            # For multi-class path (zones from boxes) reset everything.
            if len(model_names) != 1:
                self.base_params = {'scale': 1.0, 'rotate': 0.0,
                                    'offset_x': 0.0, 'offset_y': 0.0}
            else:
                self.base_params['offset_x'] = 0.0
                self.base_params['offset_y'] = 0.0
            self.per_video_params = {}
            self._update_preview()
            self.status_label.setText(status)

        except Exception as e:
            import traceback
            QMessageBox.critical(self, "Error",
                                 f"Auto ROI detection failed: {str(e)}\n{traceback.format_exc()}")

    def _fit_zones_from_field_box(self, results, frame_w, frame_h):
        """Fit the default 5-zone cross layout into the detected field bounding box.

        Used with single-class "field" models that only localize the whole maze.
        The layout size is derived from the box span and the Maze Parameters
        spinboxes; the center prefers the user-marked center point.
        """
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return False

        boxes = results[0].boxes
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy().tolist()
        x1 = max(0, min(x1, frame_w))
        y1 = max(0, min(y1, frame_h))
        x2 = max(0, min(x2, frame_w))
        y2 = max(0, min(y2, frame_h))

        # Prefer the user-marked maze center; fall back to the box center.
        if self.center_point_rel:
            cx = self.center_point_rel[0] * frame_w
            cy = self.center_point_rel[1] * frame_h
        else:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

        # Maze dimensions from the UI spinboxes (defaults match ROIManager).
        config = {
            'center_size': self.center_size_spin.value(),
            'arm_length': self.arm_length_spin.value(),
            'arm_width': self.arm_width_spin.value(),
            'wall_height': ROIManager.DEFAULT_CONFIG['wall_height'],
        }
        # Total span of the default cross layout at roi_scale=1.
        default_span = 2 * (config['center_size'] / 2 + config['arm_length'])
        # Use the shorter box side to avoid including frame borders.
        span = min(x2 - x1, y2 - y1)
        if span <= 0 or default_span <= 0:
            return False
        roi_scale = span / default_span

        # Metric scale (mm/pixel) from the optional scale-bar marking.
        scale = 1.0
        if len(self.scale_points_rel) == 2:
            p1 = (self.scale_points_rel[0][0] * frame_w, self.scale_points_rel[0][1] * frame_h)
            p2 = (self.scale_points_rel[1][0] * frame_w, self.scale_points_rel[1][1] * frame_h)
            pixel_dist = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
            if pixel_dist > 1e-6:
                scale = self.known_distance.value() / pixel_dist

        self.base_roi_manager = ROIManager()
        # Instance-level config so create_default_zones uses the UI parameters.
        self.base_roi_manager.DEFAULT_CONFIG = config
        self.base_roi_manager.create_default_zones(
            cx, cy, scale=scale, roi_scale=roi_scale)
        self.base_roi_manager._calibration_frame_shape = (frame_h, frame_w)

        # Ensure center point is set (needed for fine-tuning and rebuilds).
        if not self.center_point_rel:
            self.center_point_rel = (cx / frame_w, cy / frame_h)
            self.center_point = (int(cx), int(cy))
        self._calibration_video_index = self.current_index

        # Persist detected scale so _rebuild_base_roi won't discard it.
        self.base_params['scale'] = roi_scale
        self.base_params['rotate'] = 0.0
        self.roi_scale_factor = roi_scale
        self.rotation_angle = 0.0
        self.roi_scale_spin.blockSignals(True)
        self.roi_scale_spin.setValue(roi_scale)
        self.roi_scale_spin.blockSignals(False)
        self.roi_rotate_spin.blockSignals(True)
        self.roi_rotate_spin.setValue(0.0)
        self.roi_rotate_spin.blockSignals(False)
        return True

    @staticmethod
    def _contour_orientation(contour, cx, cy):
        """Detect rotation angle **and** arm-tip distance of a plus-shaped contour.

        ``cv2.minAreaRect`` angle is unreliable for shapes with approximate
        4-fold rotational symmetry (like the EPM cross) — it may lock onto a
        diagonal edge and return an angle ~45° off.  Its width/height are
        equally unreliable for scale (the bounding rectangle is a ~45°
        diamond around the cross, so ``min(w,h)`` is *not* the arm span).

        This method analyses the radial distance profile from the center to
        each contour point, locates the 4 arm-tip peaks, and computes:

        * **angle** – rotation offset that aligns peaks to 0°/90°/180°/270°.
        * **median_arm_dist** – median of the 4 peak distances, a robust
          estimate of the arm-tip radius (center → arm tip).

        Returns ``(angle_deg, median_arm_dist)`` or *None* if the contour
        doesn't exhibit a clear 4-arm structure.
        """
        pts = contour.reshape(-1, 2).astype(np.float64)
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        distances = np.sqrt(dx ** 2 + dy ** 2)
        # atan2 in [0, 360) — 0° = right/east, 90° = down/south (image coords)
        angles = np.degrees(np.arctan2(dy, dx)) % 360.0

        # --- Build radial profile (max distance per angular bin) ---
        n_bins = 72  # 5° resolution
        bin_w = 360.0 / n_bins
        profile = np.zeros(n_bins)
        for i in range(n_bins):
            lo, hi = i * bin_w, (i + 1) * bin_w
            mask = (angles >= lo) & (angles < hi)
            if mask.any():
                profile[i] = distances[mask].max()

        if profile.max() < 1e-6:
            return None

        # --- Locate 4 arm-tip peaks ---
        # YOLO contours can be sparse (~80 pts over 72 bins), so many bins
        # are empty.  Averaging-based smoothing would destroy the peaks by
        # mixing them with zeros.  Instead, find the global max as the first
        # arm tip, then search for the remaining three at ~90° intervals
        # using a wide ±20° window in the RAW profile.
        first = int(np.argmax(profile))
        search_half = int(20.0 / bin_w)  # ±20° window

        peak_bins = [first]
        for target_offset in (90, 180, 270):
            target = (first + int(target_offset / bin_w)) % n_bins
            best_val, best_bin = 0.0, target
            for off in range(-search_half, search_half + 1):
                b = (target + off) % n_bins
                if profile[b] > best_val:
                    best_val = profile[b]
                    best_bin = b
            peak_bins.append(best_bin)

        peak_bins.sort()

        # Refine peak angles: use the actual angle of the farthest contour
        # point in each peak bin instead of the bin centre (avoids ±2.5°
        # quantisation error from the 5° bin resolution).
        peaks = np.empty(4)
        peak_dists = np.empty(4)
        for i, b in enumerate(peak_bins):
            lo, hi = b * bin_w, (b + 1) * bin_w
            mask = (angles >= lo) & (angles < hi)
            if mask.any():
                sub = np.where(mask)[0]
                best_sub = sub[np.argmax(distances[sub])]
                peaks[i] = angles[best_sub]
                peak_dists[i] = distances[best_sub]
            else:
                peaks[i] = b * bin_w + bin_w / 2.0
                peak_dists[i] = profile[b]

        # Quality check: peaks should be roughly 90° apart (±25°)
        sorted_peaks = np.sort(peaks)
        gaps = np.diff(np.append(sorted_peaks, sorted_peaks[0] + 360.0))
        if gaps.min() < 55.0 or gaps.max() > 125.0:
            return None  # not a clear 4-arm structure

        # Median of the 4 peak distances — robust arm-tip radius.
        median_arm_dist = float(np.median(peak_dists))

        # --- Align first peak to nearest multiple of 90° ---
        # The default cross has arms at 0°(E), 90°(S), 180°(W), 270°(N).
        # Rotation offset = how much the real maze is rotated from default.
        p0 = peaks[0]
        nearest_90 = round(p0 / 90.0) * 90.0
        offset = p0 - nearest_90  # in (-45, 45]

        # Normalise to (-90, 90]
        while offset > 90:
            offset -= 180
        while offset <= -90:
            offset += 180
        return offset, median_arm_dist

    @staticmethod
    def _measure_cross_geometry(contour):
        """Fit full cross geometry (center, angle, arm length & width) from contour.

        Uses **convex-hull + convexity-defect** analysis instead of a radial
        profile.  A plus-shaped contour has 4 deep concavities (the notches
        between arms); their directions are the "valleys", and the arm axes
        lie midway between consecutive valleys.  Averaging the 4 per-arm
        rotation offsets cancels local contour asymmetry (e.g. a mouse
        sitting in one arm), giving a robust angle estimate (< 1° error on
        test data).

        Returns ``dict(cx, cy, angle, arm_length, arm_width)`` or *None*.
        """
        pts = contour.reshape(-1, 2).astype(np.float64)
        if len(pts) < 5:
            return None
        cnt = contour.reshape(-1, 1, 2)

        # --- Center = area centroid ---
        M = cv2.moments(cnt)
        if M['m00'] < 1e-6:
            return None
        cx, cy = M['m10'] / M['m00'], M['m01'] / M['m00']
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy

        # --- 4 deepest convexity defects → valley directions ---
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        if len(hull_idx) < 5:
            return None
        defects = cv2.convexityDefects(cnt, hull_idx)
        if defects is None or len(defects) < 4:
            return None
        defects = defects.reshape(-1, 4)
        # Keep the 4 deepest (largest distance, column 3).
        defects = defects[defects[:, 3].argsort()[::-1]][:4]

        valleys = []
        for _s, _e, f, _d in defects:
            fx, fy = contour[f]
            valleys.append(
                np.degrees(np.arctan2(float(fy) - cy, float(fx) - cx)) % 360.0)
        valleys.sort()

        # --- Arm directions = midpoints between consecutive valleys ---
        arms = []
        for i in range(4):
            a1 = valleys[i]
            a2 = valleys[(i + 1) % 4] + (360.0 if i == 3 else 0.0)
            arms.append(((a1 + a2) / 2.0) % 360.0)

        # --- Angle = average offset from canonical 0/90/180/270 ---
        offsets = []
        for a in arms:
            off = a - round(a / 90.0) * 90.0
            while off > 90:
                off -= 180
            while off <= -90:
                off += 180
            offsets.append(off)
        angle = float(np.mean(offsets))

        # --- Arm length & width via projection onto each arm axis ---
        tip_dists, widths = [], []
        for a in arms:
            rad = np.radians(a)
            ux, uy = np.cos(rad), np.sin(rad)
            proj = dx * ux + dy * uy            # along arm
            tip = proj.max()
            tip_dists.append(tip)
            outer = proj > 0.5 * tip             # outer half of arm
            lat = -dx * uy + dy * ux             # perpendicular
            if outer.sum() >= 2:
                widths.append(lat[outer].max() - lat[outer].min())
        if not widths:
            return None

        return {'cx': cx, 'cy': cy, 'angle': angle,
                'arm_length': float(np.median(tip_dists)),
                'arm_width': float(np.median(widths))}

    def _fit_zones_from_contour(self, results, frame_w, frame_h):
        """Fit the 5-zone cross layout from the segmentation contour.

        Measures the maze geometry (center, rotation, arm length & width)
        directly from the largest mask contour and builds the ROI to match
        the *real* proportions — arm length and width are fitted independently
        rather than via a single uniform scale.  Returns True on success.
        """
        masks = results[0].masks if results else None
        if masks is None or len(masks.xy) == 0:
            return False

        # Pick the largest contour by area.
        best_contour = None
        best_area = 0.0
        for contour_pts in masks.xy:
            c = contour_pts.astype(np.int32)
            area = cv2.contourArea(c)
            if area > best_area:
                best_area = area
                best_contour = c
        if best_contour is None or len(best_contour) < 5:
            return False

        # Metric scale (mm/pixel) from the optional scale-bar marking.
        scale = 1.0
        if len(self.scale_points_rel) == 2:
            p1 = (self.scale_points_rel[0][0] * frame_w, self.scale_points_rel[0][1] * frame_h)
            p2 = (self.scale_points_rel[1][0] * frame_w, self.scale_points_rel[1][1] * frame_h)
            pixel_dist = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
            if pixel_dist > 1e-6:
                scale = self.known_distance.value() / pixel_dist

        geo = self._measure_cross_geometry(best_contour)
        if geo is not None:
            cx, cy = geo['cx'], geo['cy']
            angle = geo['angle']
            # Fit arm length & width independently to the real maze.
            # Apply a small inward margin (5%) so the ROI stays inside the
            # contour rather than exactly touching / exceeding the edges.
            _MARGIN = 0.95
            arm_length = max(1.0, geo['arm_length'] * _MARGIN)
            arm_width = max(1.0, geo['arm_width'] * _MARGIN)
            center_size = arm_width

            # Persist fitted dimensions into the spinboxes so that
            # _rebuild_base_roi (which reads them) stays consistent.
            for spin, val in ((self.center_size_spin, center_size),
                              (self.arm_length_spin, arm_length),
                              (self.arm_width_spin, arm_width)):
                spin.blockSignals(True)
                spin.setValue(int(round(val)))
                spin.blockSignals(False)

            config = {
                'center_size': center_size,
                'arm_length': arm_length,
                'arm_width': arm_width,
                'wall_height': ROIManager.DEFAULT_CONFIG['wall_height'],
            }
            self.base_roi_manager = ROIManager()
            self.base_roi_manager.DEFAULT_CONFIG = config
            self.base_roi_manager.create_default_zones(cx, cy, scale=scale, roi_scale=1.0)
            if abs(angle) > 0.5:
                self.base_roi_manager.rotate_zones(cx, cy, angle)
            roi_scale = 1.0
        else:
            # Fallback: bounding box + single uniform scale.
            rect = cv2.minAreaRect(best_contour)
            (cx, cy), (w, h), _rect_angle = rect
            _swapped = w < h
            if _swapped:
                w, h = h, w
            angle = _rect_angle
            if _swapped:
                angle += 90.0
            while angle > 90:
                angle -= 180
            while angle <= -90:
                angle += 180
            config = {
                'center_size': self.center_size_spin.value(),
                'arm_length': self.arm_length_spin.value(),
                'arm_width': self.arm_width_spin.value(),
                'wall_height': ROIManager.DEFAULT_CONFIG['wall_height'],
            }
            default_span = 2 * (config['center_size'] / 2 + config['arm_length'])
            span = min(w, h)
            if span <= 0 or default_span <= 0:
                return False
            roi_scale = span / default_span
            self.base_roi_manager = ROIManager()
            self.base_roi_manager.DEFAULT_CONFIG = config
            self.base_roi_manager.create_default_zones(cx, cy, scale=scale, roi_scale=roi_scale)
            if abs(angle) > 0.5:
                self.base_roi_manager.rotate_zones(cx, cy, angle)

        self.base_roi_manager._calibration_frame_shape = (frame_h, frame_w)
        self.base_roi_manager.is_calibrated = True

        # Populate center point so the user can still fine-tune manually.
        self.center_point_rel = (cx / frame_w, cy / frame_h)
        self.center_point = (int(cx), int(cy))
        self._calibration_video_index = self.current_index

        # Persist scale/angle so _rebuild_base_roi won't discard them.
        self.base_params['scale'] = roi_scale
        self.base_params['rotate'] = angle if abs(angle) > 0.5 else 0.0
        self.roi_scale_factor = roi_scale
        self.rotation_angle = self.base_params['rotate']
        self.roi_scale_spin.blockSignals(True)
        self.roi_scale_spin.setValue(roi_scale)
        self.roi_scale_spin.blockSignals(False)
        self.roi_rotate_spin.blockSignals(True)
        self.roi_rotate_spin.setValue(self.rotation_angle)
        self.roi_rotate_spin.blockSignals(False)
        return True

    def _apply_detected_zones(self, zones, frame_w, frame_h):
        """Adopt per-zone detection boxes as the base ROI (multi-class models)."""
        self.base_roi_manager = ROIManager()
        self.base_roi_manager.zones = zones
        self.base_roi_manager.is_calibrated = True
        self.base_roi_manager._calibration_frame_shape = (frame_h, frame_w)

        # Determine origin: prefer user-marked center, then center-zone
        # centroid, then average of all zone centroids.
        if self.center_point_rel:
            cal_center = (int(self.center_point_rel[0] * frame_w),
                          int(self.center_point_rel[1] * frame_h))
        else:
            center_zones = [z for z in zones if z.zone_type == 'center']
            if center_zones:
                cal_center = (int(center_zones[0].center()[0]),
                              int(center_zones[0].center()[1]))
            else:
                avg_x = sum(z.center()[0] for z in zones) / len(zones)
                avg_y = sum(z.center()[1] for z in zones) / len(zones)
                cal_center = (int(avg_x), int(avg_y))
            self.center_point_rel = (cal_center[0] / frame_w, cal_center[1] / frame_h)
            self.center_point = cal_center

        self.base_roi_manager.origin_x = cal_center[0]
        self.base_roi_manager.origin_y = cal_center[1]

        # Metric scale from optional scale-bar marking.
        scale = 1.0
        if len(self.scale_points_rel) == 2:
            p1 = (self.scale_points_rel[0][0] * frame_w,
                  self.scale_points_rel[0][1] * frame_h)
            p2 = (self.scale_points_rel[1][0] * frame_w,
                  self.scale_points_rel[1][1] * frame_h)
            pixel_dist = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
            if pixel_dist > 1e-6:
                scale = self.known_distance.value() / pixel_dist
        self.base_roi_manager.scale_x = scale
        self.base_roi_manager.scale_y = scale

    def _map_detections_to_zones(self, results, frame_w, frame_h):
        """Map multi-class detections to zones.

        Returns (zones, error_message).  Directions are determined relative
        to the maze center — either user-marked or derived automatically from
        the center-class detection / overall centroid.  Duplicate zone names
        keep the highest-confidence detection.
        """
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return [], None

        model_names = self._field_model.names
        class_to_zone_type = {}
        for class_id, class_name in model_names.items():
            zone_type = self._classify_field_class(class_name)
            if zone_type:
                class_to_zone_type[class_id] = zone_type

        if not class_to_zone_type:
            return [], (f"Could not map class names to zone types.\n"
                        f"Model classes: {model_names}")

        zone_colors = {
            'center': '#fbbf24',
            'open_arm': '#34d399',
            'closed_arm': '#f87171',
        }

        boxes = results[0].boxes.xyxy.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        confs = results[0].boxes.conf.cpu().numpy()

        # Prefer mask centroids over bbox centres when available.
        masks = results[0].masks
        use_masks = (masks is not None and len(masks.xy) == len(boxes))

        # --- Determine direction-reference center ---
        if self.center_point_rel:
            center_x = self.center_point_rel[0] * frame_w
            center_y = self.center_point_rel[1] * frame_h
        else:
            # Try the center-class detection first.
            center_x, center_y = None, None
            for idx, (box, cid) in enumerate(zip(boxes, class_ids)):
                if cid in class_to_zone_type and class_to_zone_type[cid] == 'center':
                    if use_masks and idx < len(masks.xy):
                        pts = masks.xy[idx]
                        center_x, center_y = pts[:, 0].mean(), pts[:, 1].mean()
                    else:
                        x1, y1, x2, y2 = box.tolist()
                        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
                    break
            # Fall back to the average of all detection centres.
            if center_x is None:
                all_cx, all_cy = [], []
                for idx, box in enumerate(boxes):
                    if use_masks and idx < len(masks.xy):
                        pts = masks.xy[idx]
                        all_cx.append(pts[:, 0].mean())
                        all_cy.append(pts[:, 1].mean())
                    else:
                        x1, y1, x2, y2 = box.tolist()
                        all_cx.append((x1 + x2) / 2)
                        all_cy.append((y1 + y2) / 2)
                center_x = sum(all_cx) / len(all_cx) if all_cx else frame_w / 2
                center_y = sum(all_cy) / len(all_cy) if all_cy else frame_h / 2

        best_by_name = {}
        for idx, (box, class_id, conf) in enumerate(zip(boxes, class_ids, confs)):
            if class_id not in class_to_zone_type:
                continue
            zone_type = class_to_zone_type[class_id]
            x1, y1, x2, y2 = box.tolist()
            x1 = max(0, min(x1, frame_w))
            y1 = max(0, min(y1, frame_h))
            x2 = max(0, min(x2, frame_w))
            y2 = max(0, min(y2, frame_h))

            # Use mask centroid for direction when available.
            if use_masks and idx < len(masks.xy):
                pts = masks.xy[idx]
                cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            else:
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

            if zone_type == 'center':
                name = 'center'
            elif zone_type == 'open_arm':
                direction = 'north' if cy < center_y else 'south'
                name = f'open_{direction}'
            elif zone_type == 'closed_arm':
                direction = 'west' if cx < center_x else 'east'
                name = f'closed_{direction}'
            else:
                name = zone_type

            # Keep only the highest-confidence box per zone name.
            if name in best_by_name and conf <= best_by_name[name][0]:
                continue
            best_by_name[name] = (conf, Zone(
                name=name,
                zone_type=zone_type,
                x1=x1, y1=y1, x2=x2, y2=y2,
                color=zone_colors.get(zone_type, '#FFFFFF'),
            ))

        return [z for _, z in best_by_name.values()], None

    @staticmethod
    def _classify_field_class(class_name):
        name_lower = class_name.lower().strip()
        if any(kw in name_lower for kw in ['center', 'centre', 'middle', 'hub']):
            return 'center'
        if any(kw in name_lower for kw in ['open', 'open_arm', 'open arm']):
            return 'open_arm'
        if any(kw in name_lower for kw in ['closed', 'closed_arm', 'closed arm',
                                            'enclosed', 'wall']):
            return 'closed_arm'
        if '\u4e2d\u5fc3' in name_lower or '\u4e2d\u592e' in name_lower:
            return 'center'
        if '\u5f00\u653e' in name_lower or '\u5f00\u81c2' in name_lower:
            return 'open_arm'
        if '\u5c01\u95ed' in name_lower or '\u95ed' in name_lower or '\u5173\u95ed' in name_lower or '\u95ed\u81c2' in name_lower:
            return 'closed_arm'
        return None

    def _swap_open_closed_arms(self):
        """Swap open_arm <-> closed_arm labels on the base ROI.

        Useful after auto detection with a single-class field model, where
        arm types come from the default layout orientation and may be flipped.
        Geometry (boxes/polygons) is untouched; metrics use zone_type.
        """
        if not self.base_roi_manager or not self.base_roi_manager.is_calibrated:
            QMessageBox.warning(self, "Warning",
                                "Please run Auto Detect ROI or complete calibration first")
            return
        swapped = 0
        for zone in self.base_roi_manager.zones:
            if zone.zone_type == 'open_arm':
                zone.zone_type = 'closed_arm'
                zone.name = zone.name.replace('open', 'closed')
                zone.color = '#f87171'
                swapped += 1
            elif zone.zone_type == 'closed_arm':
                zone.zone_type = 'open_arm'
                zone.name = zone.name.replace('closed', 'open')
                zone.color = '#34d399'
                swapped += 1
        if swapped == 0:
            QMessageBox.information(self, "Info", "No open/closed arm zones to swap")
            return
        self._update_preview()
        self.status_label.setText(f"Swapped open/closed arm labels ({swapped} zones)")

    # ========== Auto ROI – all videos ==========

    def _detect_roi_params(self, results, frame_w, frame_h):
        """Extract ROI parameters (center, scale, angle, dims) from one frame.

        Tries the segmentation contour first (independent arm length/width
        fit); falls back to the bounding box.  Returns a dict with keys
        ``{cx, cy, roi_scale, angle, frame_shape, method}`` plus, for the
        contour method, ``{arm_length, arm_width, center_size}``; or *None*
        when nothing is detected.
        """
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None

        config = {
            'center_size': self.center_size_spin.value(),
            'arm_length': self.arm_length_spin.value(),
            'arm_width': self.arm_width_spin.value(),
        }
        default_span = 2 * (config['center_size'] / 2 + config['arm_length'])
        if default_span <= 0:
            return None

        # --- Try segmentation contour (independent length/width fit) ---
        masks = results[0].masks
        if masks is not None and len(masks.xy) > 0:
            best_contour = max(masks.xy,
                               key=lambda c: cv2.contourArea(c.astype(np.int32)))
            contour = best_contour.astype(np.int32)
            if len(contour) >= 5:
                geo = self._measure_cross_geometry(contour)
                if geo is not None:
                    _MARGIN = 0.95
                    arm_length = max(1.0, geo['arm_length'] * _MARGIN)
                    arm_width = max(1.0, geo['arm_width'] * _MARGIN)
                    return {'cx': geo['cx'], 'cy': geo['cy'],
                            'roi_scale': 1.0,
                            'angle': geo['angle'],
                            'arm_length': arm_length,
                            'arm_width': arm_width,
                            'center_size': arm_width,
                            'frame_shape': (frame_h, frame_w),
                            'method': 'contour'}
                # Geometry fit failed → bbox-style single scale on the rect.
                rect = cv2.minAreaRect(contour)
                (cx, cy), (w, h), _rect_angle = rect
                _swapped = w < h
                if _swapped:
                    w, h = h, w
                angle = _rect_angle
                if _swapped:
                    angle += 90.0
                while angle > 90:
                    angle -= 180
                while angle <= -90:
                    angle += 180
                span = min(w, h)
                if span <= 0:
                    return None
                return {'cx': cx, 'cy': cy,
                        'roi_scale': span / default_span,
                        'angle': angle,
                        'frame_shape': (frame_h, frame_w),
                        'method': 'contour'}

        # --- Fallback: bounding box ---
        boxes = results[0].boxes
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy().tolist()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        span = min(x2 - x1, y2 - y1)
        if span > 0:
            return {'cx': cx, 'cy': cy,
                    'roi_scale': span / default_span,
                    'angle': 0.0,
                    'frame_shape': (frame_h, frame_w),
                    'method': 'bbox'}
        return None

    def _build_roi_from_params(self, params):
        """Build ``base_roi_manager`` from detected parameters."""
        frame_h, frame_w = params['frame_shape']

        # Use fitted dimensions when available (contour method); otherwise
        # fall back to the current spinbox values (bbox method).
        if 'arm_length' in params:
            arm_length = params['arm_length']
            arm_width = params['arm_width']
            center_size = params.get('center_size', arm_width)
            for spin, val in ((self.center_size_spin, center_size),
                              (self.arm_length_spin, arm_length),
                              (self.arm_width_spin, arm_width)):
                spin.blockSignals(True)
                spin.setValue(int(round(val)))
                spin.blockSignals(False)
        else:
            center_size = self.center_size_spin.value()
            arm_length = self.arm_length_spin.value()
            arm_width = self.arm_width_spin.value()

        config = {
            'center_size': center_size,
            'arm_length': arm_length,
            'arm_width': arm_width,
            'wall_height': ROIManager.DEFAULT_CONFIG['wall_height'],
        }
        scale = 1.0
        if len(self.scale_points_rel) == 2:
            p1 = (self.scale_points_rel[0][0] * frame_w,
                  self.scale_points_rel[0][1] * frame_h)
            p2 = (self.scale_points_rel[1][0] * frame_w,
                  self.scale_points_rel[1][1] * frame_h)
            pixel_dist = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
            if pixel_dist > 1e-6:
                scale = self.known_distance.value() / pixel_dist

        self.base_roi_manager = ROIManager()
        self.base_roi_manager.DEFAULT_CONFIG = config
        self.base_roi_manager.create_default_zones(
            params['cx'], params['cy'], scale=scale, roi_scale=params['roi_scale'])
        if abs(params['angle']) > 0.5:
            self.base_roi_manager.rotate_zones(
                params['cx'], params['cy'], params['angle'])
        self.base_roi_manager._calibration_frame_shape = (frame_h, frame_w)
        self.base_roi_manager.is_calibrated = True

        self.center_point_rel = (params['cx'] / frame_w, params['cy'] / frame_h)
        self.center_point = (int(params['cx']), int(params['cy']))

        # Persist detected scale/angle for _rebuild_base_roi.
        self.base_params['scale'] = params['roi_scale']
        self.base_params['rotate'] = params['angle'] if abs(params['angle']) > 0.5 else 0.0
        self.roi_scale_factor = params['roi_scale']
        self.rotation_angle = self.base_params['rotate']
        self.roi_scale_spin.blockSignals(True)
        self.roi_scale_spin.setValue(self.roi_scale_factor)
        self.roi_scale_spin.blockSignals(False)
        self.roi_rotate_spin.blockSignals(True)
        self.roi_rotate_spin.setValue(self.rotation_angle)
        self.roi_rotate_spin.blockSignals(False)

    def _auto_roi_all_videos(self):
        """Detect the maze contour in every video and fit ROI automatically.

        The first successfully detected video becomes the calibration
        reference; all other videos receive per-video adjustments computed
        from their own detection relative to the auto-scaled base ROI.
        """
        if not os.path.isfile(DEFAULT_FIELD_MODEL):
            QMessageBox.warning(self, "Warning",
                                f"Field model not found: {DEFAULT_FIELD_MODEL}")
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            QMessageBox.warning(self, "Warning",
                                "Please install ultralytics: pip install ultralytics")
            return

        try:
            if self._field_model is None:
                self._field_model = YOLO(DEFAULT_FIELD_MODEL)

            conf = self.field_conf_spin.value()
            detections = []  # per-video params or None

            for i, video_path in enumerate(self.video_paths):
                frame = self._load_frame(i)
                if frame is None:
                    detections.append(None)
                    continue
                fh, fw = frame.shape[:2]
                results = self._field_model(frame, verbose=False, conf=conf)
                detections.append(self._detect_roi_params(results, fw, fh))

            # First successful detection → calibration base.
            base_idx = next((i for i, d in enumerate(detections) if d is not None), None)
            if base_idx is None:
                QMessageBox.warning(self, "Warning",
                                    "No maze detected in any video. "
                                    "Try lowering the confidence threshold.")
                return

            base = detections[base_idx]
            self._build_roi_from_params(base)
            self._calibration_video_index = base_idx

            # Per-video adjustments for every other video.
            self.per_video_params = {}
            base_h, base_w = base['frame_shape']
            for i, det in enumerate(detections):
                if i == base_idx or det is None:
                    continue
                fh, fw = det['frame_shape']
                # Where the auto-scaled base center would land.
                bx = base['cx'] * fw / base_w
                by = base['cy'] * fh / base_h
                offset_x = det['cx'] - bx
                offset_y = det['cy'] - by
                # Scale ratio (average of x/y resolution ratios).
                avg_res = ((fw / base_w) + (fh / base_h)) / 2.0
                scale_factor = det['roi_scale'] / (base['roi_scale'] * avg_res) \
                    if base['roi_scale'] * avg_res > 1e-6 else 1.0
                rotate_diff = det['angle'] - base['angle']
                self.per_video_params[i] = {
                    'scale': round(scale_factor, 4),
                    'rotate': round(rotate_diff, 2),
                    'offset_x': round(offset_x, 1),
                    'offset_y': round(offset_y, 1),
                }

            # Refresh UI to the calibration video.
            self.calibration_mode = "done"
            self.step3_btn.setChecked(True)
            # _build_roi_from_params already stored scale/rotate; reset offset.
            self.base_params['offset_x'] = 0.0
            self.base_params['offset_y'] = 0.0
            if self.current_index != base_idx:
                self.current_index = base_idx
                self._switch_video()
            else:
                self._update_preview()

            detected_count = sum(1 for d in detections if d is not None)
            methods = {d['method'] for d in detections if d is not None}
            method_str = '/'.join(sorted(methods))
            self.status_label.setText(
                f"Auto ROI: {detected_count}/{len(self.video_paths)} videos "
                f"({method_str}) | Base: #{base_idx + 1} "
                f"{os.path.basename(self.video_paths[base_idx])}")

        except Exception as e:
            import traceback
            QMessageBox.critical(self, "Error",
                                 f"Auto ROI All Videos failed: {str(e)}\n"
                                 f"{traceback.format_exc()}")

    def _prev_video(self):
        """Switch to previous video in the list."""
        if self.current_index > 0:
            self._save_current_params()
            self.current_index -= 1
            self._switch_video()

    def _next_video(self):
        """Switch to next video in the list."""
        if self.current_index < len(self.video_paths) - 1:
            self._save_current_params()
            self.current_index += 1
            self._switch_video()

    def _switch_video(self):
        """Load new video frame and re-apply current ROI transform."""
        frame = self._load_frame(self.current_index)
        if frame is None:
            QMessageBox.warning(self, "Warning", "Cannot load video frame")
            return
        self.original_image = frame
        self.current_image = frame.copy()
        # Convert relative coordinates to absolute for new resolution (display only)
        h, w = frame.shape[:2]
        if self.center_point_rel:
            self.center_point = (int(self.center_point_rel[0] * w), int(self.center_point_rel[1] * h))
        self.scale_points = []
        for pt_rel in self.scale_points_rel:
            self.scale_points.append((int(pt_rel[0] * w), int(pt_rel[1] * h)))
        self.video_index_label.setText(f"{self.current_index + 1} / {len(self.video_paths)}")
        self.video_name_label.setText(os.path.basename(self.video_paths[self.current_index]))
        self._update_nav_buttons()
        # Load per-video parameters
        self._load_video_params(self.current_index)
        # Update preview (base ROI auto-scaled + extra adjustments)
        self._update_preview()

    def _update_nav_buttons(self):
        self.btn_prev_video.setEnabled(self.current_index > 0)
        self.btn_next_video.setEnabled(self.current_index < len(self.video_paths) - 1)

    def _on_mouse_press(self, event):
        if self.calibration_mode == "center":
            pos = self._get_image_pos(event.pos())
            if pos:
                h, w = self.original_image.shape[:2]
                self.center_point_rel = (pos[0] / w, pos[1] / h)
                self.center_point = pos
                self._calibration_video_index = self.current_index
                self.calibration_mode = "scale"
                self.status_label.setText("Step 2: Click scale bar start (or skip)")
                self.step2_btn.setChecked(True)
                self._update_image()
        elif self.calibration_mode == "scale":
            pos = self._get_image_pos(event.pos())
            if pos:
                if len(self.scale_points_rel) < 2:
                    h, w = self.original_image.shape[:2]
                    self.scale_points_rel.append((pos[0] / w, pos[1] / h))
                    self.scale_points.append(pos)
                    if len(self.scale_points_rel) == 2:
                        self.calibration_mode = "done"
                        self.status_label.setText("Step 3: Adjust ROI with mouse or spinboxes")
                        self.step3_btn.setChecked(True)
                    self._update_image()
        elif self.calibration_mode == "done":
            # ROI transform with mouse drag
            if self._mouse_mode in ("roi_scale", "roi_rotate", "roi_move"):
                self._roi_drag_start = event.pos()
                self._roi_start_scale = self.roi_scale_factor
                self._roi_start_angle = self.rotation_angle
                self._roi_start_offset = (self.roi_offset_x, self.roi_offset_y)
            elif self._mouse_mode == "view":
                self._view_drag_start = event.pos()
                self._view_start_pan = (self.pan_x, self.pan_y)

    def _on_mouse_move(self, event):
        pos = self._get_image_pos(event.pos())
        if pos:
            self.status_label.setText(f"Mouse: ({pos[0]}, {pos[1]})")

        # ROI transform drag
        if self.calibration_mode == "done" and self._roi_drag_start is not None:
            dx = event.pos().x() - self._roi_drag_start.x()
            dy = event.pos().y() - self._roi_drag_start.y()
            if self._mouse_mode == "roi_scale":
                # Drag up/down to scale
                scale_delta = -dy * 0.005
                new_scale = max(0.1, min(5.0, self._roi_start_scale + scale_delta))
                self.roi_scale_factor = round(new_scale, 2)
                self.roi_scale_spin.setValue(self.roi_scale_factor)
                self._apply_transform()
            elif self._mouse_mode == "roi_rotate":
                # Drag left/right to rotate
                angle_delta = dx * 0.2
                new_angle = max(-180, min(180, self._roi_start_angle + angle_delta))
                self.rotation_angle = round(new_angle, 1)
                self.roi_rotate_spin.setValue(self.rotation_angle)
                self._apply_transform()
            elif self._mouse_mode == "roi_move":
                move_x = self._roi_start_offset[0] + dx / max(self.scale_factor, 1e-6)
                move_y = self._roi_start_offset[1] + dy / max(self.scale_factor, 1e-6)
                self.roi_offset_x = round(move_x, 1)
                self.roi_offset_y = round(move_y, 1)
                self.roi_offset_x_spin.setValue(self.roi_offset_x)
                self.roi_offset_y_spin.setValue(self.roi_offset_y)
                self._apply_transform()

        if self._mouse_mode == "view" and self._view_drag_start is not None:
            dx = event.pos().x() - self._view_drag_start.x()
            dy = event.pos().y() - self._view_drag_start.y()
            self.pan_x = self._view_start_pan[0] + dx
            self.pan_y = self._view_start_pan[1] + dy
            self._update_image()

    def _on_mouse_release(self, event):
        self._roi_drag_start = None
        self._view_drag_start = None

    def _on_wheel(self, event):
        if self._mouse_mode == "view":
            delta = event.angleDelta().y()
            if delta > 0:
                self.scale_factor *= 1.1
            else:
                self.scale_factor *= 0.9
            self.scale_factor = max(0.1, min(5.0, self.scale_factor))
            self._update_image()

    def _get_image_pos(self, widget_pos):
        label_rect = self.image_label.rect()
        img_w = int(self.original_image.shape[1] * self.scale_factor)
        img_h = int(self.original_image.shape[0] * self.scale_factor)
        offset_x = (label_rect.width() - img_w) // 2 + self.pan_x
        offset_y = (label_rect.height() - img_h) // 2 + self.pan_y
        x = int((widget_pos.x() - offset_x) / self.scale_factor)
        y = int((widget_pos.y() - offset_y) / self.scale_factor)
        if 0 <= x < self.original_image.shape[1] and 0 <= y < self.original_image.shape[0]:
            return (x, y)
        return None

    def _update_image(self):
        display = self.current_image.copy()
        if self.center_point:
            cv2.circle(display, self.center_point, 8, (0, 255, 0), -1)
            cv2.circle(display, self.center_point, 8, (255, 255, 255), 2)
            cv2.putText(display, "Center", (self.center_point[0] + 10, self.center_point[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        for i, pt in enumerate(self.scale_points):
            color = (255, 0, 0) if i == 0 else (0, 0, 255)
            cv2.circle(display, pt, 6, color, -1)
            cv2.putText(display, f"S{i+1}", (pt[0] + 10, pt[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if len(self.scale_points) == 2:
            cv2.line(display, self.scale_points[0], self.scale_points[1], (255, 255, 0), 2)
        display = cv2.resize(display, None, fx=self.scale_factor, fy=self.scale_factor,
                          interpolation=cv2.INTER_LINEAR)
        rgb_image = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.image_label.setPixmap(pixmap)

    def _on_roi_scale_spin_changed(self, value):
        self.roi_scale_factor = value
        self._apply_transform()

    def _on_roi_rotate_spin_changed(self, value):
        self.rotation_angle = value
        self._apply_transform()

    def _on_roi_offset_spin_changed(self, _value):
        self.roi_offset_x = self.roi_offset_x_spin.value()
        self.roi_offset_y = self.roi_offset_y_spin.value()
        self._apply_transform()

    def _auto_scale(self):
        if len(self.scale_points_rel) != 2:
            return
        cal_frame = self._load_frame(self._calibration_video_index)
        if cal_frame is None:
            return
        cal_h, cal_w = cal_frame.shape[:2]
        p1 = (int(self.scale_points_rel[0][0] * cal_w), int(self.scale_points_rel[0][1] * cal_h))
        p2 = (int(self.scale_points_rel[1][0] * cal_w), int(self.scale_points_rel[1][1] * cal_h))
        pixel_dist = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
        if pixel_dist <= 1e-6:
            QMessageBox.warning(self, "Warning", "Scale points are too close. Please select two distinct points.")
            return
        real_dist = self.known_distance.value()
        scale = real_dist / pixel_dist
        self.status_label.setText(f"Scale: {scale:.4f} mm/pixel")
        if self.calibration_mode == "done":
            self._apply_transform()

    def _preview_roi(self):
        self._apply_transform()

    def _reset(self):
        self.calibration_mode = "center"
        self.center_point = None
        self.center_point_rel = None
        self.scale_points = []
        self.scale_points_rel = []
        self.base_roi_manager = ROIManager()
        self.current_image = self.original_image.copy()
        self.base_params = {'scale': 1.0, 'rotate': 0.0, 'offset_x': 0.0, 'offset_y': 0.0}
        self.roi_scale_factor = 1.0
        self.rotation_angle = 0.0
        self.roi_offset_x = 0.0
        self.roi_offset_y = 0.0
        self.pan_x = 0
        self.pan_y = 0
        self.per_video_params = {}
        self.roi_scale_spin.setValue(1.0)
        self.roi_rotate_spin.setValue(0.0)
        self.roi_offset_x_spin.setValue(0.0)
        self.roi_offset_y_spin.setValue(0.0)
        self.step1_btn.setChecked(True)
        self.status_label.setText("Step 1: Click maze center point")
        self._update_image()

    def _on_accept(self):
        self._save_current_params()
        if self.base_roi_manager and self.base_roi_manager.is_calibrated:
            self.accept()
        else:
            QMessageBox.warning(self, "Warning", "Please complete ROI calibration")

    def get_roi_manager(self):
        return self.base_roi_manager

    def get_per_video_adjustments(self):
        self._save_current_params()
        return self.per_video_params