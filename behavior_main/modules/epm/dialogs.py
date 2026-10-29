import math
import os
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QHBoxLayout, QVBoxLayout, QWidget, QLabel, QPushButton,
    QGroupBox, QGridLayout, QSpinBox, QDoubleSpinBox, QTextEdit,
    QMessageBox, QDialogButtonBox, QSplitter, QRadioButton, QScrollArea,
    QApplication
)
from PyQt5.QtCore import Qt, QEvent
from PyQt5.QtGui import QImage, QPixmap

from .roi_manager import ROIManager
from .models import Zone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if getattr(sys, "frozen", False):
    # Packaged with PyInstaller: bundled models live under sys._MEIPASS
    # (see BehaviorPlatform.spec, datas section).
    DEFAULT_FIELD_MODEL = os.path.join(sys._MEIPASS, "epm_analyzer", "model", "field.pt")
else:
    DEFAULT_FIELD_MODEL = os.path.join(SCRIPT_DIR, "..", "..", "..", "epm_analyzer", "model", "field.pt")


class ROICalibrationDialog(QDialog):
    def __init__(self, video_paths: list, current_index: int = 0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ROI Calibration")
        self.setMinimumSize(1400, 1000)
        self.video_paths = video_paths
        self.current_index = current_index
        self.original_image = self._load_frame(current_index)
        if self.original_image is None:
            raise ValueError(f"Cannot read frame from video: {video_paths[current_index]}")
        self.current_image = self.original_image.copy()
        self.display_image = self.original_image.copy()
        self.scale_factor = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.calibration_mode = "center"
        self.center_point_rel = None
        self.scale_points_rel = []
        self.center_point = None
        self.scale_points = []
        self.base_roi_manager = ROIManager()
        self.roi_scale_factor = 1.0
        self.rotation_angle = 0.0
        self._mouse_mode = "view"
        self._roi_drag_start = None
        self._roi_start_scale = 1.0
        self._roi_start_angle = 0.0
        self._roi_start_offset = (0.0, 0.0)
        self._view_drag_start = None
        self._view_start_pan = (0, 0)
        self.roi_offset_x = 0.0
        self.roi_offset_y = 0.0
        self._calibration_video_index = 0
        self.per_video_params = {}
        self.per_video_roi_managers = {}  # {video_index: ROIManager} from per-video seg-fit
        self._field_model = None
        self._manual_capture = False
        self._manual_step = 0
        self.manual_points_rel = []  # [center, N, S, W, E] relative coords
        self._manual_cross_active = False  # base ROI built from a manual cross
        self._manual_frame_shape = None    # frame the cross was clicked on
        self._setup_ui()
        self._update_nav_buttons()
        self._update_image()

    def _load_frame(self, index):
        if 0 <= index < len(self.video_paths):
            cap = cv2.VideoCapture(self.video_paths[index])
            ret, frame = cap.read()
            cap.release()
            if ret:
                return frame
        return None

    def load_frame(self, index):
        return self._load_frame(index)

    @property
    def calibration_video_index(self):
        return self._calibration_video_index

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #f1f5f9; border: 2px solid #cbd5e1;")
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

        nav_group = QGroupBox("Video Navigation")
        nav_layout = QHBoxLayout(nav_group)
        self.btn_prev_video = QPushButton("Previous Video")
        self.btn_prev_video.clicked.connect(self._prev_video)
        nav_layout.addWidget(self.btn_prev_video)
        self.video_index_label = QLabel(f"{self.current_index + 1} / {len(self.video_paths)}")
        self.video_index_label.setAlignment(Qt.AlignCenter)
        self.video_index_label.setStyleSheet("font-weight: bold; color: #1e293b;")
        nav_layout.addWidget(self.video_index_label)
        self.btn_next_video = QPushButton("Next Video")
        self.btn_next_video.clicked.connect(self._next_video)
        nav_layout.addWidget(self.btn_next_video)
        right_layout.addWidget(nav_group)

        self.video_name_label = QLabel(os.path.basename(self.video_paths[self.current_index]))
        self.video_name_label.setStyleSheet("color: #64748b; font-size: 11px;")
        self.video_name_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.video_name_label)

        apply_all_btn = QPushButton("Apply ROI to All Videos")
        apply_all_btn.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; "
            "border: none; border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #047857; }")
        apply_all_btn.clicked.connect(self._apply_roi_to_all)
        right_layout.addWidget(apply_all_btn)

        auto_roi_group = QGroupBox("Auto Detect ROI (field.pt)")
        auto_roi_layout = QGridLayout(auto_roi_group)
        auto_roi_layout.addWidget(QLabel("Confidence:"), 0, 0)
        self.field_conf_spin = QDoubleSpinBox()
        self.field_conf_spin.setRange(0.05, 1.0)
        self.field_conf_spin.setValue(0.25)
        self.field_conf_spin.setSingleStep(0.05)
        self.field_conf_spin.setDecimals(2)
        auto_roi_layout.addWidget(self.field_conf_spin, 0, 1)
        self.btn_auto_detect_roi = QPushButton("Auto Detect ROI")
        self.btn_auto_detect_roi.setStyleSheet(
            "QPushButton { background-color: #fbbf24; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #f59e0b; }")
        self.btn_auto_detect_roi.clicked.connect(self._auto_detect_roi)
        auto_roi_layout.addWidget(self.btn_auto_detect_roi, 1, 0, 1, 2)
        self.btn_swap_arms = QPushButton("Swap Open/Closed Arms")
        self.btn_swap_arms.setStyleSheet(
            "QPushButton { background-color: #0284c7; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 6px; }"
            "QPushButton:hover { background-color: #0369a1; }")
        self.btn_swap_arms.clicked.connect(self._swap_open_closed_arms)
        auto_roi_layout.addWidget(self.btn_swap_arms, 2, 0, 1, 2)
        self.btn_auto_fit_seg = QPushButton("Auto Fit (Segmentation)")
        self.btn_auto_fit_seg.setStyleSheet(
            "QPushButton { background-color: #a78bfa; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #8b5cf6; }")
        self.btn_auto_fit_seg.clicked.connect(self._auto_fit_from_segmentation)
        auto_roi_layout.addWidget(self.btn_auto_fit_seg, 3, 0, 1, 2)
        self.btn_auto_fit_all = QPushButton("Auto Fit All Videos (Segmentation)")
        self.btn_auto_fit_all.setStyleSheet(
            "QPushButton { background-color: #a78bfa; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #8b5cf6; }")
        self.btn_auto_fit_all.clicked.connect(self._auto_fit_all_videos)
        auto_roi_layout.addWidget(self.btn_auto_fit_all, 4, 0, 1, 2)
        right_layout.addWidget(auto_roi_group)

        manual_group = QGroupBox("Manual Calibration (Draw Cross)")
        manual_layout = QVBoxLayout(manual_group)
        self.btn_manual_cross = QPushButton("Draw Cross: Center + 4 Arm Tips")
        self.btn_manual_cross.setStyleSheet(
            "QPushButton { background-color: #0ea5e9; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #0284c7; }")
        self.btn_manual_cross.clicked.connect(self._start_manual_cross)
        manual_layout.addWidget(self.btn_manual_cross)
        manual_help = QLabel(
            "Click the maze center, then the 4 arm tips in order:\n"
            "North (top), South (bottom), West (left), East (right).\n"
            "N/S tips become open arms, W/E closed arms\n"
            "(use Swap Open/Closed Arms to flip).")
        manual_help.setWordWrap(True)
        manual_help.setStyleSheet("color: #64748b; font-size: 11px;")
        manual_layout.addWidget(manual_help)
        right_layout.addWidget(manual_group)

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

        param_group = QGroupBox("Maze Parameters (mm)")
        param_layout = QGridLayout(param_group)
        param_layout.addWidget(QLabel("Center Size:"), 0, 0)
        self.center_size_spin = QSpinBox()
        self.center_size_spin.setRange(10, 200)
        self.center_size_spin.setValue(60)
        self.center_size_spin.valueChanged.connect(self._on_maze_param_changed)
        param_layout.addWidget(self.center_size_spin, 0, 1)
        param_layout.addWidget(QLabel("Arm Length:"), 1, 0)
        self.arm_length_spin = QSpinBox()
        self.arm_length_spin.setRange(50, 500)
        self.arm_length_spin.setValue(200)
        self.arm_length_spin.valueChanged.connect(self._on_maze_param_changed)
        param_layout.addWidget(self.arm_length_spin, 1, 1)
        param_layout.addWidget(QLabel("Arm Width:"), 2, 0)
        self.arm_width_spin = QSpinBox()
        self.arm_width_spin.setRange(10, 150)
        self.arm_width_spin.setValue(60)
        self.arm_width_spin.valueChanged.connect(self._on_maze_param_changed)
        param_layout.addWidget(self.arm_width_spin, 2, 1)
        right_layout.addWidget(param_group)

        roi_transform_group = QGroupBox("ROI Transform")
        roi_transform_layout = QGridLayout(roi_transform_group)
        roi_transform_layout.addWidget(QLabel("Mouse Mode:"), 0, 0)
        self.mouse_mode_label = QLabel("View (scroll to zoom)")
        self.mouse_mode_label.setStyleSheet("color: #64748b;")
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

        scale_group = QGroupBox("Scale Settings")
        scale_layout = QGridLayout(scale_group)
        scale_layout.addWidget(QLabel("Known Distance (mm):"), 0, 0)
        self.known_distance = QSpinBox()
        self.known_distance.setRange(1, 1000)
        self.known_distance.setValue(300)
        self.known_distance.valueChanged.connect(self._on_maze_param_changed)
        scale_layout.addWidget(self.known_distance, 0, 1)
        self.auto_scale_btn = QPushButton("Auto Calculate Scale")
        self.auto_scale_btn.clicked.connect(self._auto_scale)
        scale_layout.addWidget(self.auto_scale_btn, 1, 0, 1, 2)
        right_layout.addWidget(scale_group)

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
        help_text.setText("Steps:\n1. Click maze center\n2. Click scale bar endpoints (optional)\n3. Adjust ROI with mouse drag or spinboxes\n4. Use Previous/Next Video to preview ROI on all videos\n5. Click 'Apply ROI to All' to copy current settings to all videos\n6. Preview and confirm\n7. Note: segmentation Auto Fit has no physical scale (distances stay in px)\n\nMouse: View=scroll zoom, Scale=drag up/down, Rotate=drag left/right")
        right_layout.addWidget(help_text)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        right_layout.addWidget(button_box)
        right_layout.addStretch()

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

        for spin in (self.field_conf_spin, self.center_size_spin,
                     self.arm_length_spin, self.arm_width_spin,
                     self.roi_scale_spin, self.roi_rotate_spin,
                     self.roi_offset_x_spin, self.roi_offset_y_spin,
                     self.known_distance):
            spin.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and isinstance(obj, (QSpinBox, QDoubleSpinBox)):
            return True
        return super().eventFilter(obj, event)

    def _set_mouse_mode(self, mode):
        self._mouse_mode = mode
        self.btn_mode_view.setChecked(mode == "view")
        self.btn_mode_scale.setChecked(mode == "roi_scale")
        self.btn_mode_rotate.setChecked(mode == "roi_rotate")
        self.btn_mode_move.setChecked(mode == "roi_move")
        labels = {"view": "View (scroll zoom, drag pan)", "roi_scale": "Scale ROI (drag up/down)",
                  "roi_rotate": "Rotate ROI (drag left/right)", "roi_move": "Move ROI (drag to translate)"}
        self.mouse_mode_label.setText(labels.get(mode, ""))

    def _save_current_params(self):
        if self.calibration_mode != "done":
            return
        self.per_video_params[self.current_index] = {
            'scale': self.roi_scale_factor, 'rotate': self.rotation_angle,
            'offset_x': self.roi_offset_x, 'offset_y': self.roi_offset_y}

    def _load_video_params(self, index):
        params = self.per_video_params.get(index, {})
        self.roi_scale_factor = params.get('scale', 1.0)
        self.rotation_angle = params.get('rotate', 0.0)
        self.roi_offset_x = params.get('offset_x', 0.0)
        self.roi_offset_y = params.get('offset_y', 0.0)
        for spin, val in [(self.roi_scale_spin, self.roi_scale_factor),
                          (self.roi_rotate_spin, self.rotation_angle),
                          (self.roi_offset_x_spin, self.roi_offset_x),
                          (self.roi_offset_y_spin, self.roi_offset_y)]:
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)

    def _rebuild_base_roi(self):
        """Rebuild the SOURCE ROI from the clicked center + maze-parameter
        spinboxes, at identity transform (no scale/rotate/offset baked in).
        User adjustments live in per_video_params and are applied on top via
        ROIManager.transform() at preview / analysis time."""
        if not self.center_point_rel:
            return
        cal_frame = self._load_frame(self._calibration_video_index)
        if cal_frame is None:
            return
        cal_h, cal_w = cal_frame.shape[:2]
        center_x = int(self.center_point_rel[0] * cal_w)
        center_y = int(self.center_point_rel[1] * cal_h)
        config = {
            'center_size': self.center_size_spin.value(),
            'arm_length': self.arm_length_spin.value(),
            'arm_width': self.arm_width_spin.value(),
            'wall_height': ROIManager.DEFAULT_CONFIG['wall_height'],
        }
        mgr = ROIManager()
        mgr.DEFAULT_CONFIG = config
        if len(self.scale_points_rel) == 2:
            p1 = (int(self.scale_points_rel[0][0] * cal_w), int(self.scale_points_rel[0][1] * cal_h))
            p2 = (int(self.scale_points_rel[1][0] * cal_w), int(self.scale_points_rel[1][1] * cal_h))
            pixel_dist = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            if pixel_dist > 1e-6:
                scale = self.known_distance.value() / pixel_dist
                mgr.scale_x = scale
                mgr.scale_y = scale
        mgr.create_default_zones(center_x, center_y, scale=mgr.scale_x, roi_scale=1.0)
        mgr._calibration_frame_shape = (cal_h, cal_w)
        mgr.is_calibrated = True
        self.base_roi_manager = mgr
        self._clear_manual_cross()

    def _update_preview(self):
        # Single unified path: pick this video's source ROI (per-video seg-fit
        # if present, else the shared base ROI), then apply that video's
        # adjustment transform (scale/rotate/offset) on top. Both source kinds
        # go through transform, so move/rotate/scale work after Auto Fit too.
        source = self.per_video_roi_managers.get(self.current_index) or self.base_roi_manager
        if not source or not source.is_calibrated:
            return
        current_h, current_w = self.original_image.shape[:2]
        preview_roi = source.get_roi_for_frame((current_h, current_w), auto_scale=True)
        params = self.per_video_params.get(self.current_index, {})
        preview_roi = preview_roi.transform(
            scale_factor=params.get('scale', 1.0), rotation_angle=params.get('rotate', 0.0),
            offset_x=params.get('offset_x', 0.0), offset_y=params.get('offset_y', 0.0))
        self.current_image = preview_roi.draw_on_image(self.original_image.copy(), alpha=0.3)
        self._update_image()
        is_seg = self.current_index in self.per_video_roi_managers
        src_label = "seg-fit" if is_seg else (
            "base" if self.current_index == self._calibration_video_index else "base+adj")
        self.status_label.setText(
            f"{os.path.basename(self.video_paths[self.current_index])} [{src_label}] | "
            f"scale {params.get('scale', 1.0):.2f}x | "
            f"move ({params.get('offset_x', 0.0):.1f}, {params.get('offset_y', 0.0):.1f}) px | "
            f"rotate {params.get('rotate', 0.0):.1f}\u00b0")

    def _apply_transform(self):
        # Store the current video's adjustment (scale/rotate/offset) uniformly
        # for every video - including the calibration video and per-video
        # seg-fit ROIs. The source ROI itself is not rebuilt here; adjustments
        # are applied on top at preview / analysis time via transform().
        source = self.per_video_roi_managers.get(self.current_index) or self.base_roi_manager
        if not source or not source.is_calibrated:
            return
        self.per_video_params[self.current_index] = {
            'scale': self.roi_scale_factor, 'rotate': self.rotation_angle,
            'offset_x': self.roi_offset_x, 'offset_y': self.roi_offset_y}
        self._update_preview()

    def _apply_roi_to_all(self):
        source = self.per_video_roi_managers.get(self.current_index) or self.base_roi_manager
        if not source or not source.is_calibrated:
            QMessageBox.warning(self, "Warning", "Please complete ROI calibration first")
            return
        self._save_current_params()
        current_params = self.per_video_params.get(self.current_index, {}).copy()
        for i in range(len(self.video_paths)):
            if i != self.current_index:
                self.per_video_params[i] = current_params.copy()
        QMessageBox.information(
            self, "Applied",
            "Current video's scale/rotate/offset applied to all other videos")

    def _auto_detect_roi(self):
        if not self.center_point_rel:
            QMessageBox.warning(self, "Warning", "Please mark the maze center point first")
            return
        if not os.path.isfile(DEFAULT_FIELD_MODEL):
            QMessageBox.warning(self, "Warning", f"Field model not found: {DEFAULT_FIELD_MODEL}")
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            QMessageBox.warning(self, "Warning", "Please install ultralytics: pip install ultralytics")
            return
        try:
            if self._field_model is None:
                self._field_model = YOLO(DEFAULT_FIELD_MODEL)
            frame_h, frame_w = self.original_image.shape[:2]
            results = self._field_model(self.original_image, verbose=False, conf=self.field_conf_spin.value())
            model_names = self._field_model.names
            if len(model_names) == 1:
                if not self._fit_zones_from_field_box(results, frame_w, frame_h):
                    QMessageBox.warning(self, "Warning", "No maze field detected. Try lowering the confidence threshold.")
                    return
                status = f"Auto-fitted ROI to detected field box (conf={self.field_conf_spin.value():.2f})"
            else:
                zones, err = self._map_detections_to_zones(results, frame_w, frame_h)
                if not zones:
                    QMessageBox.warning(self, "Warning", err or "No maze regions detected.")
                    return
                self._apply_detected_zones(zones, frame_w, frame_h)
                status = f"Auto-detected {len(zones)} ROI zones (conf={self.field_conf_spin.value():.2f})"
            self.calibration_mode = "done"
            self.step3_btn.setChecked(True)
            self.per_video_params = {}
            self.per_video_roi_managers = {}
            self._clear_manual_cross()
            self._load_video_params(self.current_index)
            self._update_preview()
            self.status_label.setText(status)
        except Exception as e:
            import traceback
            QMessageBox.critical(self, "Error", f"Auto ROI detection failed: {str(e)}\n{traceback.format_exc()}")

    def _fit_zones_from_field_box(self, results, frame_w, frame_h):
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return False
        boxes = results[0].boxes
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy().tolist()
        x1, y1 = max(0, min(x1, frame_w)), max(0, min(y1, frame_h))
        x2, y2 = max(0, min(x2, frame_w)), max(0, min(y2, frame_h))
        if self.center_point_rel:
            cx = self.center_point_rel[0] * frame_w
            cy = self.center_point_rel[1] * frame_h
        else:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        config = {'center_size': self.center_size_spin.value(), 'arm_length': self.arm_length_spin.value(),
                  'arm_width': self.arm_width_spin.value(), 'wall_height': ROIManager.DEFAULT_CONFIG['wall_height']}
        default_span = 2 * (config['center_size'] / 2 + config['arm_length'])
        span = min(x2 - x1, y2 - y1)
        if span <= 0 or default_span <= 0:
            return False
        roi_scale = span / default_span
        scale = 1.0
        if len(self.scale_points_rel) == 2:
            p1 = (self.scale_points_rel[0][0] * frame_w, self.scale_points_rel[0][1] * frame_h)
            p2 = (self.scale_points_rel[1][0] * frame_w, self.scale_points_rel[1][1] * frame_h)
            pixel_dist = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            if pixel_dist > 1e-6:
                scale = self.known_distance.value() / pixel_dist
        self.base_roi_manager = ROIManager()
        self.base_roi_manager.DEFAULT_CONFIG = config
        self.base_roi_manager.create_default_zones(cx, cy, scale=scale, roi_scale=roi_scale)
        self.base_roi_manager._calibration_frame_shape = (frame_h, frame_w)
        return True

    def _apply_detected_zones(self, zones, frame_w, frame_h):
        self.base_roi_manager = ROIManager()
        self.base_roi_manager.zones = zones
        self.base_roi_manager.is_calibrated = True
        self.base_roi_manager._calibration_frame_shape = (frame_h, frame_w)
        cal_center = (int(self.center_point_rel[0] * frame_w), int(self.center_point_rel[1] * frame_h))
        self.base_roi_manager.origin_x = cal_center[0]
        self.base_roi_manager.origin_y = cal_center[1]
        self.base_roi_manager.scale_x = 1.0
        self.base_roi_manager.scale_y = 1.0

    def _map_detections_to_zones(self, results, frame_w, frame_h):
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return [], None
        model_names = self._field_model.names
        class_to_zone_type = {}
        for class_id, class_name in model_names.items():
            zone_type = self._classify_field_class(class_name)
            if zone_type:
                class_to_zone_type[class_id] = zone_type
        if not class_to_zone_type:
            return [], f"Could not map class names to zone types.\nModel classes: {model_names}"
        zone_colors = {'center': '#fbbf24', 'open_arm': '#34d399', 'closed_arm': '#f87171'}
        if self.center_point_rel:
            center_x = self.center_point_rel[0] * frame_w
            center_y = self.center_point_rel[1] * frame_h
        else:
            center_x, center_y = frame_w / 2, frame_h / 2
        boxes = results[0].boxes.xyxy.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        confs = results[0].boxes.conf.cpu().numpy()
        best_by_name = {}
        for box, class_id, conf in zip(boxes, class_ids, confs):
            if class_id not in class_to_zone_type:
                continue
            zone_type = class_to_zone_type[class_id]
            x1, y1, x2, y2 = box.tolist()
            x1, y1 = max(0, min(x1, frame_w)), max(0, min(y1, frame_h))
            x2, y2 = max(0, min(x2, frame_w)), max(0, min(y2, frame_h))
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if zone_type == 'center':
                name = 'center'
            elif zone_type == 'open_arm':
                name = f'open_{"north" if cy < center_y else "south"}'
            elif zone_type == 'closed_arm':
                name = f'closed_{"west" if cx < center_x else "east"}'
            else:
                name = zone_type
            if name in best_by_name and conf <= best_by_name[name][0]:
                continue
            best_by_name[name] = (conf, Zone(name=name, zone_type=zone_type,
                x1=x1, y1=y1, x2=x2, y2=y2, color=zone_colors.get(zone_type, '#FFFFFF')))
        return [z for _, z in best_by_name.values()], None

    @staticmethod
    def _classify_field_class(class_name):
        name_lower = class_name.lower().strip()
        if any(kw in name_lower for kw in ['center', 'centre', 'middle', 'hub']):
            return 'center'
        if any(kw in name_lower for kw in ['open', 'open_arm', 'open arm']):
            return 'open_arm'
        if any(kw in name_lower for kw in ['closed', 'closed_arm', 'closed arm', 'enclosed', 'wall']):
            return 'closed_arm'
        if '\u4e2d\u5fc3' in name_lower or '\u4e2d\u592e' in name_lower:
            return 'center'
        if '\u5f00\u653e' in name_lower or '\u5f00\u81c2' in name_lower:
            return 'open_arm'
        if '\u5c01\u95ed' in name_lower or '\u95ed' in name_lower or '\u5173\u95ed' in name_lower or '\u95ed\u81c2' in name_lower:
            return 'closed_arm'
        return None

    def _swap_open_closed_arms(self):
        if not self.base_roi_manager or not self.base_roi_manager.is_calibrated:
            QMessageBox.warning(self, "Warning", "Please run Auto Detect ROI or complete calibration first")
            return
        # After "Auto Fit All Videos" each video has its own ROIManager in
        # per_video_roi_managers; base_roi_manager is just one of them (or a
        # separate object for the manual / auto-detect paths). Swap every
        # distinct manager so the change applies to all videos, in both the
        # preview and the downstream analysis (the worker reads each video's
        # own manager via per_video_roi_managers). Dedupe by identity so a
        # manager that is also the base is not double-swapped (which would
        # cancel out).
        managers = list(self.per_video_roi_managers.values())
        base_id = id(self.base_roi_manager)
        if not any(id(m) == base_id for m in managers):
            managers.append(self.base_roi_manager)
        swapped_total = 0
        for mgr in managers:
            for zone in mgr.zones:
                if zone.zone_type == 'open_arm':
                    zone.zone_type = 'closed_arm'
                    zone.name = zone.name.replace('open', 'closed')
                    zone.color = '#f87171'
                    swapped_total += 1
                elif zone.zone_type == 'closed_arm':
                    zone.zone_type = 'open_arm'
                    zone.name = zone.name.replace('closed', 'open')
                    zone.color = '#34d399'
                    swapped_total += 1
        if swapped_total == 0:
            QMessageBox.information(self, "Info", "No open/closed arm zones to swap")
            return
        self._update_preview()
        self.status_label.setText(
            f"Swapped open/closed arm labels ({swapped_total} zones across {len(managers)} ROI set(s))")

    def _ensure_field_model(self):
        """Load the field segmentation model once. Returns True if available."""
        if self._field_model is not None:
            return True
        model_path = DEFAULT_FIELD_MODEL
        if not os.path.isfile(model_path):
            QMessageBox.warning(self, "Warning", f"Field model not found: {model_path}")
            return False
        try:
            from ultralytics import YOLO
        except ImportError:
            QMessageBox.critical(self, "Error", "ultralytics not installed")
            return False
        self._field_model = YOLO(model_path)
        return True

    def _fit_segmentation_on_frame(self, frame):
        """Run YOLO-seg + geometric cross-fit on one frame.

        Returns (ROIManager, fit_info) on success, or None on failure.
        Each video gets its own fitted manager (per-video independent).
        """
        if frame is None or not self._ensure_field_model():
            return None
        try:
            results = self._field_model(frame, verbose=False,
                                        conf=self.field_conf_spin.value())
            if not results or results[0].masks is None or results[0].masks.data is None:
                return None
            masks_data = results[0].masks.data.cpu().numpy()
            largest_idx = np.argmax([m.sum() for m in masks_data])
            mask = (masks_data[largest_idx] * 255).astype(np.uint8)
            # masks.data is on the model's inference grid (e.g. 640x384 for a
            # 1280x720 frame), NOT the original resolution — resize it back to
            # the frame size, otherwise the fitted cross lands in grid
            # coordinates and does not align with the maze.
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

            from .cross_fit import fit_plus_maze, clean_mask
            mask = clean_mask(mask)
            fit = fit_plus_maze(mask, symmetric="min")

            zone_type_map = {
                "Open_South": ("open_south", "open_arm", "#34d399"),
                "Open_North": ("open_north", "open_arm", "#34d399"),
                "Closed_West": ("closed_west", "closed_arm", "#f87171"),
                "Closed_East": ("closed_east", "closed_arm", "#f87171"),
                "Center": ("center", "center", "#fbbf24"),
            }
            zones = []
            for roi_name, poly_pts in fit["rois"].items():
                name, ztype, color = zone_type_map[roi_name]
                xs = poly_pts[:, 0]
                ys = poly_pts[:, 1]
                polygon = [(float(x), float(y)) for x, y in poly_pts]
                zones.append(Zone(
                    name=name, zone_type=ztype,
                    x1=float(xs.min()), y1=float(ys.min()),
                    x2=float(xs.max()), y2=float(ys.max()),
                    color=color, polygon=polygon))

            mgr = ROIManager()
            mgr.zones = zones
            mgr.is_calibrated = True
            mgr._calibration_frame_shape = frame.shape[:2]
            # Pivot transforms (scale/rotate) around the maze center returned
            # by the fit, not the default (0,0) image origin.
            cx, cy = fit.get("center_xy", (0.0, 0.0))
            mgr.origin_x = float(cx)
            mgr.origin_y = float(cy)
            return mgr, fit
        except Exception:
            return None

    def _auto_fit_from_segmentation(self):
        """Use YOLO segmentation + geometric cross fitting for the current video."""
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "No video frame loaded")
            return
        self.status_label.setText("Running segmentation model...")
        QApplication.processEvents()
        result = self._fit_segmentation_on_frame(self.original_image)
        if result is None:
            QMessageBox.warning(self, "Warning",
                                "Segmentation fit failed on current video. "
                                "Use a YOLO-seg model (e.g. field-seg.pt).")
            self.status_label.setText("Segmentation fit failed")
            return
        mgr, fit = result
        if fit["cross_iou"] < 0.5:
            QMessageBox.warning(self, "Warning",
                                f"Fit quality low (IoU={fit['cross_iou']:.2f}). "
                                "Result may be inaccurate.")
        # store as this video's own ROI (per-video independent)
        self.per_video_roi_managers[self.current_index] = mgr
        self.base_roi_manager = mgr
        self._clear_manual_cross()
        self.calibration_mode = "done"
        self.per_video_params.pop(self.current_index, None)
        self._load_video_params(self.current_index)
        self._update_preview()
        self.status_label.setText(
            f"Cross fit: angle={fit['angle_deg']:.1f}° IoU={fit['cross_iou']:.3f} "
            f"arm_w={fit['arm_width']:.0f}px (current video, px units)")

    def _auto_fit_all_videos(self):
        """Run segmentation cross-fit on every video, each getting its own ROI."""
        if not self.video_paths:
            return
        if not self._ensure_field_model():
            return
        n = len(self.video_paths)
        self.per_video_roi_managers.clear()
        success = 0
        first_mgr = None
        for i in range(n):
            frame = self.original_image if i == self.current_index else self._load_frame(i)
            self.status_label.setText(
                f"Auto-fitting {i + 1}/{n}: {os.path.basename(self.video_paths[i])}...")
            QApplication.processEvents()
            if frame is None:
                continue
            res = self._fit_segmentation_on_frame(frame)
            if res is None:
                continue
            mgr, _fit = res
            self.per_video_roi_managers[i] = mgr
            if first_mgr is None:
                first_mgr = mgr
            success += 1
        if success == 0:
            QMessageBox.warning(self, "Warning",
                                "Segmentation fit failed for all videos. "
                                "Use a YOLO-seg model (e.g. field-seg.pt).")
            self.status_label.setText("Auto-fit all: all failed")
            return
        # use the current video's fit (or first success) as the base for preview/fallback
        self.base_roi_manager = self.per_video_roi_managers.get(
            self.current_index, first_mgr)
        base_idx = (self.current_index if self.current_index in self.per_video_roi_managers
                    else next(iter(self.per_video_roi_managers)))
        self._clear_manual_cross()
        self.calibration_mode = "done"
        self.per_video_params.clear()
        self._load_video_params(self.current_index)
        self._update_preview()
        self.status_label.setText(
            f"Auto-fit all: {success}/{n} videos fitted (per-video ROI, px units)")
        missing = [os.path.basename(self.video_paths[i])
                   for i in range(n) if i not in self.per_video_roi_managers]
        if missing:
            # Those videos have no fit of their own, so the worker falls back to
            # the shared base ROI - make sure the user knows before trusting it.
            QMessageBox.warning(
                self, "Auto Fit All",
                "Segmentation fit failed for:\n  " + "\n  ".join(missing)
                + "\n\nThose videos will be analysed with the shared ROI of "
                  f"{os.path.basename(self.video_paths[base_idx])}.")

    def _prev_video(self):
        if self.current_index > 0:
            self._save_current_params()
            self.current_index -= 1
            self._switch_video()

    def _next_video(self):
        if self.current_index < len(self.video_paths) - 1:
            self._save_current_params()
            self.current_index += 1
            self._switch_video()

    def _switch_video(self):
        frame = self._load_frame(self.current_index)
        if frame is None:
            QMessageBox.warning(self, "Warning", "Cannot load video frame")
            return
        self.original_image = frame
        self.current_image = frame.copy()
        if self._manual_capture:
            # Pending manual points are frame-relative; carrying them across a
            # video switch would mix two frames into one cross.
            self._manual_capture = False
            self._manual_step = 0
            self.manual_points_rel = []
        h, w = frame.shape[:2]
        if self.center_point_rel:
            self.center_point = (int(self.center_point_rel[0] * w), int(self.center_point_rel[1] * h))
        self.scale_points = [(int(pt[0] * w), int(pt[1] * h)) for pt in self.scale_points_rel]
        self.video_index_label.setText(f"{self.current_index + 1} / {len(self.video_paths)}")
        self.video_name_label.setText(os.path.basename(self.video_paths[self.current_index]))
        self._update_nav_buttons()
        self._load_video_params(self.current_index)
        self._update_preview()

    def _update_nav_buttons(self):
        self.btn_prev_video.setEnabled(self.current_index > 0)
        self.btn_next_video.setEnabled(self.current_index < len(self.video_paths) - 1)

    MANUAL_STEPS = [
        "Click maze center",
        "Click NORTH (top) arm tip",
        "Click SOUTH (bottom) arm tip",
        "Click WEST (left) arm tip",
        "Click EAST (right) arm tip",
    ]

    def _start_manual_cross(self):
        """Manual calibration: click the center and the 4 arm tips; zones are
        built from the clicked points (handles rotated / odd-proportion mazes)."""
        self._manual_capture = True
        self._manual_step = 0
        self.manual_points_rel = []
        self._manual_frame_shape = None  # new capture: bind to the frame in use
        self.calibration_mode = "manual"
        self.status_label.setText("Manual draw: " + self.MANUAL_STEPS[0])

    def _on_manual_click(self, pos):
        h, w = self.original_image.shape[:2]
        self.manual_points_rel.append((pos[0] / w, pos[1] / h))
        self._manual_step += 1
        if self._manual_step < len(self.MANUAL_STEPS):
            self.status_label.setText("Manual draw: " + self.MANUAL_STEPS[self._manual_step])
        else:
            self._finish_manual_cross()
        self._update_image()

    def _manual_prompt(self):
        step = min(self._manual_step, len(self.MANUAL_STEPS) - 1)
        return "Manual draw: " + self.MANUAL_STEPS[step]

    def _finish_manual_cross(self):
        if not self._build_manual_cross():
            self._manual_capture = True
            self._manual_step = 0
            self.manual_points_rel = []
            self.status_label.setText(
                "Manual draw: points too close to the centre or overlapping - "
                + self.MANUAL_STEPS[0])
            return
        self._manual_capture = False
        self.calibration_mode = "done"
        self.step3_btn.setChecked(True)
        self.per_video_params = {}
        self.per_video_roi_managers = {}
        self._load_video_params(self.current_index)
        self._update_preview()
        mgr = self.base_roi_manager
        self.status_label.setText(
            f"Manual cross drawn: {len(mgr.zones)} zones, {mgr.scale_x:.4f} mm/px")

    def _build_manual_cross(self):
        """(Re)build the manual cross ROI from the clicked points plus the
        current maze parameters (mm/px and zone geometry both depend on them).
        Returns True on success, False when the points cannot form a cross."""
        if len(self.manual_points_rel) < len(self.MANUAL_STEPS):
            return False
        if self._manual_frame_shape is None:
            self._manual_frame_shape = self.original_image.shape[:2]
            self._calibration_video_index = self.current_index
        h, w = self._manual_frame_shape
        pts = [(px * w, py * h) for px, py in self.manual_points_rel]
        center = np.array(pts[0], dtype=float)
        tips = {"north": pts[1], "south": pts[2], "west": pts[3], "east": pts[4]}
        tip_defs = {
            "north": ("open_north", "open_arm", "#34d399"),
            "south": ("open_south", "open_arm", "#34d399"),
            "west": ("closed_west", "closed_arm", "#f87171"),
            "east": ("closed_east", "closed_arm", "#f87171"),
        }
        dists = [float(np.linalg.norm(np.array(t, dtype=float) - center)) for t in tips.values()]

        # mm/px from the scale points when marked, else assume the maze
        # matches the parameter spinboxes (arm span = center/2 + arm length).
        mm_per_px = None
        if len(self.scale_points_rel) == 2:
            p1 = (self.scale_points_rel[0][0] * w, self.scale_points_rel[0][1] * h)
            p2 = (self.scale_points_rel[1][0] * w, self.scale_points_rel[1][1] * h)
            pixel_dist = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
            if pixel_dist > 1e-6:
                mm_per_px = self.known_distance.value() / pixel_dist
        if mm_per_px is None:
            span_mm = self.center_size_spin.value() / 2 + self.arm_length_spin.value()
            mm_per_px = span_mm / (sum(dists) / len(dists))
        px_per_mm = 1.0 / mm_per_px
        hc = self.center_size_spin.value() / 2 * px_per_mm
        hw = self.arm_width_spin.value() / 2 * px_per_mm

        if min(dists) < 10 or min(dists) <= hc * 1.05:
            return False

        def _unit(vec):
            n = float(np.linalg.norm(vec))
            return vec / n if n > 1e-9 else np.array([1.0, 0.0])

        def _angle_between(a, b):
            return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))

        dirs = {key: _unit(np.array(tip, dtype=float) - center)
                for key, tip in tips.items()}
        # The 4 clicks must point in clearly different directions; two arms
        # folded onto each other would silently produce a sliver cross.
        neighbours = [("north", "south"), ("south", "west"),
                      ("west", "east"), ("east", "north")]
        opposites = [("north", "south"), ("west", "east")]
        if any(_angle_between(dirs[a], dirs[b]) < 30 for a, b in neighbours):
            return False
        if any(_angle_between(dirs[a], dirs[b]) < 120 for a, b in opposites):
            return False

        axes = {}
        zones = []
        for key, tip in tips.items():
            u = dirs[key]
            v = np.array([-u[1], u[0]])
            axes[key] = u
            name, ztype, color = tip_defs[key]
            poly = [
                tuple(center - v * hw + u * hc),
                tuple(center + v * hw + u * hc),
                tuple(np.array(tip, dtype=float) + v * hw),
                tuple(np.array(tip, dtype=float) - v * hw),
            ]
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            zones.append(Zone(name=name, zone_type=ztype,
                              x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys),
                              color=color, polygon=poly))
        # Center zone: parallelogram spanned by the N and W arm axes.
        un, uw = axes["north"], axes["west"]
        poly_c = [
            tuple(center - un * hc - uw * hc),
            tuple(center + un * hc - uw * hc),
            tuple(center + un * hc + uw * hc),
            tuple(center - un * hc + uw * hc),
        ]
        xs = [p[0] for p in poly_c]
        ys = [p[1] for p in poly_c]
        # Centre first, like ROIManager.create_default_zones: get_zone_at()
        # returns the first hit, so the centre must win in the overlap region.
        zones.insert(0, Zone(name="center", zone_type="center",
                             x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys),
                             color="#fbbf24", polygon=poly_c))

        mgr = ROIManager()
        mgr.zones = zones
        mgr.is_calibrated = True
        mgr._calibration_frame_shape = (h, w)
        mgr.origin_x, mgr.origin_y = float(center[0]), float(center[1])
        mgr.scale_x = mm_per_px
        mgr.scale_y = mm_per_px

        self.base_roi_manager = mgr
        self._manual_cross_active = True
        # The clicked center doubles as the dialog's center point, so the
        # maze-parameter path and Auto Detect ROI (field.pt) keep working.
        self.center_point_rel = (float(center[0]) / w, float(center[1]) / h)
        self.center_point = (int(center[0]), int(center[1]))
        return True

    def _rebuild_manual_cross(self):
        """Maze parameters changed while a manual cross is the base ROI."""
        if not self._manual_cross_active:
            return
        if self._build_manual_cross():
            self._update_preview()
        else:
            self.status_label.setText(
                "Manual cross: current parameters make the arms too short - "
                "keeping the previous ROI")

    def _clear_manual_cross(self):
        self._manual_cross_active = False
        self._manual_frame_shape = None
        self._manual_capture = False
        self._manual_step = 0
        self.manual_points_rel = []

    def _on_mouse_press(self, event):
        if self._manual_capture:
            pos = self._get_image_pos(event.pos())
            if pos:
                self._on_manual_click(pos)
            return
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
                        self._rebuild_base_roi()
                        self._update_preview()
                    else:
                        self._update_image()
        elif self.calibration_mode == "done":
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
        if self._manual_capture:
            if pos:
                self.status_label.setText(
                    f"{self._manual_prompt()} | Mouse: ({pos[0]}, {pos[1]})")
            return
        if pos:
            self.status_label.setText(f"Mouse: ({pos[0]}, {pos[1]})")
        if self.calibration_mode == "done" and self._roi_drag_start is not None:
            dx = event.pos().x() - self._roi_drag_start.x()
            dy = event.pos().y() - self._roi_drag_start.y()
            if self._mouse_mode == "roi_scale":
                new_scale = max(0.1, min(5.0, self._roi_start_scale + (-dy * 0.005)))
                self.roi_scale_factor = round(new_scale, 2)
                self.roi_scale_spin.setValue(self.roi_scale_factor)
                self._apply_transform()
            elif self._mouse_mode == "roi_rotate":
                new_angle = max(-180, min(180, self._roi_start_angle + dx * 0.2))
                self.rotation_angle = round(new_angle, 1)
                self.roi_rotate_spin.setValue(self.rotation_angle)
                self._apply_transform()
            elif self._mouse_mode == "roi_move":
                self.roi_offset_x = round(self._roi_start_offset[0] + dx / max(self.scale_factor, 1e-6), 1)
                self.roi_offset_y = round(self._roi_start_offset[1] + dy / max(self.scale_factor, 1e-6), 1)
                self.roi_offset_x_spin.setValue(self.roi_offset_x)
                self.roi_offset_y_spin.setValue(self.roi_offset_y)
                self._apply_transform()
        if self._mouse_mode == "view" and self._view_drag_start is not None:
            self.pan_x = self._view_start_pan[0] + (event.pos().x() - self._view_drag_start.x())
            self.pan_y = self._view_start_pan[1] + (event.pos().y() - self._view_drag_start.y())
            self._update_image()

    def _on_mouse_release(self, event):
        self._roi_drag_start = None
        self._view_drag_start = None

    def _on_wheel(self, event):
        if self._mouse_mode == "view":
            delta = event.angleDelta().y()
            self.scale_factor *= 1.1 if delta > 0 else 0.9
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
            cv2.putText(display, f"S{i+1}", (pt[0] + 10, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        if len(self.scale_points) == 2:
            cv2.line(display, self.scale_points[0], self.scale_points[1], (255, 255, 0), 2)
        if self.manual_points_rel:
            h, w = self.original_image.shape[:2]
            mpts = [(int(px * w), int(py * h)) for px, py in self.manual_points_rel]
            labels = ["C", "N", "S", "W", "E"]
            for i, pt in enumerate(mpts):
                color = (0, 255, 0) if i == 0 else (255, 0, 255)
                cv2.circle(display, pt, 7, color, -1)
                cv2.circle(display, pt, 7, (255, 255, 255), 1)
                cv2.putText(display, labels[i], (pt[0] + 10, pt[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            for pt in mpts[1:]:
                cv2.line(display, mpts[0], pt, (255, 0, 255), 1)
        display = cv2.resize(display, None, fx=self.scale_factor, fy=self.scale_factor, interpolation=cv2.INTER_LINEAR)
        rgb_image = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_image))

    def _on_maze_param_changed(self, _value=None):
        """A maze-parameter spinbox (center size / arm length / arm width /
        known distance) changed: rebuild the source ROI from the new
        dimensions - the manual cross from its clicked points, the parametric
        cross from the center point. No effect on per-video seg-fit ROIs."""
        if self._manual_cross_active:
            self._rebuild_manual_cross()
            return
        if self.center_point_rel:
            self._rebuild_base_roi()
            self._update_preview()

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
            QMessageBox.warning(self, "Warning", "Scale points are too close.")
            return
        scale = self.known_distance.value() / pixel_dist
        self.status_label.setText(f"Scale: {scale:.4f} mm/pixel")
        if self.center_point_rel:
            self._rebuild_base_roi()
            self._update_preview()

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
        self.roi_scale_factor = 1.0
        self.rotation_angle = 0.0
        self.roi_offset_x = 0.0
        self.roi_offset_y = 0.0
        self.pan_x = 0
        self.pan_y = 0
        self.per_video_params = {}
        self.per_video_roi_managers = {}
        self._clear_manual_cross()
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

    def get_per_video_roi_managers(self):
        return self.per_video_roi_managers
