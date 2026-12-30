#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - Main Widget (PyQt5) - Full Feature Migration"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QFileDialog, QMessageBox, QProgressBar,
    QTabWidget, QTableWidget, QTableWidgetItem, QGroupBox,
    QCheckBox, QDoubleSpinBox, QSpinBox, QComboBox, QTextEdit,
    QSplitter, QHeaderView, QScrollArea, QSizePolicy, QSlider,
    QFrame
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OFT_MODEL = os.path.join(SCRIPT_DIR, "..", "..", "..", "oft", "model", "best.pt")

from .worker import OFTAnalysisThread
from .dialogs import OFTRoiDialog
from .models import OFTVideoResult, OFTMetrics
from .heatmap import generate_heatmap
from .event_analysis import find_event_files, load_camts_csv, load_event_csv

sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", ".."))
from widgets.plot_canvas import PlotCanvas
from widgets.model_utils import prefer_engine
from widgets.engine_export import add_export_button
from export.excel_export import default_filename, export_excel, export_batch_excel
from export.chart_export import export_charts


class OFTWidget(QWidget):
    """Open Field Test analysis widget - full feature set."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_paths = []
        self.video_rois = {}
        self.model_path = None
        self.analysis_thread = None
        self.all_results = {}
        self.current_result = None
        self._is_paused = False
        # {video_path: [event_csv, camts_csv]}
        self.event_files = {}
        self._event_validation = {}
        self._setup_ui()
        self._load_default_model()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)

        left_panel = QWidget()
        left_panel.setMaximumWidth(420)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(8)

        back_btn = QPushButton("< Back to Launcher")
        back_btn.setStyleSheet("QPushButton { color: #0284c7; border: none; font-size: 13px; }")
        back_btn.clicked.connect(self._go_back)
        left_layout.addWidget(back_btn)

        title = QLabel("Open Field Test")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #1e293b;")
        left_layout.addWidget(title)

        # Model
        model_group = QGroupBox("Model")
        model_layout = QHBoxLayout(model_group)
        self.model_label = QLabel("No model")
        self.model_label.setStyleSheet("color: #64748b;")
        model_layout.addWidget(self.model_label, 1)
        btn_model = QPushButton("Select")
        btn_model.clicked.connect(self._select_model)
        model_layout.addWidget(btn_model)
        add_export_button(self, model_layout)
        left_layout.addWidget(model_group)

        # Videos + Navigation
        video_group = QGroupBox("Videos")
        video_layout = QVBoxLayout(video_group)
        btn_row = QHBoxLayout()
        btn_add = QPushButton("Add Videos")
        btn_add.clicked.connect(self._add_videos)
        btn_row.addWidget(btn_add)
        btn_folder = QPushButton("Add Folder")
        btn_folder.clicked.connect(self._add_folder)
        btn_row.addWidget(btn_folder)
        btn_clear = QPushButton("Clear")
        btn_clear.clicked.connect(self._clear_videos)
        btn_row.addWidget(btn_clear)
        video_layout.addLayout(btn_row)
        nav_row = QHBoxLayout()
        self.btn_prev_vid = QPushButton("< Prev")
        self.btn_prev_vid.setEnabled(False)
        self.btn_prev_vid.clicked.connect(self._prev_video)
        nav_row.addWidget(self.btn_prev_vid)
        self.video_nav_label = QLabel("0 videos")
        self.video_nav_label.setAlignment(Qt.AlignCenter)
        self.video_nav_label.setStyleSheet("color: #059669;")
        nav_row.addWidget(self.video_nav_label)
        self.btn_next_vid = QPushButton("Next >")
        self.btn_next_vid.setEnabled(False)
        self.btn_next_vid.clicked.connect(self._next_video)
        nav_row.addWidget(self.btn_next_vid)
        video_layout.addLayout(nav_row)
        self.current_video_name_label = QLabel("")
        self.current_video_name_label.setStyleSheet("color: #64748b; font-size: 11px;")
        video_layout.addWidget(self.current_video_name_label)
        left_layout.addWidget(video_group)

        # ROI
        roi_group = QGroupBox("ROI Calibration")
        roi_layout = QVBoxLayout(roi_group)
        roi_btn_row = QHBoxLayout()
        self.btn_calibrate = QPushButton("Calibrate ROI")
        self.btn_calibrate.setEnabled(False)
        self.btn_calibrate.setStyleSheet(
            "QPushButton { background-color: #0284c7; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 6px; }"
            "QPushButton:hover { background-color: #0369a1; }")
        self.btn_calibrate.clicked.connect(self._calibrate_roi)
        roi_btn_row.addWidget(self.btn_calibrate)
        btn_apply_all = QPushButton("Apply to All")
        btn_apply_all.clicked.connect(self._apply_roi_to_all)
        roi_btn_row.addWidget(btn_apply_all)
        roi_layout.addLayout(roi_btn_row)
        self.roi_status_label = QLabel("Status: Not calibrated")
        self.roi_status_label.setStyleSheet("color: #64748b;")
        roi_layout.addWidget(self.roi_status_label)
        left_layout.addWidget(roi_group)

        # Parameters
        param_group = QGroupBox("Analysis Parameters")
        param_layout = QGridLayout(param_group)
        param_layout.addWidget(QLabel("Confidence:"), 0, 0)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 1.0)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setSingleStep(0.05)
        param_layout.addWidget(self.conf_spin, 0, 1)
        param_layout.addWidget(QLabel("Arena Size (cm):"), 1, 0)
        self.arena_size_spin = QDoubleSpinBox()
        self.arena_size_spin.setRange(10.0, 200.0)
        self.arena_size_spin.setValue(40.0)
        self.arena_size_spin.setSingleStep(5.0)
        param_layout.addWidget(self.arena_size_spin, 1, 1)
        self.chk_time_range = QCheckBox("Time Range")
        self.chk_time_range.toggled.connect(self._toggle_time_range)
        param_layout.addWidget(self.chk_time_range, 2, 0)
        time_row = QHBoxLayout()
        self.time_start_spin = QDoubleSpinBox()
        self.time_start_spin.setRange(0, 99999)
        self.time_start_spin.setEnabled(False)
        time_row.addWidget(self.time_start_spin)
        time_row.addWidget(QLabel("-"))
        self.time_end_spin = QDoubleSpinBox()
        self.time_end_spin.setRange(0, 99999)
        self.time_end_spin.setValue(300)
        self.time_end_spin.setEnabled(False)
        time_row.addWidget(self.time_end_spin)
        param_layout.addLayout(time_row, 2, 1)
        self.chk_interval = QCheckBox("Interval Analysis")
        param_layout.addWidget(self.chk_interval, 3, 0)
        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setRange(1.0, 600.0)
        self.interval_spin.setValue(60.0)
        self.interval_spin.setSuffix(" s")
        param_layout.addWidget(self.interval_spin, 3, 1)
        left_layout.addWidget(param_group)

        # Speed Distribution Config
        speed_group = QGroupBox("Speed Distribution")
        speed_layout = QGridLayout(speed_group)
        self.chk_speed_hist = QCheckBox("Generate Speed Histogram")
        self.chk_speed_hist.setChecked(True)
        speed_layout.addWidget(self.chk_speed_hist, 0, 0, 1, 2)
        speed_layout.addWidget(QLabel("Min (cm/s):"), 1, 0)
        self.speed_min_spin = QDoubleSpinBox()
        self.speed_min_spin.setRange(0, 100)
        self.speed_min_spin.setValue(0)
        speed_layout.addWidget(self.speed_min_spin, 1, 1)
        speed_layout.addWidget(QLabel("Max (cm/s):"), 2, 0)
        self.speed_max_spin = QDoubleSpinBox()
        self.speed_max_spin.setRange(1, 200)
        self.speed_max_spin.setValue(30)
        speed_layout.addWidget(self.speed_max_spin, 2, 1)
        speed_layout.addWidget(QLabel("Bin Width:"), 3, 0)
        self.speed_bin_spin = QDoubleSpinBox()
        self.speed_bin_spin.setRange(0.5, 20)
        self.speed_bin_spin.setValue(5)
        speed_layout.addWidget(self.speed_bin_spin, 3, 1)
        self.chk_speed_excel = QCheckBox("Export Speed Distribution Excel")
        speed_layout.addWidget(self.chk_speed_excel, 4, 0, 1, 2)
        left_layout.addWidget(speed_group)

        # Heatmap Config
        heat_group = QGroupBox("Heatmap")
        heat_layout = QGridLayout(heat_group)
        self.chk_heatmap = QCheckBox("Generate Heatmap")
        self.chk_heatmap.setChecked(True)
        self.chk_heatmap.toggled.connect(self._refresh_heatmap)
        heat_layout.addWidget(self.chk_heatmap, 0, 0, 1, 2)
        heat_layout.addWidget(QLabel("Colormap:"), 1, 0)
        self.heatmap_cmap_combo = QComboBox()
        self.heatmap_cmap_combo.addItems(["viridis", "plasma", "inferno", "magma", "hot", "jet"])
        self.heatmap_cmap_combo.currentTextChanged.connect(self._refresh_heatmap)
        heat_layout.addWidget(self.heatmap_cmap_combo, 1, 1)
        heat_layout.addWidget(QLabel("Sigma:"), 2, 0)
        self.heatmap_sigma_spin = QDoubleSpinBox()
        self.heatmap_sigma_spin.setRange(1.0, 20.0)
        self.heatmap_sigma_spin.setValue(5.0)
        self.heatmap_sigma_spin.setSingleStep(1.0)
        self.heatmap_sigma_spin.valueChanged.connect(self._refresh_heatmap)
        heat_layout.addWidget(self.heatmap_sigma_spin, 2, 1)
        left_layout.addWidget(heat_group)

        # Event Segmentation (per-video Event/CamTS pairs)
        event_group = QGroupBox("Event Segmentation")
        event_layout = QVBoxLayout(event_group)
        self.chk_event = QCheckBox("Enable Event Segmentation")
        self.chk_event.toggled.connect(self._on_event_toggle)
        event_layout.addWidget(self.chk_event)
        self.event_video_combo = QComboBox()
        self.event_video_combo.currentIndexChanged.connect(
            lambda _index: self._update_event_status())
        event_layout.addWidget(self.event_video_combo)
        ev_btn_row = QHBoxLayout()
        self.btn_event_auto = QPushButton("Auto-match")
        self.btn_event_auto.clicked.connect(self._auto_match_events)
        ev_btn_row.addWidget(self.btn_event_auto)
        self.btn_event_csv = QPushButton("Event CSV")
        self.btn_event_csv.clicked.connect(self._select_event_csv)
        ev_btn_row.addWidget(self.btn_event_csv)
        self.btn_camts_csv = QPushButton("CamTS CSV")
        self.btn_camts_csv.clicked.connect(self._select_camts_csv)
        ev_btn_row.addWidget(self.btn_camts_csv)
        event_layout.addLayout(ev_btn_row)
        self.event_status_label = QLabel("Event: not set | CamTS: not set")
        self.event_status_label.setWordWrap(True)
        self.event_status_label.setStyleSheet("color: #64748b; font-size: 11px;")
        event_layout.addWidget(self.event_status_label)
        left_layout.addWidget(event_group)

        # Control
        ctrl_group = QGroupBox("Control")
        ctrl_layout = QVBoxLayout(ctrl_group)
        self.btn_start = QPushButton("Start Analysis")
        self.btn_start.setEnabled(False)
        self.btn_start.setStyleSheet(
            "QPushButton { background-color: #059669; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 10px; font-size: 14px; }"
            "QPushButton:hover { background-color: #047857; }"
            "QPushButton:disabled { background-color: #e2e8f0; color: #64748b; }")
        self.btn_start.clicked.connect(self._start_analysis)
        ctrl_layout.addWidget(self.btn_start)
        ctrl_btn_row = QHBoxLayout()
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)
        ctrl_btn_row.addWidget(self.btn_pause)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_analysis)
        ctrl_btn_row.addWidget(self.btn_stop)
        ctrl_layout.addLayout(ctrl_btn_row)
        self.progress_bar = QProgressBar()
        ctrl_layout.addWidget(self.progress_bar)
        self.current_video_label = QLabel("")
        self.current_video_label.setStyleSheet("color: #64748b; font-size: 11px;")
        ctrl_layout.addWidget(self.current_video_label)
        left_layout.addWidget(ctrl_group)

        # Real-time Stats
        stats_group = QGroupBox("Real-time Statistics")
        stats_layout = QGridLayout(stats_group)
        self.stat_distance = QLabel("0.0 cm")
        self.stat_distance.setStyleSheet("color: #0284c7; font-weight: bold;")
        stats_layout.addWidget(QLabel("Total Distance:"), 0, 0)
        stats_layout.addWidget(self.stat_distance, 0, 1)
        self.stat_center_dist = QLabel("0.0 cm")
        self.stat_center_dist.setStyleSheet("color: #059669; font-weight: bold;")
        stats_layout.addWidget(QLabel("Center Distance:"), 1, 0)
        stats_layout.addWidget(self.stat_center_dist, 1, 1)
        self.stat_center_time = QLabel("0.0 s")
        self.stat_center_time.setStyleSheet("color: #fbbf24; font-weight: bold;")
        stats_layout.addWidget(QLabel("Center Time:"), 2, 0)
        stats_layout.addWidget(self.stat_center_time, 2, 1)
        self.stat_points = QLabel("0")
        self.stat_points.setStyleSheet("color: #dc2626; font-weight: bold;")
        stats_layout.addWidget(QLabel("Trajectory Points:"), 3, 0)
        stats_layout.addWidget(self.stat_points, 3, 1)
        left_layout.addWidget(stats_group)

        # Export
        export_group = QGroupBox("Export")
        export_layout = QHBoxLayout(export_group)
        self.btn_export_excel = QPushButton("Excel")
        self.btn_export_excel.setEnabled(False)
        self.btn_export_excel.clicked.connect(self._export_excel)
        export_layout.addWidget(self.btn_export_excel)
        self.btn_export_charts = QPushButton("Charts")
        self.btn_export_charts.setEnabled(False)
        self.btn_export_charts.clicked.connect(self._export_charts)
        export_layout.addWidget(self.btn_export_charts)
        self.btn_export_traj_img = QPushButton("Traj. Image")
        self.btn_export_traj_img.setEnabled(False)
        self.btn_export_traj_img.clicked.connect(self._export_trajectory_image)
        export_layout.addWidget(self.btn_export_traj_img)
        left_layout.addWidget(export_group)

        # Log
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        self.log_text.setStyleSheet("font-size: 11px; color: #64748b;")
        left_layout.addWidget(self.log_text)
        left_layout.addStretch()

        # Right panel
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.preview_label = QLabel("Preview")
        self.preview_label.setMinimumSize(640, 360)
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet(
            "background-color: #f1f5f9; border-radius: 8px; color: #64748b;")
        self.preview_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        right_layout.addWidget(self.preview_label, 1)

        self.tabs = QTabWidget()

        # Trajectory tab with toolbar
        traj_widget = QWidget()
        traj_layout = QVBoxLayout(traj_widget)
        traj_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_trajectory = PlotCanvas()
        self.traj_toolbar = NavigationToolbar(self.tab_trajectory, self)
        traj_layout.addWidget(self.traj_toolbar)
        traj_layout.addWidget(self.tab_trajectory)
        self.tabs.addTab(traj_widget, "Trajectory")

        # Heatmap tab with toolbar
        heat_widget = QWidget()
        heat_widget_layout = QVBoxLayout(heat_widget)
        heat_widget_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_heatmap = PlotCanvas()
        self.heat_toolbar = NavigationToolbar(self.tab_heatmap, self)
        heat_widget_layout.addWidget(self.heat_toolbar)
        heat_widget_layout.addWidget(self.tab_heatmap)
        self.tabs.addTab(heat_widget, "Heatmap")

        # Speed tab
        speed_widget = QWidget()
        speed_widget_layout = QVBoxLayout(speed_widget)
        speed_widget_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_speed = PlotCanvas()
        self.speed_toolbar = NavigationToolbar(self.tab_speed, self)
        speed_widget_layout.addWidget(self.speed_toolbar)
        speed_widget_layout.addWidget(self.tab_speed)
        self.tabs.addTab(speed_widget, "Speed")

        # Per-frame data table
        self.data_table = QTableWidget()
        self.tabs.addTab(self.data_table, "Data")

        # Event segmentation detail (one row per external event window)
        self.event_table = QTableWidget()
        self.tabs.addTab(self.event_table, "Event")

        # Batch summary
        self.batch_table = QTableWidget()
        self.batch_table.cellClicked.connect(self._on_batch_row_clicked)
        self.tabs.addTab(self.batch_table, "Batch")

        right_layout.addWidget(self.tabs, 1)

        # Scroll area for left panel
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_panel)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([420, 800])
        main_layout.addWidget(splitter)

    def closeEvent(self, event):
        if self.analysis_thread and self.analysis_thread.isRunning():
            self.analysis_thread.stop()
            self.analysis_thread.wait(3000)
        super().closeEvent(event)

    def _go_back(self):
        if self.analysis_thread and self.analysis_thread.isRunning():
            self.analysis_thread.stop()
            self.analysis_thread.wait(3000)
        launcher = self.parent()
        while launcher and not hasattr(launcher, 'go_home'):
            launcher = launcher.parent()
        if launcher:
            launcher.go_home()

    def _log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {msg}")

    def _toggle_time_range(self, checked):
        self.time_start_spin.setEnabled(checked)
        self.time_end_spin.setEnabled(checked)

    def _load_default_model(self):
        if os.path.isfile(DEFAULT_OFT_MODEL):
            self.model_path = DEFAULT_OFT_MODEL
            self.model_label.setText(os.path.basename(DEFAULT_OFT_MODEL))
            self.model_label.setStyleSheet("color: #059669;")
            self._check_ready()

    def _select_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Model", "", "Model Files (*.pt *.onnx);;All Files (*.*)")
        if path:
            self.model_path = path
            self.model_label.setText(os.path.basename(path))
            self.model_label.setStyleSheet("color: #059669;")
            self._log(f"Model: {path}")
            self._check_ready()

    def _add_videos(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Videos", "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*.*)")
        if paths:
            for p in paths:
                if p not in self.video_paths:
                    self.video_paths.append(p)
            self._update_video_nav()
            self.btn_calibrate.setEnabled(True)
            self._log(f"Added {len(paths)} videos")
            if self.chk_event.isChecked():
                self._auto_match_events()
            self._check_ready()

    def _add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            count = 0
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov')):
                    p = os.path.join(folder, f)
                    if p not in self.video_paths:
                        self.video_paths.append(p)
                        count += 1
            self._update_video_nav()
            self.btn_calibrate.setEnabled(True)
            self._log(f"Added {count} videos from folder")
            if self.chk_event.isChecked():
                self._auto_match_events()
            self._check_ready()

    def _clear_videos(self):
        self.video_paths.clear()
        self.video_rois.clear()
        self.event_files.clear()
        self._event_validation.clear()
        self.all_results.clear()
        self._update_video_nav()
        self.btn_calibrate.setEnabled(False)
        self.roi_status_label.setText("Status: Not calibrated")
        self.roi_status_label.setStyleSheet("color: #64748b;")
        self._check_ready()

    def _update_video_nav(self):
        n = len(self.video_paths)
        self.video_nav_label.setText(f"{n} videos")
        self.btn_prev_vid.setEnabled(n > 1)
        self.btn_next_vid.setEnabled(n > 1)
        if n > 0:
            self.current_video_name_label.setText(os.path.basename(self.video_paths[0]))
        current = self.event_video_combo.currentData()
        self.event_video_combo.blockSignals(True)
        self.event_video_combo.clear()
        for path in self.video_paths:
            self.event_video_combo.addItem(os.path.basename(path), path)
        index = self.event_video_combo.findData(current)
        if index >= 0:
            self.event_video_combo.setCurrentIndex(index)
        self.event_video_combo.blockSignals(False)
        self._update_event_status()

    def _prev_video(self):
        if len(self.video_paths) > 1:
            self.video_paths.insert(0, self.video_paths.pop())
            self._update_video_nav()

    def _next_video(self):
        if len(self.video_paths) > 1:
            self.video_paths.append(self.video_paths.pop(0))
            self._update_video_nav()

    def _calibrate_roi(self):
        if not self.video_paths:
            return
        dialog = OFTRoiDialog(self.video_paths, self)
        if dialog.exec_() == OFTRoiDialog.Accepted:
            self.video_rois = dialog.get_video_rois()
            count = len(self.video_rois)
            self.roi_status_label.setText(f"Status: Calibrated ({count} videos)")
            self.roi_status_label.setStyleSheet("color: #059669;")
            self._log(f"ROI calibrated for {count} videos")
            self._check_ready()

    def _apply_roi_to_all(self):
        if not self.video_rois:
            QMessageBox.warning(self, "Warning", "No ROI calibrated yet")
            return
        first_roi = next(iter(self.video_rois.values()))
        for p in self.video_paths:
            self.video_rois[p] = dict(first_roi)
        self.roi_status_label.setText(f"Status: Applied to all {len(self.video_paths)} videos")
        self._log(f"ROI applied to all {len(self.video_paths)} videos")

    def _on_event_toggle(self, checked):
        if checked and self.video_paths:
            self._auto_match_events()
        self._update_event_status()

    def _current_event_video(self):
        return self.event_video_combo.currentData()

    def _event_pair(self, video_path):
        pair = self.event_files.get(video_path)
        if pair is None:
            pair = [None, None]
            self.event_files[video_path] = pair
        return pair

    def _select_event_csv(self):
        video_path = self._current_event_video()
        if not video_path:
            QMessageBox.warning(self, "Warning", "Add a video first")
            return
        picked, _ = QFileDialog.getOpenFileName(
            self, "Select Event CSV", "", "CSV Files (*.csv)")
        if picked:
            self._event_pair(video_path)[0] = picked
            self._event_validation.clear()
            self._update_event_status()
            self._log(f"Event file for {os.path.basename(video_path)}: "
                      f"{os.path.basename(picked)}")

    def _select_camts_csv(self):
        video_path = self._current_event_video()
        if not video_path:
            QMessageBox.warning(self, "Warning", "Add a video first")
            return
        picked, _ = QFileDialog.getOpenFileName(
            self, "Select Camera Timestamp CSV", "", "CSV Files (*.csv)")
        if picked:
            self._event_pair(video_path)[1] = picked
            self._event_validation.clear()
            self._update_event_status()
            self._log(f"CamTS file for {os.path.basename(video_path)}: "
                      f"{os.path.basename(picked)}")

    def _auto_match_events(self):
        matched = 0
        for video_path in self.video_paths:
            pair = self._event_pair(video_path)
            # A previously selected file that is gone or unparseable must not
            # block re-matching.
            if pair[0] and not self._side_ok(pair[0], load_event_csv):
                pair[0] = None
            if pair[1] and not self._side_ok(pair[1], load_camts_csv):
                pair[1] = None
            notes = []
            event_csv, camts_csv = find_event_files(video_path, notes=notes)
            if event_csv and not pair[0]:
                pair[0] = event_csv
            if camts_csv and not pair[1]:
                pair[1] = camts_csv
            if pair[0] or pair[1]:
                matched += 1
            self._log("Auto-match {}: {}".format(
                os.path.basename(video_path), "; ".join(notes)))
        self._event_validation.clear()
        self._update_event_status()
        if matched:
            self._log(f"Event auto-match: {matched} video(s) got files")

    @staticmethod
    def _side_ok(path, loader):
        if not path or not os.path.isfile(path):
            return False
        try:
            loaded = loader(path)
        except Exception:
            return False
        return bool(loaded.events) if hasattr(loaded, "events") else bool(loaded.frame_times)

    def _validate_event_pair(self, event_path, camts_path):
        """Parse the files so 'matched' means they will actually be used.

        Event CSV is required; CamTS is optional when event times are relative
        to the video (the frame clock is then used).
        """
        if not event_path:
            return False, "missing Event csv"
        key = (event_path, camts_path)
        cached = self._event_validation.get(key)
        if cached is not None:
            return cached
        try:
            event_file = load_event_csv(event_path)
        except Exception as exc:
            result = (False, "Event: {}".format(exc))
            self._event_validation[key] = result
            return result
        types = sorted({event.type_label for event in event_file.events})
        shown = ", ".join(types[:3]) + ("..." if len(types) > 3 else "")
        if camts_path:
            try:
                clock = load_camts_csv(camts_path)
            except Exception as exc:
                result = (False, "CamTS: {}".format(exc))
                self._event_validation[key] = result
                return result
            message = "events: {} rows ({}) | CamTS: {} frames, {}-based".format(
                len(event_file.events), shown or "untyped",
                len(clock.frame_times), clock.frame_basis)
        else:
            message = ("events: {} rows ({}) | CamTS: not found — using "
                       "frame time".format(
                           len(event_file.events), shown or "untyped"))
        result = (True, message)
        self._event_validation[key] = result
        return result

    def _update_event_status(self):
        video_path = self._current_event_video()
        if not video_path:
            self.event_status_label.setText("Event: no video selected")
            self.event_status_label.setStyleSheet(
                "color: #64748b; font-size: 11px;")
            return
        pair = self._event_pair(video_path)
        ok, message = self._validate_event_pair(pair[0], pair[1])
        self.event_status_label.setText(("✓ " if ok else "✗ ") + message)
        self.event_status_label.setStyleSheet(
            "color: #059669; font-size: 11px;" if ok
            else "color: #dc2626; font-size: 11px;")

    def _check_ready(self):
        ready = (self.model_path and len(self.video_paths) > 0 and len(self.video_rois) > 0)
        self.btn_start.setEnabled(bool(ready))

    def _start_analysis(self):
        time_range = None
        if self.chk_time_range.isChecked():
            s = self.time_start_spin.value()
            e = self.time_end_spin.value()
            if e <= s:
                QMessageBox.warning(self, "Warning", "End time must be > start time")
                return
            time_range = (s, e)

        interval_sec = self.interval_spin.value() if self.chk_interval.isChecked() else 0.0

        # Event segmentation needs one Event + CamTS pair per video. If the
        # checkbox is on but some pairs are missing, say which videos and let
        # the user decide instead of silently ignoring the setting.
        enable_events = self.chk_event.isChecked()
        event_files = {}
        if enable_events:
            missing = []
            for video_path in self.video_paths:
                pair = self._event_pair(video_path)
                if pair[0]:
                    event_files[video_path] = (pair[0], pair[1])
                    if not pair[1]:
                        self._log("Event: {} has no CamTS — using frame clock"
                                  .format(os.path.basename(video_path)))
                else:
                    missing.append(os.path.basename(video_path))
            if missing:
                shown = "\n".join(missing[:8])
                if len(missing) > 8:
                    shown += "\n..."
                reply = QMessageBox.question(
                    self, "Event files missing",
                    "No Event CSV for:\n{}\n\n"
                    "Continue without event segmentation for these videos?"
                    .format(shown),
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
                if reply != QMessageBox.Yes:
                    return
            if not event_files:
                self._log("Event segmentation: no Event CSV for any video")

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_pause.setEnabled(True)
        self._is_paused = False
        self.btn_pause.setText("Pause")
        self.progress_bar.setValue(0)
        self.all_results.clear()
        self._reset_stats()
        self._log(f"Starting analysis of {len(self.video_paths)} videos...")

        resolved_model = prefer_engine(self.model_path)
        if resolved_model != self.model_path:
            self._log(f"Using TensorRT engine: {os.path.basename(resolved_model)}")
        self.analysis_thread = OFTAnalysisThread(
            self.video_paths, resolved_model, self.video_rois,
            confidence=self.conf_spin.value(),
            time_range=time_range,
            interval_sec=interval_sec,
            preview_interval=30,
            enable_events=enable_events,
            event_files=event_files,
        )
        self.analysis_thread.progress.connect(self._on_progress)
        self.analysis_thread.preview_frame.connect(self._on_preview)
        self.analysis_thread.video_finished.connect(self._on_video_done)
        self.analysis_thread.all_finished.connect(self._on_all_done)
        self.analysis_thread.log.connect(self._log)
        self.analysis_thread.error.connect(self._on_error)
        self.analysis_thread.start()

    def _toggle_pause(self):
        if not self.analysis_thread:
            return
        self._is_paused = not self._is_paused
        if self._is_paused:
            self.analysis_thread.pause()
            self.btn_pause.setText("Resume")
            self._log("Paused")
        else:
            self.analysis_thread.resume()
            self.btn_pause.setText("Pause")
            self._log("Resumed")

    def _stop_analysis(self):
        if self.analysis_thread:
            self.analysis_thread.stop()
            self.analysis_thread.wait()
        self.btn_stop.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_start.setEnabled(True)
        self._log("Analysis stopped")

    def _reset_stats(self):
        self.stat_distance.setText("0.0 cm")
        self.stat_center_dist.setText("0.0 cm")
        self.stat_center_time.setText("0.0 s")
        self.stat_points.setText("0")

    def _on_progress(self, progress, video_name):
        self.progress_bar.setValue(progress)
        self.current_video_label.setText(f"Current: {video_name}")

    def _on_preview(self, frame, video_name, frame_id):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        label_size = self.preview_label.size()
        if label_size.width() > 0 and label_size.height() > 0:
            scaled = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview_label.setPixmap(scaled)
        self.current_video_label.setText(f"Current: {video_name} | Frame {frame_id}")

    def _on_video_done(self, result, video_path):
        self.all_results[video_path] = result
        self._update_batch_table()
        self._update_realtime_stats(result)
        if result.event_info is not None:
            self._log(f"Event: {result.event_info.description}")
        for warning in result.event_warnings or []:
            self._log(f"Event: {warning}")

    def _update_realtime_stats(self, result: OFTVideoResult):
        m = result.metrics
        self.stat_distance.setText(f"{m.total_distance_cm:.1f} cm")
        self.stat_center_dist.setText(f"{m.center_distance_cm:.1f} cm")
        self.stat_center_time.setText(f"{m.center_time_sec:.1f} s")
        self.stat_points.setText(str(m.trajectory_points))

    def _on_all_done(self):
        self.btn_stop.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_start.setEnabled(True)
        self.btn_export_excel.setEnabled(True)
        self.btn_export_charts.setEnabled(True)
        self.btn_export_traj_img.setEnabled(True)
        self.current_video_label.setText("All completed")
        self._log(f"All done! {len(self.all_results)} videos processed")
        self.tabs.setCurrentIndex(5)
        if self.all_results:
            first = list(self.all_results.values())[0]
            self.current_result = first
            self._show_result(first)

    def _on_error(self, msg):
        self.btn_stop.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_start.setEnabled(True)
        self._log(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)

    def _on_batch_row_clicked(self, row, column):
        sorted_results = sorted(self.all_results.items())
        if row < 0 or row >= len(sorted_results):
            return
        video_path, result = sorted_results[row]
        self._show_result(result)
        self._log(f"Viewing: {result.video_name}")

    def _show_result(self, result: OFTVideoResult):
        self.current_result = result
        self._draw_trajectory(result)
        self._draw_heatmap(result)
        self._draw_speed(result)
        self._update_data_table(result)
        self._update_event_table(result)
        self._update_realtime_stats(result)

    def _draw_trajectory(self, result: OFTVideoResult, canvas=None):
        if canvas is None:
            canvas = self.tab_trajectory
        canvas.figure.clear()
        ax = canvas.figure.add_subplot(111)
        ax.set_facecolor('white')
        if result.positions:
            xs = [p[0] for p in result.positions]
            ys = [p[1] for p in result.positions]
            ax.plot(xs, ys, color='#e53e3e', linewidth=0.8, alpha=0.8)
            ax.scatter([xs[0]], [ys[0]], color='green', s=80, zorder=5,
                       edgecolors='white', linewidth=1.5, label='Start')
            ax.scatter([xs[-1]], [ys[-1]], color='blue', s=80, marker='s', zorder=5,
                       edgecolors='white', linewidth=1.5, label='End')
            roi_data = self._result_roi(result)
            if roi_data and roi_data.get('square_area'):
                x, y, side = roi_data['square_area']
                from matplotlib.patches import Rectangle
                ax.add_patch(Rectangle((x, y), side, side, fill=False,
                                       edgecolor='black', linewidth=1.5))
                q = side / 4
                ax.add_patch(Rectangle((x + q, y + q), side / 2, side / 2,
                                       fill=False, edgecolor='red', linewidth=1, linestyle='--'))
            ax.invert_yaxis()
            ax.set_aspect('equal')
            ax.legend(loc='upper right', fontsize=8)
            ax.set_title('Trajectory', fontsize=11)
        else:
            ax.text(0.5, 0.5, 'No trajectory data', ha='center', va='center')
        ax.axis('off')
        canvas.draw()

    def _result_roi(self, result: OFTVideoResult):
        """ROI used for this result (snapshot), falling back to live state."""
        roi = getattr(result, "roi_data", None) or {}
        return roi if roi else self.video_rois.get(result.video_path, {})

    @staticmethod
    def _heatmap_space(roi_data):
        """Return (arena_size, origin) for heatmap positions.

        Perspective results (arena_corners present) store fd.position already
        transformed into 0..arena_size_px, so no translation is needed.
        Hand-drawn square ROIs keep full-frame pixels, so the arena origin
        must be subtracted and the arena size is the ROI side.
        """
        if not roi_data:
            return 650.0, (0.0, 0.0)
        corners = roi_data.get('arena_corners')
        if corners is not None and len(corners) > 0:
            return float(roi_data.get('arena_size_px', 650)), (0.0, 0.0)
        square = roi_data.get('square_area')
        if square:
            x, y, side = square[0], square[1], square[2]
            if side and side > 0:
                return float(side), (float(x), float(y))
        return float(roi_data.get('arena_size_px', 650)), (0.0, 0.0)

    def _draw_heatmap(self, result: OFTVideoResult, canvas=None):
        if canvas is None:
            canvas = self.tab_heatmap
        canvas.figure.clear()
        roi_data = self._result_roi(result)
        arena, origin = self._heatmap_space(roi_data)
        positions = [fd.position for fd in result.frame_data if fd.position]
        if positions and self.chk_heatmap.isChecked():
            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
            cmap = self.heatmap_cmap_combo.currentText()
            sigma = self.heatmap_sigma_spin.value()
            fig = generate_heatmap(positions, arena, colormap=cmap, sigma=sigma,
                                   origin=origin)
            stats = getattr(fig, 'heatmap_stats', {})
            if stats.get('outside'):
                self._log(
                    "Heatmap {}: {}/{} points outside arena (arena={:g}, "
                    "origin=({:g},{:g}))".format(
                        result.video_name, stats['outside'], stats['positions'],
                        arena, origin[0], origin[1]))
            src_ax = fig.axes[0]
            figure = canvas.figure
            # PlotCanvas uses constrained_layout, which recomputes axes
            # positions on every draw and ignores subplots_adjust. Turn it off
            # for this figure so the heatmap can fill the canvas.
            if hasattr(figure, "set_layout_engine"):
                figure.set_layout_engine("none")
            elif (getattr(figure, "get_constrained_layout", None)
                    and figure.get_constrained_layout()):
                figure.set_constrained_layout(False)
            ax = figure.add_subplot(111)
            ax.set_position([0, 0, 1, 1])  # full-bleed; no subplots_adjust
            ax.set_facecolor('white')
            for img in src_ax.images:
                ax.imshow(img.get_array(), cmap=img.cmap,
                          extent=img.get_extent(), origin='lower')
            plt.close(fig)
            # Reference lines: arena border and the central 50% zone, drawn in
            # the same local space as the histogram.
            ax.add_patch(Rectangle((0, 0), arena, arena, fill=False,
                                   edgecolor='black', linewidth=2))
            quarter = arena / 4.0
            ax.add_patch(Rectangle((quarter, quarter), arena / 2.0, arena / 2.0,
                                   fill=False, edgecolor='red', linewidth=1.5,
                                   linestyle='--'))
            ax.set_xlim(0, arena)
            ax.set_ylim(arena, 0)
            ax.set_aspect('equal')
            ax.set_title('Spatial Density Heatmap', fontsize=11)
        else:
            ax = canvas.figure.add_subplot(111)
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
        ax.axis('off')
        canvas.draw()

    def _refresh_heatmap(self, *args):
        if self.current_result:
            self._draw_heatmap(self.current_result)

    def _draw_speed(self, result: OFTVideoResult, canvas=None):
        if canvas is None:
            canvas = self.tab_speed
        canvas.figure.clear()
        ax = canvas.figure.add_subplot(111)
        ax.set_facecolor('white')
        if result.speeds and self.chk_speed_hist.isChecked():
            speeds = [s for s in result.speeds if s > 0]
            if speeds:
                s_min = self.speed_min_spin.value()
                s_max = self.speed_max_spin.value()
                bin_w = self.speed_bin_spin.value()
                bins = np.arange(s_min, s_max + bin_w, bin_w)
                ax.hist(speeds, bins=bins, color='#38bdf8', edgecolor='white', alpha=0.8)
                ax.set_xlabel('Speed (cm/s)')
                ax.set_ylabel('Frequency')
                ax.set_title('Speed Distribution', fontsize=11)
                ax.set_xlim(s_min, s_max)
            else:
                ax.text(0.5, 0.5, 'No speed data', ha='center', va='center')
        else:
            ax.text(0.5, 0.5, 'No speed data', ha='center', va='center')
        canvas.draw()

    def _update_data_table(self, result: OFTVideoResult):
        if not result.frame_data:
            return
        headers = ['Frame', 'Time(s)', 'X', 'Y', 'Center', 'Resting', 'Dist(cm)', 'Speed(cm/s)']
        self.data_table.setColumnCount(len(headers))
        self.data_table.setHorizontalHeaderLabels(headers)
        max_rows = min(len(result.frame_data), 2000)
        self.data_table.setRowCount(max_rows)
        for i in range(max_rows):
            fd = result.frame_data[i]
            vals = [str(fd.frame), f"{fd.time_sec:.2f}",
                    f"{fd.position[0]:.1f}" if fd.position else "",
                    f"{fd.position[1]:.1f}" if fd.position else "",
                    "Yes" if fd.in_center else "No",
                    "Yes" if fd.is_resting else "No",
                    f"{fd.step_dist_cm:.3f}",
                    ""]
            for j, v in enumerate(vals):
                self.data_table.setItem(i, j, QTableWidgetItem(v))
        self.data_table.resizeColumnsToContents()

    def _update_event_table(self, result: OFTVideoResult):
        self.event_table.setRowCount(0)
        self.event_table.setColumnCount(0)
        if not result.event_rows:
            self.event_table.setColumnCount(1)
            self.event_table.setHorizontalHeaderLabels(["Event"])
            self.event_table.setRowCount(1)
            self.event_table.setItem(0, 0, QTableWidgetItem(
                "No event rows — enable Event Segmentation and select valid files"))
            return
        headers = list(result.event_rows[0].keys())
        self.event_table.setColumnCount(len(headers))
        self.event_table.setHorizontalHeaderLabels(headers)
        self.event_table.setRowCount(len(result.event_rows))
        for i, row in enumerate(result.event_rows):
            for j, key in enumerate(headers):
                self.event_table.setItem(
                    i, j, QTableWidgetItem(str(row.get(key, ""))))
        self.event_table.resizeColumnsToContents()

    def _update_batch_table(self):
        if not self.all_results:
            return
        headers = ['Video', 'Duration(s)', 'Distance(cm)', 'Center Dist(cm)',
                   'Center Time(s)', 'Center%', 'Avg Speed', 'Resting%']
        self.batch_table.setColumnCount(len(headers))
        self.batch_table.setHorizontalHeaderLabels(headers)
        self.batch_table.setRowCount(len(self.all_results))
        for i, (path, result) in enumerate(sorted(self.all_results.items())):
            m = result.metrics
            vals = [result.video_name, f"{m.total_time:.1f}",
                    f"{m.total_distance_cm:.1f}", f"{m.center_distance_cm:.1f}",
                    f"{m.center_time_sec:.1f}", f"{m.center_time_percent:.1f}",
                    f"{m.avg_speed_cm_s:.2f}", f"{m.resting_percent:.1f}"]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if j == 0:
                    item.setToolTip(path)
                self.batch_table.setItem(i, j, item)
        self.batch_table.resizeColumnsToContents()
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    def _export_excel(self):
        if not self.all_results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Excel", default_filename("OFT_results", "xlsx"),
            "Excel Files (*.xlsx)")
        if not path:
            return
        if not path.endswith('.xlsx'):
            path += '.xlsx'
        try:
            summaries = []
            for vp, result in self.all_results.items():
                summaries.append({'Video': result.video_name, **result.metrics.to_dict()})
            with pd.ExcelWriter(path, engine='openpyxl') as writer:
                pd.DataFrame(summaries).to_excel(writer, sheet_name='Summary', index=False)
                for vp, result in self.all_results.items():
                    sheet = result.video_name[:31]
                    rows = []
                    for fd in result.frame_data:
                        rows.append({
                            'Frame': fd.frame, 'Time(s)': fd.time_sec,
                            'X': fd.position[0] if fd.position else None,
                            'Y': fd.position[1] if fd.position else None,
                            'In Center': fd.in_center, 'Resting': fd.is_resting,
                            'Distance(cm)': fd.step_dist_cm,
                        })
                    pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, index=False)
                    if result.interval_rows:
                        idf = pd.DataFrame([r.__dict__ for r in result.interval_rows])
                        idf.to_excel(writer, sheet_name=f"{sheet}_int", index=False)
                    if self.chk_speed_excel.isChecked() and result.speeds:
                        self._write_speed_sheet(writer, result, sheet)
                all_event_rows = [row for result in self.all_results.values()
                                  for row in result.event_rows]
                all_event_types = [row for result in self.all_results.values()
                                   for row in result.event_type_rows]
                if all_event_rows:
                    pd.DataFrame(all_event_rows).to_excel(
                        writer, sheet_name='Event分段明细', index=False)
                    pd.DataFrame(all_event_types).to_excel(
                        writer, sheet_name='Event类型汇总', index=False)
                stats_df = pd.DataFrame(summaries).describe()
                stats_df.to_excel(writer, sheet_name='Statistics')

            # Per-video event workbooks, beside the main export.
            if all_event_rows:
                out_dir = os.path.dirname(path) or "."
                for result in self.all_results.values():
                    if not result.event_rows:
                        continue
                    stem = os.path.splitext(result.video_name)[0]
                    target = os.path.join(
                        out_dir, f"{stem}_Event_Segment_Analysis.xlsx")
                    with pd.ExcelWriter(target, engine='openpyxl') as writer:
                        pd.DataFrame(result.event_rows).to_excel(
                            writer, sheet_name='Event分段明细', index=False)
                        pd.DataFrame(result.event_type_rows).to_excel(
                            writer, sheet_name='Event类型汇总', index=False)
            self._log(f"Excel exported: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")

    def _write_speed_sheet(self, writer, result, sheet_prefix):
        speeds = [s for s in result.speeds if s > 0]
        if not speeds:
            return
        s_min = self.speed_min_spin.value()
        s_max = self.speed_max_spin.value()
        bin_w = self.speed_bin_spin.value()
        bins = np.arange(s_min, s_max + bin_w, bin_w)
        counts, edges = np.histogram(speeds, bins=bins)
        rows = []
        for i in range(len(counts)):
            label = f"{edges[i]:.1f}-{edges[i+1]:.1f}"
            freq = counts[i] / len(speeds) * 100 if len(speeds) > 0 else 0
            rows.append({'Speed Range (cm/s)': label, 'Frequency': int(counts[i]), 'Percent (%)': round(freq, 2)})
        sheet_name = f"{sheet_prefix}_spd"[:31]
        pd.DataFrame(rows).to_excel(writer, sheet_name=sheet_name, index=False)

    def _export_charts(self):
        if not self.all_results:
            QMessageBox.warning(self, "Warning", "No results to export. Run analysis first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Export Folder")
        if not folder:
            return
        # Export every video's charts, not just the currently-displayed one.
        # Each result is drawn onto reusable off-screen canvases so the live UI
        # is not disturbed. Per-video ROI is read from self.video_rois inside
        # the draw methods, so no global state needs switching. Heatmap/speed
        # are exported only when their chart toggles are enabled (matching the
        # live view); trajectory is always exported.
        try:
            traj_canvas = PlotCanvas()
            heat_canvas = PlotCanvas()
            speed_canvas = PlotCanvas()
            export_heat = self.chk_heatmap.isChecked()
            export_speed = self.chk_speed_hist.isChecked()
            saved = []
            used_names = set()
            for video_path, result in self.all_results.items():
                base = os.path.splitext(result.video_name)[0]
                name = base
                n = 1
                while name in used_names:
                    name = f"{base}_{n}"
                    n += 1
                used_names.add(name)

                self._draw_trajectory(result, canvas=traj_canvas)
                traj_path = os.path.join(folder, f"{name}_trajectory.pdf")
                traj_canvas.save(traj_path, dpi=300)
                saved.append(traj_path)

                if export_heat:
                    self._draw_heatmap(result, canvas=heat_canvas)
                    heat_path = os.path.join(folder, f"{name}_heatmap.pdf")
                    heat_canvas.save(heat_path, dpi=300)
                    saved.append(heat_path)

                if export_speed:
                    self._draw_speed(result, canvas=speed_canvas)
                    speed_path = os.path.join(folder, f"{name}_speed.pdf")
                    speed_canvas.save(speed_path, dpi=300)
                    saved.append(speed_path)
            self._log(f"Charts exported: {len(saved)} files for "
                      f"{len(self.all_results)} videos to {folder}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")

    def _export_trajectory_image(self):
        if not self.current_result or not self.current_result.positions:
            QMessageBox.warning(self, "Warning", "No trajectory data")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Trajectory Image", default_filename("OFT_trajectory", "pdf"),
            "PDF (*.pdf);;PNG (*.png)")
        if not path:
            return
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        result = self.current_result
        xs = [p[0] for p in result.positions]
        ys = [p[1] for p in result.positions]
        ax.plot(xs, ys, color='#e53e3e', linewidth=1.0)
        ax.scatter([xs[0]], [ys[0]], color='green', s=100, zorder=5, label='Start')
        ax.scatter([xs[-1]], [ys[-1]], color='blue', s=100, marker='s', zorder=5, label='End')
        roi_data = self._result_roi(result)
        if roi_data and roi_data.get('square_area'):
            from matplotlib.patches import Rectangle
            x, y, side = roi_data['square_area']
            ax.add_patch(Rectangle((x, y), side, side, fill=False, edgecolor='black', linewidth=2))
            q = side / 4
            ax.add_patch(Rectangle((x + q, y + q), side / 2, side / 2,
                                   fill=False, edgecolor='red', linewidth=1.5, linestyle='--'))
        ax.invert_yaxis()
        ax.set_aspect('equal')
        ax.legend()
        m = result.metrics
        ax.set_title(f"OFT Trajectory\nDist={m.total_distance_cm:.1f}cm | "
                     f"Center={m.center_time_percent:.1f}% | Speed={m.avg_speed_cm_s:.1f}cm/s")
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        self._log(f"Trajectory image exported: {path}")
