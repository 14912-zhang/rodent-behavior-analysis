#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EPM Analyzer - Main Window
English UI, time range analysis, ROI preview, fast preview mode
"""

import sys
import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTableWidget, QTableWidgetItem,
    QProgressBar, QTabWidget, QSpinBox, QDoubleSpinBox,
    QGroupBox, QGridLayout, QSplitter, QTextEdit, QMessageBox,
    QCheckBox, QStatusBar, QMenuBar, QMenu, QAction, QToolBar,
    QListWidget, QListWidgetItem, QAbstractItemView, QHeaderView, QDialog,
    QScrollArea,
    QDialogButtonBox, QRadioButton, QComboBox, QLineEdit
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from models import BehaviorMetrics, VideoResult
from roi_manager import ROIManager
from analyzer import TrackingAnalyzer
from worker import AnalysisThread
from dialogs import ROICalibrationDialog

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MOUSE_MODEL = os.path.join(SCRIPT_DIR, "model", "mouse.pt")


class EPMMainWindow(QMainWindow):
    """EPM Analysis System Main Window - Multi-video batch processing"""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Elevated Plus Maze (EPM) Analysis System v4.0")
        self.setGeometry(50, 50, 1600, 1000)
        self.video_paths = []
        self.model_path = None
        self.roi_manager = ROIManager()
        self.base_roi_manager = None
        self.per_video_adjustments = {}
        self.current_analyzer = None
        self.current_metrics = None
        self.analysis_thread = None
        self.all_results = {}
        # Output data selection: None = all metrics; sheet switches for batch Excel
        self.export_metric_keys = None
        self.export_sheet_opts = {'summary': True, 'timelines': True, 'statistics': True}
        # Chart export selection and colormaps
        self.export_chart_opts = {'trajectory': True, 'heatmap': True, 'timeline': True}
        self.traj_cmap = 'plasma'
        self.heat_cmap = 'YlOrRd'
        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_statusbar()
        self._load_default_model()

    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        left_panel = QWidget()
        left_panel.setMaximumWidth(380)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)

        # Model configuration
        model_group = QGroupBox("YOLO Model Configuration")
        model_group.setStyleSheet("QGroupBox { font-weight: bold; color: #38bdf8; }")
        model_layout = QGridLayout(model_group)
        model_layout.addWidget(QLabel("Model Path:"), 0, 0)
        self.model_path_label = QLabel("Not loaded")
        self.model_path_label.setStyleSheet("color: #94a3b8;")
        self.model_path_label.setWordWrap(True)
        model_layout.addWidget(self.model_path_label, 0, 1)
        self.btn_load_model = QPushButton("Load Model")
        self.btn_load_model.clicked.connect(self._load_model)
        model_layout.addWidget(self.btn_load_model, 1, 0)
        self.btn_download_model = QPushButton("Download Default")
        self.btn_download_model.clicked.connect(self._download_default_model)
        model_layout.addWidget(self.btn_download_model, 1, 1)
        model_layout.addWidget(QLabel("Confidence:"), 2, 0)
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.01, 1.0)
        self.confidence_spin.setValue(0.5)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setDecimals(2)
        model_layout.addWidget(self.confidence_spin, 2, 1)
        left_layout.addWidget(model_group)

        # Video list
        video_group = QGroupBox("Video List (Multi-select)")
        video_group.setStyleSheet("QGroupBox { font-weight: bold; color: #34d399; }")
        video_layout = QVBoxLayout(video_group)

        btn_layout = QHBoxLayout()
        self.btn_add_videos = QPushButton("+ Add Videos")
        self.btn_add_videos.clicked.connect(self._add_videos)
        btn_layout.addWidget(self.btn_add_videos)
        self.btn_add_folder = QPushButton("+ Add Folder")
        self.btn_add_folder.clicked.connect(self._add_folder)
        btn_layout.addWidget(self.btn_add_folder)
        self.btn_clear_videos = QPushButton("Clear")
        self.btn_clear_videos.clicked.connect(self._clear_videos)
        btn_layout.addWidget(self.btn_clear_videos)
        video_layout.addLayout(btn_layout)

        self.video_list = QListWidget()
        self.video_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.video_list.setMaximumHeight(150)
        self.video_list.setStyleSheet("""
            QListWidget { background-color: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 4px; }
            QListWidget::item { padding: 4px; border-bottom: 1px solid #1e293b; }
            QListWidget::item:selected { background-color: #38bdf8; color: white; }
            QListWidget::item:hover { background-color: #334155; }
        """)
        self.video_list.itemClicked.connect(self._on_video_selected)
        video_layout.addWidget(self.video_list)

        self.video_count_label = QLabel("Selected: 0 videos")
        self.video_count_label.setStyleSheet("color: #94a3b8;")
        video_layout.addWidget(self.video_count_label)
        left_layout.addWidget(video_group)

        # ROI Calibration
        roi_group = QGroupBox("ROI Calibration (Applied to all videos)")
        roi_group.setStyleSheet("QGroupBox { font-weight: bold; color: #fbbf24; }")
        roi_layout = QVBoxLayout(roi_group)

        self.btn_calibrate_roi = QPushButton("Interactive ROI Calibration")
        self.btn_calibrate_roi.clicked.connect(self._calibrate_roi)
        self.btn_calibrate_roi.setEnabled(False)
        roi_layout.addWidget(self.btn_calibrate_roi)

        self.btn_load_roi = QPushButton("Load ROI Config")
        self.btn_load_roi.clicked.connect(self._load_roi_config)
        roi_layout.addWidget(self.btn_load_roi)

        self.btn_save_roi = QPushButton("Save ROI Config")
        self.btn_save_roi.clicked.connect(self._save_roi_config)
        self.btn_save_roi.setEnabled(False)
        roi_layout.addWidget(self.btn_save_roi)

        self.btn_preview_roi = QPushButton("Preview ROI for Each Video")
        self.btn_preview_roi.clicked.connect(self._preview_roi_for_videos)
        self.btn_preview_roi.setEnabled(False)
        roi_layout.addWidget(self.btn_preview_roi)

        self.chk_auto_scale_roi = QCheckBox("Auto-adapt ROI to different resolutions")
        self.chk_auto_scale_roi.setChecked(True)
        self.chk_auto_scale_roi.setToolTip("Scale ROI based on calibration video resolution to other videos")
        roi_layout.addWidget(self.chk_auto_scale_roi)

        self.roi_status_label = QLabel("Status: Not calibrated")
        self.roi_status_label.setStyleSheet("color: #f87171;")
        roi_layout.addWidget(self.roi_status_label)
        left_layout.addWidget(roi_group)

        # Time range analysis
        time_group = QGroupBox("Time Range Analysis")
        time_group.setStyleSheet("QGroupBox { font-weight: bold; color: #a78bfa; }")
        time_layout = QGridLayout(time_group)
        self.chk_time_range = QCheckBox("Enable time range")
        self.chk_time_range.toggled.connect(self._toggle_time_range)
        time_layout.addWidget(self.chk_time_range, 0, 0, 1, 2)
        time_layout.addWidget(QLabel("Start (s):"), 1, 0)
        self.time_start_spin = QDoubleSpinBox()
        self.time_start_spin.setRange(0, 99999)
        self.time_start_spin.setValue(0)
        self.time_start_spin.setDecimals(1)
        self.time_start_spin.setEnabled(False)
        time_layout.addWidget(self.time_start_spin, 1, 1)
        time_layout.addWidget(QLabel("End (s):"), 2, 0)
        self.time_end_spin = QDoubleSpinBox()
        self.time_end_spin.setRange(0, 99999)
        self.time_end_spin.setValue(300)
        self.time_end_spin.setDecimals(1)
        self.time_end_spin.setEnabled(False)
        time_layout.addWidget(self.time_end_spin, 2, 1)
        left_layout.addWidget(time_group)

        # Analysis control
        control_group = QGroupBox("Batch Analysis Control")
        control_group.setStyleSheet("QGroupBox { font-weight: bold; color: #a78bfa; }")
        control_layout = QVBoxLayout(control_group)
        self.btn_start = QPushButton("Start Batch Analysis")
        self.btn_start.setStyleSheet("""
            QPushButton { background-color: #38bdf8; color: white; font-weight: bold; padding: 10px; border-radius: 5px; }
            QPushButton:hover { background-color: #0ea5e9; }
            QPushButton:disabled { background-color: #475569; }
        """)
        self.btn_start.clicked.connect(self._start_batch_analysis)
        self.btn_start.setEnabled(False)
        control_layout.addWidget(self.btn_start)
        self.btn_stop = QPushButton("Stop Analysis")
        self.btn_stop.setStyleSheet("""
            QPushButton { background-color: #f87171; color: white; font-weight: bold; padding: 10px; border-radius: 5px; }
        """)
        self.btn_stop.clicked.connect(self._stop_analysis)
        self.btn_stop.setEnabled(False)
        control_layout.addWidget(self.btn_stop)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet("""
            QProgressBar { border: 2px solid #475569; border-radius: 5px; text-align: center; background-color: #1e293b; }
            QProgressBar::chunk { background-color: #38bdf8; border-radius: 3px; }
        """)
        control_layout.addWidget(self.progress_bar)
        self.current_video_label = QLabel("Current video: None")
        self.current_video_label.setStyleSheet("color: #94a3b8;")
        control_layout.addWidget(self.current_video_label)
        left_layout.addWidget(control_group)

        # Data export
        export_group = QGroupBox("Data Export")
        export_group.setStyleSheet("QGroupBox { font-weight: bold; color: #34d399; }")
        export_layout = QVBoxLayout(export_group)
        self.btn_select_output = QPushButton("Select Output Data...")
        self.btn_select_output.setToolTip(
            "Choose which metrics and sheets are included in Excel exports")
        self.btn_select_output.setStyleSheet(
            "QPushButton { background-color: #38bdf8; color: #0f172a; font-weight: bold; "
            "border-radius: 5px; padding: 6px; }"
            "QPushButton:hover { background-color: #0ea5e9; }"
        )
        self.btn_select_output.clicked.connect(self._select_output_data)
        export_layout.addWidget(self.btn_select_output)
        self.btn_export_excel = QPushButton("Export Batch Excel")
        self.btn_export_excel.clicked.connect(self._export_batch_excel)
        self.btn_export_excel.setEnabled(False)
        export_layout.addWidget(self.btn_export_excel)
        self.btn_export_individual = QPushButton("Export Single Video Excel")
        self.btn_export_individual.clicked.connect(self._export_individual_excel)
        self.btn_export_individual.setEnabled(False)
        export_layout.addWidget(self.btn_export_individual)
        self.btn_save_figures = QPushButton("Save Current Video Charts")
        self.btn_save_figures.clicked.connect(self._save_figures)
        self.btn_save_figures.setEnabled(False)
        export_layout.addWidget(self.btn_save_figures)
        left_layout.addWidget(export_group)

        # Log area
        log_group = QGroupBox("System Log")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        self.log_text.setStyleSheet("""
            QTextEdit { background-color: #0f172a; color: #e2e8f0; font-family: 'Consolas', monospace;
                       font-size: 11px; border: 1px solid #334155; }
        """)
        log_layout.addWidget(self.log_text)
        left_layout.addWidget(log_group)
        left_layout.addStretch()

        # Right tabs
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border: 2px solid #334155; }
            QTabBar::tab { background: #1e293b; color: #94a3b8; padding: 8px 20px;
                          border-top-left-radius: 5px; border-top-right-radius: 5px; }
            QTabBar::tab:selected { background: #38bdf8; color: white; }
        """)

        # Tab 1: Fast Preview
        self.tab_preview = QWidget()
        preview_layout = QVBoxLayout(self.tab_preview)
        self.preview_label = QLabel("Load video and model to start analysis")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("""
            QLabel { background-color: #0f172a; color: #64748b; font-size: 16px;
                    border: 2px dashed #334155; }
        """)
        preview_layout.addWidget(self.preview_label)
        self.tabs.addTab(self.tab_preview, "Fast Preview")

        # Tab 2: Trajectory
        self.tab_trajectory = QWidget()
        traj_layout = QVBoxLayout(self.tab_trajectory)
        self.fig_trajectory = Figure(figsize=(8, 8), facecolor='#0f172a')
        self.canvas_trajectory = FigureCanvas(self.fig_trajectory)
        self.canvas_trajectory.setStyleSheet("background-color: #0f172a;")
        traj_layout.addWidget(self.canvas_trajectory)
        traj_layout.addWidget(NavigationToolbar(self.canvas_trajectory, self))
        self.tabs.addTab(self.tab_trajectory, "Trajectory")

        # Tab 3: Heatmap
        self.tab_heatmap = QWidget()
        heat_layout = QVBoxLayout(self.tab_heatmap)
        self.fig_heatmap = Figure(figsize=(8, 8), facecolor='#0f172a')
        self.canvas_heatmap = FigureCanvas(self.fig_heatmap)
        self.canvas_heatmap.setStyleSheet("background-color: #0f172a;")
        heat_layout.addWidget(self.canvas_heatmap)
        heat_layout.addWidget(NavigationToolbar(self.canvas_heatmap, self))
        self.tabs.addTab(self.tab_heatmap, "Heatmap")

        # Tab 4: Data Table
        self.tab_data = QWidget()
        data_layout = QVBoxLayout(self.tab_data)
        self.data_table = QTableWidget()
        self.data_table.setColumnCount(3)
        self.data_table.setHorizontalHeaderLabels(['Metric', 'Value', 'Unit'])
        self.data_table.setStyleSheet("""
            QTableWidget { background-color: #1e293b; alternate-background-color: #0f172a;
                          color: #e2e8f0; gridline-color: #334155; border: 1px solid #334155; }
            QTableWidget::item:selected { background-color: #38bdf8; color: white; }
            QHeaderView::section { background-color: #334155; color: #e2e8f0;
                                   padding: 8px; font-weight: bold; border: 1px solid #475569; }
        """)
        data_layout.addWidget(self.data_table)
        self.tabs.addTab(self.tab_data, "Data Table")

        # Tab 5: Timeline
        self.tab_timeline = QWidget()
        timeline_layout = QVBoxLayout(self.tab_timeline)
        self.fig_timeline = Figure(figsize=(10, 4), facecolor='#0f172a')
        self.canvas_timeline = FigureCanvas(self.fig_timeline)
        timeline_layout.addWidget(self.canvas_timeline)
        timeline_layout.addWidget(NavigationToolbar(self.canvas_timeline, self))
        self.tabs.addTab(self.tab_timeline, "Timeline")

        # Tab 6: Batch Summary
        self.tab_batch = QWidget()
        batch_layout = QVBoxLayout(self.tab_batch)
        self.batch_table = QTableWidget()
        self.batch_table.setStyleSheet("""
            QTableWidget { background-color: #1e293b; alternate-background-color: #0f172a;
                          color: #e2e8f0; gridline-color: #334155; border: 1px solid #334155; }
            QTableWidget::item:selected { background-color: #38bdf8; color: white; }
            QHeaderView::section { background-color: #334155; color: #e2e8f0;
                                   padding: 8px; font-weight: bold; border: 1px solid #475569; }
        """)
        batch_layout.addWidget(self.batch_table)
        self.tabs.addTab(self.tab_batch, "Batch Summary")

        splitter = QSplitter(Qt.Horizontal)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setWidget(left_panel)
        left_scroll.setMaximumWidth(420)
        splitter.addWidget(left_scroll)
        splitter.addWidget(self.tabs)
        splitter.setSizes([400, 1200])
        main_layout.addWidget(splitter)

    def _setup_menu(self):
        menubar = self.menuBar()
        menubar.setStyleSheet("""
            QMenuBar { background-color: #1e293b; color: #e2e8f0; }
            QMenuBar::item:selected { background-color: #38bdf8; }
            QMenu { background-color: #1e293b; color: #e2e8f0; border: 1px solid #334155; }
            QMenu::item:selected { background-color: #38bdf8; }
        """)
        file_menu = menubar.addMenu("File")
        add_videos_action = QAction("Add Videos", self)
        add_videos_action.setShortcut("Ctrl+O")
        add_videos_action.triggered.connect(self._add_videos)
        file_menu.addAction(add_videos_action)
        add_folder_action = QAction("Add Folder", self)
        add_folder_action.setShortcut("Ctrl+Shift+O")
        add_folder_action.triggered.connect(self._add_folder)
        file_menu.addAction(add_folder_action)
        open_model_action = QAction("Load Model", self)
        open_model_action.setShortcut("Ctrl+M")
        open_model_action.triggered.connect(self._load_model)
        file_menu.addAction(open_model_action)
        file_menu.addSeparator()
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        tools_menu = menubar.addMenu("Tools")
        calibrate_action = QAction("ROI Calibration", self)
        calibrate_action.triggered.connect(self._calibrate_roi)
        tools_menu.addAction(calibrate_action)
        preview_roi_action = QAction("Preview ROI per Video", self)
        preview_roi_action.triggered.connect(self._preview_roi_for_videos)
        tools_menu.addAction(preview_roi_action)

        help_menu = menubar.addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _setup_toolbar(self):
        toolbar = QToolBar()
        toolbar.setStyleSheet("""
            QToolBar { background-color: #1e293b; border: 1px solid #334155; spacing: 5px; padding: 5px; }
        """)
        self.addToolBar(toolbar)

    def _setup_statusbar(self):
        self.statusbar = QStatusBar()
        self.statusbar.setStyleSheet("color: #94a3b8; background-color: #0f172a;")
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("Ready - Add videos")

    def _log(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
        self.statusbar.showMessage(message)

    def _toggle_time_range(self, checked):
        """Toggle time range spinboxes enabled state."""
        self.time_start_spin.setEnabled(checked)
        self.time_end_spin.setEnabled(checked)

    # ========== Video Management ==========
    def _add_videos(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Video Files (Multi-select)", "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*.*)")
        if paths:
            added_count = 0
            for path in paths:
                if path not in self.video_paths:
                    self.video_paths.append(path)
                    item = QListWidgetItem(os.path.basename(path))
                    item.setData(Qt.UserRole, path)
                    item.setToolTip(path)
                    self.video_list.addItem(item)
                    added_count += 1
            self.video_count_label.setText(f"Selected: {len(self.video_paths)} videos")
            self.video_count_label.setStyleSheet("color: #34d399;")
            self._log(f"Added {added_count} videos")
            self.btn_calibrate_roi.setEnabled(True)
            self._check_ready()

    def _add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select folder with videos")
        if folder:
            count = 0
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith(('.mp4', '.avi', '.mkv', '.mov')):
                    path = os.path.join(folder, fname)
                    if path not in self.video_paths:
                        self.video_paths.append(path)
                        item = QListWidgetItem(fname)
                        item.setData(Qt.UserRole, path)
                        item.setToolTip(path)
                        self.video_list.addItem(item)
                        count += 1
            self.video_count_label.setText(f"Selected: {len(self.video_paths)} videos")
            self.video_count_label.setStyleSheet("color: #34d399;")
            self._log(f"Added {count} videos from folder")
            self.btn_calibrate_roi.setEnabled(True)
            self._check_ready()

    def _clear_videos(self):
        self.video_paths.clear()
        self.video_list.clear()
        self.video_count_label.setText("Selected: 0 videos")
        self.video_count_label.setStyleSheet("color: #94a3b8;")
        self.all_results.clear()
        self.btn_calibrate_roi.setEnabled(False)
        self.btn_preview_roi.setEnabled(False)
        self._check_ready()
        self._log("Video list cleared")

    def _on_video_selected(self, item):
        video_path = item.data(Qt.UserRole) if item else None
        if video_path in self.all_results:
            result = self.all_results[video_path]
            self.current_metrics = result.metrics
            self.current_analyzer = result.analyzer
            self._update_data_table(result.metrics)
            self._draw_trajectory()
            self._draw_heatmap()
            self._draw_timeline()
            self._log(f"Viewing result: {result.video_name}")

    # ========== Model Management ==========
    def _load_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Model", "", "Model Files (*.pt *.onnx);;All Files (*.*)")
        if path:
            self.model_path = path
            self.model_path_label.setText(os.path.basename(path))
            self.model_path_label.setStyleSheet("color: #34d399;")
            self._log(f"Model loaded: {path}")
            self._check_ready()

    def _download_default_model(self):
        try:
            from ultralytics import YOLO
            self._log("Downloading default model yolov8n.pt...")
            model = YOLO("yolov8n.pt")
            self.model_path = "yolov8n.pt"
            self.model_path_label.setText("yolov8n.pt (default)")
            self.model_path_label.setStyleSheet("color: #34d399;")
            self._log("Default model downloaded")
            self._check_ready()
        except ImportError:
            QMessageBox.warning(self, "Warning", "Please install ultralytics: pip install ultralytics")
        except Exception as e:
            self._log(f"Download failed: {str(e)}")

    def _load_default_model(self):
        if os.path.isfile(DEFAULT_MOUSE_MODEL):
            self.model_path = DEFAULT_MOUSE_MODEL
            self.model_path_label.setText(os.path.basename(DEFAULT_MOUSE_MODEL) + " (default)")
            self.model_path_label.setStyleSheet("color: #34d399;")
            self._log(f"Default model loaded: {DEFAULT_MOUSE_MODEL}")
            self._check_ready()
        else:
            self._log(f"Default model not found: {DEFAULT_MOUSE_MODEL}")

    # ========== ROI Management ==========
    def _calibrate_roi(self):
        if not self.video_paths:
            QMessageBox.warning(self, "Warning", "Please add videos first")
            return
        try:
            dialog = ROICalibrationDialog(self.video_paths, 0, self)
            if dialog.exec_() == QDialog.Accepted:
                self.base_roi_manager = dialog.get_roi_manager()
                self.per_video_adjustments = dialog.get_per_video_adjustments()
                self.roi_manager = self.base_roi_manager
                cal_shape = self.base_roi_manager._calibration_frame_shape
                if cal_shape:
                    self.roi_status_label.setText(f"Status: Calibrated ({cal_shape[1]}x{cal_shape[0]})")
                else:
                    self.roi_status_label.setText("Status: Calibrated")
                self.roi_status_label.setStyleSheet("color: #34d399;")
                self.btn_save_roi.setEnabled(True)
                self.btn_preview_roi.setEnabled(True)
                cal_video = self.video_paths[dialog.calibration_video_index]
                self._log(f"ROI calibrated ({os.path.basename(cal_video)})")
                if self.per_video_adjustments:
                    adjusted_count = len([v for v in self.per_video_adjustments.values() if v])
                    self._log(f"Per-video adjustments saved for {adjusted_count} videos")
                self._check_ready()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"ROI calibration failed: {str(e)}")

    def _load_roi_config(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load ROI Config", "", "JSON Files (*.json)")
        if path:
            try:
                self.base_roi_manager = ROIManager()
                self.base_roi_manager.load_config(path)
                self.roi_manager = self.base_roi_manager
                self.per_video_adjustments = {}
                self.roi_status_label.setText("Status: Loaded")
                self.roi_status_label.setStyleSheet("color: #34d399;")
                self.btn_save_roi.setEnabled(True)
                self.btn_preview_roi.setEnabled(True)
                self._log(f"ROI config loaded: {path}")
                self._check_ready()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Load failed: {str(e)}")

    def _save_roi_config(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save ROI Config", "", "JSON Files (*.json)")
        if path:
            if not path.endswith('.json'):
                path += '.json'
            self.roi_manager.save_config(path)
            self._log(f"ROI config saved: {path}")

    def _preview_roi_for_videos(self):
        """Preview ROI overlay for each video"""
        if not self.base_roi_manager or not self.video_paths:
            return
        for path in self.video_paths:
            cap = cv2.VideoCapture(path)
            ret, frame = cap.read()
            cap.release()
            if ret:
                frame_h, frame_w = frame.shape[:2]
                roi = self.base_roi_manager.get_roi_for_frame(
                    (frame_h, frame_w),
                    auto_scale=self.chk_auto_scale_roi.isChecked(),
                )
                display = roi.draw_on_image(frame, alpha=0.3)
                preview_path = os.path.splitext(path)[0] + "_roi_preview.jpg"
                cv2.imwrite(preview_path, display)
                self._log(f"ROI preview saved: {preview_path}")
        QMessageBox.information(self, "Done", f"ROI previews saved for {len(self.video_paths)} videos")

    def _check_ready(self):
        ready = (self.model_path is not None and len(self.video_paths) > 0
                 and self.roi_manager.is_calibrated)
        self.btn_start.setEnabled(ready)
        if ready:
            self._log("Ready to start batch analysis")

    # ========== Analysis Control ==========
    def _start_batch_analysis(self):
        if not all([self.model_path, len(self.video_paths) > 0, self.roi_manager.is_calibrated]):
            QMessageBox.warning(self, "Warning", "Please complete all configuration")
            return

        # Time range validation
        time_range = None
        if self.chk_time_range.isChecked():
            start_sec = self.time_start_spin.value()
            end_sec = self.time_end_spin.value()
            if start_sec < 0:
                QMessageBox.warning(self, "Warning", "Start time must be >= 0.")
                return
            if end_sec <= start_sec:
                QMessageBox.warning(self, "Warning", "End time must be greater than start time.")
                return
            time_range = (start_sec, end_sec)

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setValue(0)
        self.all_results.clear()
        self._log(f"Starting batch analysis of {len(self.video_paths)} videos...")

        self.analysis_thread = AnalysisThread(
            self.video_paths, self.model_path, self.base_roi_manager,
            self.confidence_spin.value(), time_range=time_range,
            preview_interval=1,
            auto_scale_roi=self.chk_auto_scale_roi.isChecked(),
            per_video_adjustments=self.per_video_adjustments
        )
        self.analysis_thread.progress.connect(self._on_progress_update)
        self.analysis_thread.preview_frame.connect(self._on_preview_frame)
        self.analysis_thread.video_finished.connect(self._on_video_finished)
        self.analysis_thread.all_finished.connect(self._on_all_finished)
        self.analysis_thread.log.connect(self._log)
        self.analysis_thread.error.connect(self._on_analysis_error)
        self.analysis_thread.start()

    def _stop_analysis(self):
        if self.analysis_thread:
            self.analysis_thread.stop()
            self.analysis_thread.wait()
        self.btn_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self._log("Analysis stopped")

    def _on_progress_update(self, progress, video_name):
        self.progress_bar.setValue(progress)
        self.current_video_label.setText(f"Current: {video_name}")

    def _on_preview_frame(self, frame, video_name, frame_id):
        """Fast preview - downsampled frame display"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        # Limit display size
        max_display = QSize(960, 720)
        label_size = self.preview_label.size()
        display_w = min(label_size.width(), max_display.width())
        display_h = min(label_size.height(), max_display.height())
        if display_w <= 0 or display_h <= 0:
            display_w, display_h = max_display.width(), max_display.height()
        display_size = QSize(display_w, display_h)
        scaled = pixmap.scaled(display_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(scaled)
        self.current_video_label.setText(f"Current: {video_name} | Frame {frame_id}")

    def _on_video_finished(self, metrics, video_key):
        if video_key in self.analysis_thread.results:
            self.all_results[video_key] = self.analysis_thread.results[video_key]
        self._update_batch_table()

    def _on_all_finished(self):
        self.btn_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self.btn_export_excel.setEnabled(True)
        self.btn_export_individual.setEnabled(True)
        self.btn_save_figures.setEnabled(True)
        self.current_video_label.setText("Current: All completed")
        self._log(f"All videos completed! Total: {len(self.all_results)}")
        self.tabs.setCurrentIndex(5)
        if self.all_results:
            first_result = list(self.all_results.values())[0]
            self.current_metrics = first_result.metrics
            self.current_analyzer = first_result.analyzer
            self._update_data_table(first_result.metrics)
            self._draw_trajectory()
            self._draw_heatmap()
            self._draw_timeline()

    def _on_analysis_error(self, error_msg):
        """Handle analysis thread errors and restore UI state."""
        self.btn_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self._log(f"Analysis error: {error_msg}")
        QMessageBox.critical(self, "Analysis Error", f"An error occurred during analysis:\n{error_msg}")

    # ========== Data Table ==========
    def _update_data_table(self, metrics):
        data = metrics.to_dict()
        self.data_table.setRowCount(len(data))
        for i, (key, value) in enumerate(data.items()):
            self.data_table.setItem(i, 0, QTableWidgetItem(key))
            self.data_table.setItem(i, 1, QTableWidgetItem(str(value)))
            unit = ""
            if "Time" in key or "Duration" in key:
                unit = "s"
            elif "Distance" in key:
                unit = "cm" if "cm" in key else "m"
            elif "Speed" in key:
                unit = "cm/s"
            elif "Percent" in key or "%" in key:
                unit = "%"
            elif "Entries" in key:
                unit = "count"
            self.data_table.setItem(i, 2, QTableWidgetItem(unit))
        self.data_table.resizeColumnsToContents()

    def _update_batch_table(self):
        if not self.all_results:
            return
        headers = ['Video', 'Duration(s)', 'OE', 'OT(s)', 'CE', 'CT(s)', 'OE%', 'OT%',
                   'Total Distance(m)', 'Avg Speed']
        self.batch_table.setColumnCount(len(headers))
        self.batch_table.setHorizontalHeaderLabels(headers)
        self.batch_table.setRowCount(len(self.all_results))

        for i, (name, result) in enumerate(sorted(self.all_results.items())):
            m = result.metrics
            values = [result.video_name, f"{m.total_time:.1f}", str(m.open_arm_entries),
                     f"{m.open_arm_time:.1f}", str(m.closed_arm_entries),
                     f"{m.closed_arm_time:.1f}", f"{m.oe_percent:.1f}",
                     f"{m.ot_percent:.1f}", f"{m.total_distance/1000:.2f}",
                     f"{m.avg_speed/10:.2f}"]
            for j, val in enumerate(values):
                item = QTableWidgetItem(val)
                if j == 0:
                    item.setToolTip(result.video_path)
                self.batch_table.setItem(i, j, item)

        self.batch_table.resizeColumnsToContents()
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    # ========== Charts ==========
    def _draw_trajectory(self):
        if not self.current_analyzer or not self.current_analyzer.tracks:
            return
        self.fig_trajectory.clear()
        ax = self.fig_trajectory.add_subplot(111)
        ax.set_facecolor('#0f172a')
        self._draw_maze_background(ax, roi_manager=self.current_analyzer.roi)
        x, y = self.current_analyzer.get_trajectory_data()
        lc = None
        if len(x) >= 2:
            points = np.array([x, y]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            norm = plt.Normalize(0, max(len(segments) - 1, 1))
            lc = LineCollection(segments, cmap=self.traj_cmap, norm=norm, alpha=0.8, linewidth=2)
            lc.set_array(np.arange(len(segments)))
            ax.add_collection(lc)
        ax.scatter(x[0], y[0], color='lime', s=100, marker='o', zorder=5,
                  edgecolors='white', linewidth=2, label='Start')
        ax.scatter(x[-1], y[-1], color='red', s=100, marker='s', zorder=5,
                  edgecolors='white', linewidth=2, label='End')
        if self.current_analyzer.roi and self.current_analyzer.roi.zones:
            xs = []
            ys = []
            for zone in self.current_analyzer.roi.zones:
                xs.extend([zone.x1, zone.x2])
                ys.extend([zone.y1, zone.y2])
            x_min = min(np.min(x), min(xs)) - 20
            x_max = max(np.max(x), max(xs)) + 20
            y_min = min(np.min(y), min(ys)) - 20
            y_max = max(np.max(y), max(ys)) + 20
        else:
            x_min, x_max = np.min(x) - 20, np.max(x) + 20
            y_min, y_max = np.min(y) - 20, np.max(y) + 20
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.invert_yaxis()  # Image coordinates: y increases downward
        ax.set_aspect('equal')
        ax.set_title('Trajectory Analysis', color='white', fontsize=14, fontweight='bold')
        ax.set_xlabel('X (pixels)', color='white')
        ax.set_ylabel('Y (pixels)', color='white')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#1e293b', edgecolor='white', labelcolor='white')
        ax.grid(True, alpha=0.2, color='white')
        if lc is not None:
            cbar = self.fig_trajectory.colorbar(lc, ax=ax, fraction=0.046)
            cbar.set_label('Time (frames)', color='white')
            cbar.ax.tick_params(colors='white')
        self.canvas_trajectory.draw()

    def _draw_heatmap(self):
        if not self.current_analyzer or len(self.current_analyzer.tracks) < 10:
            return
        self.fig_heatmap.clear()
        ax = self.fig_heatmap.add_subplot(111)
        ax.set_facecolor('#0f172a')
        x, y = self.current_analyzer.get_trajectory_data()
        data = np.vstack([x, y])
        try:
            kde = gaussian_kde(data, bw_method=0.15)
        except np.linalg.LinAlgError:
            # Degenerate track (mouse barely moved): singular covariance
            self._log("Heatmap skipped: tracking points have no spatial variance")
            return
        x_min, x_max = x.min() - 20, x.max() + 20
        y_min, y_max = y.min() - 20, y.max() + 20
        # Include ROI bounds so maze zones the mouse never entered stay visible
        roi = self.current_analyzer.roi
        if roi and roi.zones:
            xs, ys = [], []
            for zone in roi.zones:
                xs.extend([zone.x1, zone.x2])
                ys.extend([zone.y1, zone.y2])
            x_min, x_max = min(x_min, min(xs) - 20), max(x_max, max(xs) + 20)
            y_min, y_max = min(y_min, min(ys) - 20), max(y_max, max(ys) + 20)
        xi, yi = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
        positions = np.vstack([xi.ravel(), yi.ravel()])
        zi = np.reshape(kde(positions).T, xi.shape)
        im = ax.pcolormesh(xi, yi, zi, shading='gouraud', cmap=self.heat_cmap, alpha=0.8)
        self._draw_maze_background(ax, alpha=0.15, roi_manager=self.current_analyzer.roi)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.invert_yaxis()  # Image coordinates: y increases downward
        ax.set_aspect('equal')
        ax.set_title('Spatial Distribution Heatmap', color='white', fontsize=14, fontweight='bold')
        ax.set_xlabel('X (pixels)', color='white')
        ax.set_ylabel('Y (pixels)', color='white')
        ax.tick_params(colors='white')
        cbar = self.fig_heatmap.colorbar(im, ax=ax, fraction=0.046)
        cbar.set_label('Density', color='white')
        cbar.ax.tick_params(colors='white')
        self.canvas_heatmap.draw()

    def _draw_timeline(self):
        if not self.current_analyzer or not self.current_analyzer.tracks:
            return
        self.fig_timeline.clear()
        ax = self.fig_timeline.add_subplot(111)
        ax.set_facecolor('#0f172a')
        df = self.current_analyzer.get_zone_timeline()
        if len(df) == 0:
            return
        zone_colors = {'center': '#fbbf24', 'open_arm': '#34d399',
                       'closed_arm': '#f87171', 'unknown': '#64748b'}
        zone_map = {'center': 2, 'open_arm': 3, 'closed_arm': 1, 'unknown': 0}
        df['zone_code'] = df['zone'].map(zone_map)
        ax.scatter(df['time'], df['zone_code'],
                  c=[zone_colors.get(z, '#64748b') for z in df['zone']], s=10, alpha=0.6)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels(['Unknown', 'Closed Arm', 'Center', 'Open Arm'])
        ax.set_xlabel('Time (s)', color='white')
        ax.set_ylabel('Zone', color='white')
        ax.set_title('Zone Timeline', color='white', fontsize=14, fontweight='bold')
        ax.tick_params(colors='white')
        ax.grid(True, alpha=0.2, color='white')
        ax2 = ax.twinx()
        ax2.plot(df['time'], df['speed'] / 10, color='#38bdf8', alpha=0.5, linewidth=1)
        ax2.set_ylabel('Speed (cm/s)', color='#38bdf8')
        ax2.tick_params(colors='#38bdf8')
        self.canvas_timeline.draw()

    def _draw_maze_background(self, ax, alpha=0.3, roi_manager=None):
        target_roi = roi_manager or self.roi_manager
        if not target_roi.zones:
            return
        for zone in target_roi.zones:
            if zone.polygon and len(zone.polygon) >= 3:
                poly = MplPolygon(zone.polygon, closed=True, facecolor=zone.color,
                                  edgecolor='white', linewidth=2, alpha=alpha)
                ax.add_patch(poly)
            else:
                rect = Rectangle((zone.x1, zone.y1), zone.width(), zone.height(),
                               facecolor=zone.color, edgecolor='white', linewidth=2, alpha=alpha)
                ax.add_patch(rect)

    # ========== Export ==========
    def _selected_metric_dict(self, metrics: BehaviorMetrics) -> dict:
        """Return metrics.to_dict() filtered by the user's output selection."""
        d = metrics.to_dict()
        keys = self.export_metric_keys if self.export_metric_keys is not None else list(d.keys())
        return {k: d[k] for k in keys if k in d}

    def _select_output_data(self):
        """Dialog to choose which metrics and sheets are included in Excel exports."""
        all_metrics = list(BehaviorMetrics().to_dict().keys())
        selected = self.export_metric_keys if self.export_metric_keys is not None else all_metrics

        dialog = QDialog(self)
        dialog.setWindowTitle("Select Output Data")
        dialog.setMinimumWidth(420)
        layout = QVBoxLayout(dialog)

        # Sheet selection (batch Excel)
        sheet_group = QGroupBox("Batch Excel Sheets")
        sheet_layout = QVBoxLayout(sheet_group)
        chk_summary = QCheckBox("Batch Summary (metrics table)")
        chk_timelines = QCheckBox("Per-video Zone Timelines")
        chk_stats = QCheckBox("Statistics (summary describe)")
        chk_summary.setChecked(self.export_sheet_opts['summary'])
        chk_timelines.setChecked(self.export_sheet_opts['timelines'])
        chk_stats.setChecked(self.export_sheet_opts['statistics'])
        sheet_layout.addWidget(chk_summary)
        sheet_layout.addWidget(chk_timelines)
        sheet_layout.addWidget(chk_stats)
        layout.addWidget(sheet_group)

        # Metric selection
        metric_group = QGroupBox("Metrics to Export")
        metric_outer = QVBoxLayout(metric_group)
        btn_row = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_none = QPushButton("Select None")
        btn_row.addWidget(btn_all)
        btn_row.addWidget(btn_none)
        metric_outer.addLayout(btn_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        metric_checks = []
        for key in all_metrics:
            chk = QCheckBox(key)
            chk.setChecked(key in selected)
            metric_checks.append(chk)
            scroll_layout.addWidget(chk)
        scroll_widget.setLayout(scroll_layout)
        scroll.setWidget(scroll_widget)
        metric_outer.addWidget(scroll)
        layout.addWidget(metric_group)

        btn_all.clicked.connect(lambda: [c.setChecked(True) for c in metric_checks])
        btn_none.clicked.connect(lambda: [c.setChecked(False) for c in metric_checks])

        # Chart export selection (Save Current Video Charts)
        chart_group = QGroupBox("Charts to Export")
        chart_layout = QHBoxLayout(chart_group)
        chk_traj_chart = QCheckBox("Trajectory")
        chk_heat_chart = QCheckBox("Heatmap")
        chk_tl_chart = QCheckBox("Timeline")
        chk_traj_chart.setChecked(self.export_chart_opts['trajectory'])
        chk_heat_chart.setChecked(self.export_chart_opts['heatmap'])
        chk_tl_chart.setChecked(self.export_chart_opts['timeline'])
        chart_layout.addWidget(chk_traj_chart)
        chart_layout.addWidget(chk_heat_chart)
        chart_layout.addWidget(chk_tl_chart)
        layout.addWidget(chart_group)

        # Colormap selection
        cmap_group = QGroupBox("Chart Colormaps")
        cmap_layout = QGridLayout(cmap_group)
        traj_cmaps = ['plasma', 'viridis', 'jet', 'turbo', 'rainbow',
                      'coolwarm', 'hot', 'inferno', 'magma', 'cividis']
        heat_cmaps = ['YlOrRd', 'jet', 'hot', 'turbo', 'viridis',
                      'plasma', 'inferno', 'rainbow', 'coolwarm', 'Reds']
        cmap_layout.addWidget(QLabel("Trajectory:"), 0, 0)
        combo_traj = QComboBox()
        combo_traj.addItems(traj_cmaps)
        combo_traj.setCurrentText(self.traj_cmap)
        cmap_layout.addWidget(combo_traj, 0, 1)
        cmap_layout.addWidget(QLabel("Heatmap:"), 1, 0)
        combo_heat = QComboBox()
        combo_heat.addItems(heat_cmaps)
        combo_heat.setCurrentText(self.heat_cmap)
        cmap_layout.addWidget(combo_heat, 1, 1)
        layout.addWidget(cmap_group)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)

        if dialog.exec_() != QDialog.Accepted:
            return

        chosen = [key for key, chk in zip(all_metrics, metric_checks) if chk.isChecked()]
        if not chk_summary.isChecked() and not chk_timelines.isChecked() and not chk_stats.isChecked():
            QMessageBox.warning(self, "Warning", "At least one sheet must be selected")
            return
        self.export_metric_keys = chosen
        self.export_sheet_opts = {
            'summary': chk_summary.isChecked(),
            'timelines': chk_timelines.isChecked(),
            'statistics': chk_stats.isChecked(),
        }
        self.export_chart_opts = {
            'trajectory': chk_traj_chart.isChecked(),
            'heatmap': chk_heat_chart.isChecked(),
            'timeline': chk_tl_chart.isChecked(),
        }
        cmap_changed = (combo_traj.currentText() != self.traj_cmap or
                        combo_heat.currentText() != self.heat_cmap)
        self.traj_cmap = combo_traj.currentText()
        self.heat_cmap = combo_heat.currentText()
        # Repaint open charts with the new colormaps
        if cmap_changed and self.current_analyzer:
            self._draw_trajectory()
            self._draw_heatmap()
        self._log(f"Output selection saved: {len(chosen)}/{len(all_metrics)} metrics, "
                  f"sheets={self.export_sheet_opts}, charts={self.export_chart_opts}, "
                  f"cmaps=({self.traj_cmap}, {self.heat_cmap})")

    def _export_batch_excel(self):
        if not self.all_results:
            QMessageBox.warning(self, "Warning", "No data to export")
            return
        if not any(self.export_sheet_opts.values()):
            QMessageBox.warning(self, "Warning",
                                "All sheets are disabled. Use 'Select Output Data' to enable at least one.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Batch Excel",
            f"EPM_Batch_Results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            "Excel Files (*.xlsx)")
        if path:
            if not path.endswith('.xlsx'):
                path += '.xlsx'
            try:
                with pd.ExcelWriter(path, engine='openpyxl') as writer:
                    summary_data = []
                    for name, result in sorted(self.all_results.items()):
                        row = {
                            'Video': result.video_name,
                            'Video Path': result.video_path,
                        }
                        row.update(self._selected_metric_dict(result.metrics))
                        summary_data.append(row)
                    summary_df = pd.DataFrame(summary_data)

                    if self.export_sheet_opts['summary']:
                        summary_df.to_excel(writer, sheet_name='Batch Summary', index=False)

                    if self.export_sheet_opts['timelines']:
                        used_sheet_names = set()
                        for name, result in sorted(self.all_results.items()):
                            base_name = os.path.splitext(result.video_name)[0]
                            safe_name = ''.join(ch for ch in base_name if ch not in '[]:*?/\\') or 'video'
                            sheet_name = safe_name[:31]
                            suffix = 1
                            while sheet_name in used_sheet_names:
                                suffix_str = f"_{suffix}"
                                sheet_name = f"{safe_name[:31-len(suffix_str)]}{suffix_str}"
                                suffix += 1
                            used_sheet_names.add(sheet_name)
                            traj_df = result.analyzer.get_zone_timeline()
                            traj_df.to_excel(writer, sheet_name=sheet_name, index=False)

                    if self.export_sheet_opts['statistics']:
                        stats = summary_df.describe()
                        stats.to_excel(writer, sheet_name='Statistics')

                self._log(f"Batch Excel exported: {path}")
                QMessageBox.information(self, "Success", f"Batch data exported!\n{len(self.all_results)} videos")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Export failed: {str(e)}")

    def _export_individual_excel(self):
        if not self.current_metrics or not self.current_analyzer:
            QMessageBox.warning(self, "Warning", "Please select a video and view results")
            return
        selected = self.video_list.selectedItems()
        if not selected:
            QMessageBox.warning(self, "Warning", "Please select a video from the list")
            return
        video_path = selected[0].data(Qt.UserRole)
        if video_path not in self.all_results:
            QMessageBox.warning(self, "Warning", "No analysis result for selected video")
            return
        video_name = self.all_results[video_path].video_name
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Single Video Excel",
            f"EPM_{video_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            "Excel Files (*.xlsx)")
        if path:
            if not path.endswith('.xlsx'):
                path += '.xlsx'
            try:
                # Same sheets as analyzer.export_to_excel, but the Metrics
                # sheet honors the 'Select Output Data' metric selection.
                with pd.ExcelWriter(path, engine='openpyxl') as writer:
                    metrics_df = pd.DataFrame([self._selected_metric_dict(self.current_metrics)])
                    metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
                    traj_df = self.current_analyzer.get_zone_timeline()
                    traj_df.to_excel(writer, sheet_name='Trajectory', index=False)
                    if len(traj_df) > 0:
                        traj_df['time_bin'] = pd.cut(traj_df['time'], bins=30)
                        timeline = traj_df.groupby('time_bin')['zone'].value_counts().unstack(fill_value=0)
                        timeline.to_excel(writer, sheet_name='Timeline')
                    zone_stats = traj_df.groupby('zone').agg(
                        {'time': ['count', 'min', 'max'], 'speed': ['mean', 'max']}).reset_index()
                    zone_stats.to_excel(writer, sheet_name='Zone Stats', index=False)
                self._log(f"Single Excel exported: {path}")
                QMessageBox.information(self, "Success", "Data exported!")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Export failed: {str(e)}")

    def _save_figures(self):
        if not any(self.export_chart_opts.values()):
            QMessageBox.warning(self, "Warning",
                                "All charts are disabled. Use 'Select Output Data' to enable at least one.")
            return
        path = QFileDialog.getExistingDirectory(self, "Select save directory")
        if path:
            try:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                saved = []
                if self.export_chart_opts['trajectory']:
                    self.fig_trajectory.savefig(f"{path}/trajectory_{timestamp}.png",
                                               dpi=300, bbox_inches='tight', facecolor='#0f172a')
                    saved.append('trajectory')
                if self.export_chart_opts['heatmap']:
                    self.fig_heatmap.savefig(f"{path}/heatmap_{timestamp}.png",
                                            dpi=300, bbox_inches='tight', facecolor='#0f172a')
                    saved.append('heatmap')
                if self.export_chart_opts['timeline']:
                    self.fig_timeline.savefig(f"{path}/timeline_{timestamp}.png",
                                             dpi=300, bbox_inches='tight', facecolor='#0f172a')
                    saved.append('timeline')
                self._log(f"Charts saved to: {path} ({', '.join(saved)})")
                QMessageBox.information(self, "Success", f"Charts saved: {', '.join(saved)}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Save failed: {str(e)}")

    def _show_about(self):
        QMessageBox.about(self, "About",
            "<h2>Elevated Plus Maze Analysis System v4.0</h2>"
            "<p>YOLO-based tracking behavioral analysis tool</p>"
            "<p>Features:</p>"
            "<ul>"
            "<li>Multi-video batch processing</li>"
            "<li>Mouse-interactive ROI calibration with zoom/rotate</li>"
            "<li>Time range analysis</li>"
            "<li>ROI preview per video</li>"
            "<li>Fast preview mode (no real-time tracking)</li>"
            "</ul>"
            "<p>Date: 2026-07-13</p>")

    def closeEvent(self, event):
        if self.analysis_thread and self.analysis_thread.isRunning():
            self.analysis_thread.stop()
            self.analysis_thread.wait(2000)
        event.accept()