import os
import sys
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QTableWidget, QTableWidgetItem, QProgressBar,
    QTabWidget, QSpinBox, QDoubleSpinBox, QGroupBox, QGridLayout,
    QSplitter, QTextEdit, QMessageBox, QCheckBox, QListWidget,
    QListWidgetItem, QAbstractItemView, QHeaderView, QDialog,
    QScrollArea, QSizePolicy
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", ".."))

from widgets.plot_canvas import (
    PlotCanvas, draw_trajectory, draw_heatmap, draw_zone_timeline
)
from widgets.model_utils import prefer_engine
from widgets.engine_export import add_export_button
from export.excel_export import export_excel, export_batch_excel, default_filename
from export.chart_export import export_charts

from .roi_manager import ROIManager
from .analyzer import TrackingAnalyzer
from .worker import AnalysisThread
from .dialogs import ROICalibrationDialog
from .models import BehaviorMetrics, VideoResult

if getattr(sys, "frozen", False):
    # Packaged with PyInstaller: bundled models live under sys._MEIPASS
    # (see BehaviorPlatform.spec, datas section).
    DEFAULT_MOUSE_MODEL = os.path.join(sys._MEIPASS, "epm_analyzer", "model", "mouse.pt")
else:
    DEFAULT_MOUSE_MODEL = os.path.join(SCRIPT_DIR, "..", "..", "..", "epm_analyzer", "model", "mouse.pt")


class EPMWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_paths = []
        self.model_path = None
        self.roi_manager = ROIManager()
        self.base_roi_manager = None
        self.per_video_adjustments = {}
        self.per_video_roi_managers = {}  # {video_index: ROIManager} from per-video seg-fit
        self.current_analyzer = None
        self.current_metrics = None
        self.analysis_thread = None
        self.all_results = {}
        self.traj_cmap = 'plasma'
        self.heat_cmap = 'YlOrRd'
        self._setup_ui()
        self._load_default_model()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        left_panel = QWidget()
        left_panel.setMaximumWidth(380)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)

        # Back button
        back_btn = QPushButton("< Back to Launcher")
        back_btn.setFixedHeight(32)
        back_btn.clicked.connect(self._go_back)
        left_layout.addWidget(back_btn)

        # Model configuration
        model_group = QGroupBox("YOLO Model Configuration")
        model_layout = QGridLayout(model_group)
        model_layout.addWidget(QLabel("Model Path:"), 0, 0)
        self.model_path_label = QLabel("Not loaded")
        self.model_path_label.setStyleSheet("color: #64748b;")
        self.model_path_label.setWordWrap(True)
        model_layout.addWidget(self.model_path_label, 0, 1)
        self.btn_load_model = QPushButton("Load Model")
        self.btn_load_model.clicked.connect(self._load_model)
        model_layout.addWidget(self.btn_load_model, 1, 0)
        self.btn_download_model = QPushButton("Download Default")
        self.btn_download_model.clicked.connect(self._download_default_model)
        model_layout.addWidget(self.btn_download_model, 1, 1)
        add_export_button(self, model_layout, 2)
        model_layout.addWidget(QLabel("Confidence:"), 3, 0)
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.01, 1.0)
        self.confidence_spin.setValue(0.5)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setDecimals(2)
        model_layout.addWidget(self.confidence_spin, 3, 1)
        left_layout.addWidget(model_group)

        # Video list
        video_group = QGroupBox("Video List (Multi-select)")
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
        self.video_list.itemClicked.connect(self._on_video_selected)
        video_layout.addWidget(self.video_list)
        self.video_count_label = QLabel("Selected: 0 videos")
        self.video_count_label.setStyleSheet("color: #64748b;")
        video_layout.addWidget(self.video_count_label)
        left_layout.addWidget(video_group)

        # ROI Calibration
        roi_group = QGroupBox("ROI Calibration")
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
        self.chk_auto_scale_roi = QCheckBox("Auto-adapt ROI to different resolutions")
        self.chk_auto_scale_roi.setChecked(True)
        roi_layout.addWidget(self.chk_auto_scale_roi)
        self.roi_status_label = QLabel("Status: Not calibrated")
        self.roi_status_label.setStyleSheet("color: #dc2626;")
        roi_layout.addWidget(self.roi_status_label)
        left_layout.addWidget(roi_group)

        # Time range
        time_group = QGroupBox("Time Range Analysis")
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
        control_layout = QVBoxLayout(control_group)
        self.btn_start = QPushButton("Start Batch Analysis")
        self.btn_start.setStyleSheet(
            "QPushButton { background-color: #0284c7; color: white; font-weight: bold; padding: 10px; border-radius: 5px; }"
            "QPushButton:hover { background-color: #0369a1; }"
            "QPushButton:disabled { background-color: #cbd5e1; }")
        self.btn_start.clicked.connect(self._start_batch_analysis)
        self.btn_start.setEnabled(False)
        control_layout.addWidget(self.btn_start)
        self.btn_stop = QPushButton("Stop Analysis")
        self.btn_stop.setStyleSheet(
            "QPushButton { background-color: #dc2626; color: white; font-weight: bold; padding: 10px; border-radius: 5px; }")
        self.btn_stop.clicked.connect(self._stop_analysis)
        self.btn_stop.setEnabled(False)
        control_layout.addWidget(self.btn_stop)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        control_layout.addWidget(self.progress_bar)
        self.current_video_label = QLabel("Current video: None")
        self.current_video_label.setStyleSheet("color: #64748b;")
        control_layout.addWidget(self.current_video_label)
        left_layout.addWidget(control_group)

        # Export
        export_group = QGroupBox("Data Export")
        export_layout = QVBoxLayout(export_group)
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

        # Log
        log_group = QGroupBox("System Log")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        log_layout.addWidget(self.log_text)
        left_layout.addWidget(log_group)
        left_layout.addStretch()

        # Right tabs
        self.tabs = QTabWidget()

        # Tab: Preview
        self.tab_preview = QWidget()
        preview_layout = QVBoxLayout(self.tab_preview)
        self.preview_label = QLabel("Load video and model to start analysis")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.preview_label.setStyleSheet(
            "QLabel { background-color: #ffffff; color: #64748b; font-size: 16px; border: 2px dashed #e2e8f0; }")
        preview_layout.addWidget(self.preview_label)
        self.tabs.addTab(self.tab_preview, "Preview")

        # Tab: Trajectory (OFT white-bg style)
        self.tab_trajectory = QWidget()
        traj_layout = QVBoxLayout(self.tab_trajectory)
        self.canvas_trajectory = PlotCanvas(self, width=8, height=8)
        self.traj_toolbar = NavigationToolbar(self.canvas_trajectory, self)
        traj_layout.addWidget(self.traj_toolbar)
        traj_layout.addWidget(self.canvas_trajectory)
        self.tabs.addTab(self.tab_trajectory, "Trajectory")

        # Tab: Heatmap
        self.tab_heatmap = QWidget()
        heat_layout = QVBoxLayout(self.tab_heatmap)
        self.canvas_heatmap = PlotCanvas(self, width=8, height=8)
        self.heat_toolbar = NavigationToolbar(self.canvas_heatmap, self)
        heat_layout.addWidget(self.heat_toolbar)
        heat_layout.addWidget(self.canvas_heatmap)
        self.tabs.addTab(self.tab_heatmap, "Heatmap")

        # Tab: Data Table
        self.tab_data = QWidget()
        data_layout = QVBoxLayout(self.tab_data)
        self.data_table = QTableWidget()
        self.data_table.setColumnCount(3)
        self.data_table.setHorizontalHeaderLabels(['Metric', 'Value', 'Unit'])
        data_layout.addWidget(self.data_table)
        self.tabs.addTab(self.tab_data, "Data Table")

        # Tab: Timeline
        self.tab_timeline = QWidget()
        timeline_layout = QVBoxLayout(self.tab_timeline)
        self.canvas_timeline = PlotCanvas(self, width=10, height=4)
        self.timeline_toolbar = NavigationToolbar(self.canvas_timeline, self)
        timeline_layout.addWidget(self.timeline_toolbar)
        timeline_layout.addWidget(self.canvas_timeline)
        self.tabs.addTab(self.tab_timeline, "Timeline")

        # Tab: Batch Summary
        self.tab_batch = QWidget()
        batch_layout = QVBoxLayout(self.tab_batch)
        self.batch_table = QTableWidget()
        self.batch_table.cellClicked.connect(self._on_batch_row_clicked)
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

    def closeEvent(self, event):
        if hasattr(self, 'analysis_thread') and self.analysis_thread and self.analysis_thread.isRunning():
            self.analysis_thread.stop()
            self.analysis_thread.wait(3000)
        super().closeEvent(event)

    def _go_back(self):
        if hasattr(self, 'analysis_thread') and self.analysis_thread and self.analysis_thread.isRunning():
            self.analysis_thread.stop()
            self.analysis_thread.wait(3000)
        launcher = self.window()
        if hasattr(launcher, 'go_home'):
            launcher.go_home()

    def _log(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")

    def _toggle_time_range(self, checked):
        self.time_start_spin.setEnabled(checked)
        self.time_end_spin.setEnabled(checked)

    # ========== Video Management ==========
    def _add_videos(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Video Files", "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*.*)")
        if paths:
            added = 0
            for path in paths:
                if path not in self.video_paths:
                    self.video_paths.append(path)
                    item = QListWidgetItem(os.path.basename(path))
                    item.setData(Qt.UserRole, path)
                    item.setToolTip(path)
                    self.video_list.addItem(item)
                    added += 1
            self.video_count_label.setText(f"Selected: {len(self.video_paths)} videos")
            self.video_count_label.setStyleSheet("color: #059669;")
            self._log(f"Added {added} videos")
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
            self.video_count_label.setStyleSheet("color: #059669;")
            self._log(f"Added {count} videos from folder")
            self.btn_calibrate_roi.setEnabled(True)
            self._check_ready()

    def _clear_videos(self):
        self.video_paths.clear()
        self.video_list.clear()
        self.video_count_label.setText("Selected: 0 videos")
        self.video_count_label.setStyleSheet("color: #64748b;")
        self.all_results.clear()
        # The ROI and the per-video adjustments/managers are keyed by list
        # index, so they must not survive a clear: a new batch would otherwise
        # silently inherit the previous batch's calibration.
        self.base_roi_manager = None
        self.per_video_adjustments = {}
        self.per_video_roi_managers = {}
        self.roi_manager = ROIManager()
        self.roi_status_label.setText("Status: Not calibrated")
        self.roi_status_label.setStyleSheet("color: #dc2626;")
        self.btn_save_roi.setEnabled(False)
        self.btn_calibrate_roi.setEnabled(False)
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

    def _on_batch_row_clicked(self, row, column):
        sorted_results = sorted(self.all_results.items())
        if row < 0 or row >= len(sorted_results):
            return
        video_path, result = sorted_results[row]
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
            self.model_path_label.setStyleSheet("color: #059669;")
            self._log(f"Model loaded: {path}")
            self._check_ready()

    def _download_default_model(self):
        try:
            from ultralytics import YOLO
            self._log("Downloading default model yolov8n.pt...")
            YOLO("yolov8n.pt")
            self.model_path = "yolov8n.pt"
            self.model_path_label.setText("yolov8n.pt (default)")
            self.model_path_label.setStyleSheet("color: #059669;")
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
            self.model_path_label.setStyleSheet("color: #059669;")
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
                self.per_video_roi_managers = dialog.get_per_video_roi_managers()
                self.roi_manager = self.base_roi_manager
                cal_shape = self.base_roi_manager._calibration_frame_shape
                if cal_shape:
                    self.roi_status_label.setText(f"Status: Calibrated ({cal_shape[1]}x{cal_shape[0]})")
                else:
                    self.roi_status_label.setText("Status: Calibrated")
                self.roi_status_label.setStyleSheet("color: #059669;")
                self.btn_save_roi.setEnabled(True)
                self._log("ROI calibrated")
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
                self.per_video_roi_managers = {}
                self.roi_status_label.setText("Status: Loaded")
                self.roi_status_label.setStyleSheet("color: #059669;")
                self.btn_save_roi.setEnabled(True)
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
        time_range = None
        if self.chk_time_range.isChecked():
            start_sec = self.time_start_spin.value()
            end_sec = self.time_end_spin.value()
            if end_sec <= start_sec:
                QMessageBox.warning(self, "Warning", "End time must be greater than start time.")
                return
            time_range = (start_sec, end_sec)

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setValue(0)
        self.all_results.clear()
        self._log(f"Starting batch analysis of {len(self.video_paths)} videos...")

        # Use a previously-exported TensorRT engine if one sits next to the .pt.
        resolved_model = prefer_engine(self.model_path)
        if resolved_model != self.model_path:
            self._log(f"Using TensorRT engine: {os.path.basename(resolved_model)}")

        self.analysis_thread = AnalysisThread(
            self.video_paths, resolved_model, self.base_roi_manager,
            self.confidence_spin.value(), time_range=time_range,
            preview_interval=30,
            auto_scale_roi=self.chk_auto_scale_roi.isChecked(),
            per_video_adjustments=self.per_video_adjustments,
            per_video_roi_managers=self.per_video_roi_managers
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
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        qt_image = QImage(rgb_frame.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        label_size = self.preview_label.size()
        display_w = max(label_size.width(), 320)
        display_h = max(label_size.height(), 240)
        scaled = pixmap.scaled(QSize(display_w, display_h), Qt.KeepAspectRatio, Qt.SmoothTransformation)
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
        self.btn_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self._log(f"Analysis error: {error_msg}")
        QMessageBox.critical(self, "Analysis Error", f"An error occurred:\n{error_msg}")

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
            elif "%" in key:
                unit = "%"
            elif "Entries" in key:
                unit = "count"
            self.data_table.setItem(i, 2, QTableWidgetItem(unit))
        self.data_table.resizeColumnsToContents()

    def _update_batch_table(self):
        if not self.all_results:
            return
        headers = ['Video', 'Duration(s)', 'OE', 'OT(s)', 'CE', 'CT(s)', 'OE%', 'OT%',
                   'Total Distance(m)', 'Avg Speed(cm/s)']
        self.batch_table.setColumnCount(len(headers))
        self.batch_table.setHorizontalHeaderLabels(headers)
        self.batch_table.setRowCount(len(self.all_results))
        for i, (name, result) in enumerate(sorted(self.all_results.items())):
            m = result.metrics
            values = [result.video_name, f"{m.total_time:.1f}", str(m.open_arm_entries),
                     f"{m.open_arm_time:.1f}", str(m.closed_arm_entries),
                     f"{m.closed_arm_time:.1f}", f"{m.oe_percent:.1f}",
                     f"{m.ot_percent:.1f}", f"{m.total_distance / 1000:.2f}",
                     f"{m.avg_speed / 10:.2f}"]
            for j, val in enumerate(values):
                item = QTableWidgetItem(val)
                if j == 0:
                    item.setToolTip(result.video_path)
                self.batch_table.setItem(i, j, item)
        self.batch_table.resizeColumnsToContents()
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    # ========== Charts (OFT white-bg style) ==========
    def _get_zone_dicts(self):
        if not self.current_analyzer or not self.current_analyzer.roi:
            return None
        zones = []
        for z in self.current_analyzer.roi.zones:
            zd = {'x1': z.x1, 'y1': z.y1, 'x2': z.x2, 'y2': z.y2, 'color': z.color}
            if z.polygon:
                zd['polygon'] = z.polygon
            zones.append(zd)
        return zones

    def _draw_trajectory(self):
        if not self.current_analyzer or not self.current_analyzer.tracks:
            return
        positions = self.current_analyzer.get_positions()
        zones = self._get_zone_dicts()
        draw_trajectory(self.canvas_trajectory, positions, zones=zones,
                        time_coloring=True, cmap=self.traj_cmap,
                        title='EPM Trajectory')

    def _draw_heatmap(self):
        if not self.current_analyzer or len(self.current_analyzer.tracks) < 10:
            return
        positions = self.current_analyzer.get_positions()
        zones = self._get_zone_dicts()
        draw_heatmap(self.canvas_heatmap, positions, zones=zones,
                     colormap=self.heat_cmap, title='EPM Heatmap',
                     mask_to_zones=True)

    def _draw_timeline(self):
        if not self.current_analyzer or not self.current_analyzer.tracks:
            return
        df = self.current_analyzer.get_zone_timeline()
        if len(df) == 0:
            return
        zone_colors = {'center': '#fbbf24', 'open_arm': '#34d399',
                       'closed_arm': '#f87171', 'unknown': '#64748b'}
        zone_labels = {'center': 'Center', 'open_arm': 'Open Arm',
                       'closed_arm': 'Closed Arm', 'unknown': 'Unknown'}
        draw_zone_timeline(
            self.canvas_timeline,
            df['time'].tolist(), df['zone'].tolist(),
            speed_arr=(df['speed'] / 10).tolist(),
            zone_colors=zone_colors, zone_labels=zone_labels,
            title='EPM Zone Timeline')

    # ========== Export ==========
    def _export_batch_excel(self):
        if not self.all_results:
            QMessageBox.warning(self, "Warning", "No data to export")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Batch Excel", default_filename("EPM_Batch"),
            "Excel Files (*.xlsx)")
        if not path:
            return
        summaries = []
        trajectories = {}
        for name, result in sorted(self.all_results.items()):
            row = {'Video': result.video_name, 'Video Path': result.video_path}
            row.update(result.metrics.to_dict())
            summaries.append(row)
            traj_df = result.analyzer.get_zone_timeline()
            trajectories[result.video_name] = traj_df
        try:
            export_batch_excel(path, summaries, per_video_trajectories=trajectories)
            self._log(f"Batch Excel exported: {path}")
            QMessageBox.information(self, "Success", f"Exported {len(self.all_results)} videos")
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
            self, "Export Single Video Excel", default_filename(f"EPM_{video_name}"),
            "Excel Files (*.xlsx)")
        if not path:
            return
        try:
            traj_df = self.current_analyzer.get_zone_timeline()
            stats_df = traj_df.describe() if not traj_df.empty else None
            export_excel(path,
                         summary_rows=[self.current_metrics.to_dict()],
                         trajectory_df=traj_df,
                         stats_df=stats_df)
            self._log(f"Single Excel exported: {path}")
            QMessageBox.information(self, "Success", "Data exported!")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {str(e)}")

    def _save_figures(self):
        path = QFileDialog.getExistingDirectory(self, "Select save directory")
        if not path:
            return
        canvases = {
            'trajectory': self.canvas_trajectory,
            'heatmap': self.canvas_heatmap,
            'timeline': self.canvas_timeline,
        }
        try:
            saved = export_charts(path, canvases, fmt='pdf', dpi=300)
            self._log(f"Charts saved: {len(saved)} files to {path}")
            QMessageBox.information(self, "Success", f"Saved {len(saved)} charts")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Save failed: {str(e)}")
