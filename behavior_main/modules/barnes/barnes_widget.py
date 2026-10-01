#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Barnes Maze Module - Main Widget (PyQt5) - Full Feature Migration"""

import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QFileDialog, QMessageBox, QProgressBar,
    QTabWidget, QTableWidget, QTableWidgetItem, QGroupBox,
    QCheckBox, QDoubleSpinBox, QTextEdit, QSplitter,
    QHeaderView, QSizePolicy, QScrollArea
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BARNES_MODEL = os.path.join(SCRIPT_DIR, "..", "..", "..", "barnes_maze", "model", "best.pt")

from .worker import BarnesAnalysisThread
from .dialogs import BarnesRoiDialog
from .models import BarnesVideoResult

sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", ".."))
from widgets.plot_canvas import PlotCanvas, draw_heatmap
from widgets.model_utils import prefer_engine
from widgets.engine_export import add_export_button
from export.excel_export import default_filename
from export.chart_export import export_charts
import pandas as pd


class BarnesWidget(QWidget):
    """Barnes Maze analysis widget - full feature set."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_paths = []
        self.roi_data = None  # roi for the currently viewed video (drawing/exports)
        self.roi_data_by_video = None  # {video_path: roi_dict}
        self.model_path = None
        self.analysis_thread = None
        self.all_results = {}
        self.current_result = None
        self._is_paused = False
        self._setup_ui()
        self._load_default_model()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)

        left_panel = QWidget()
        left_panel.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(8)

        back_btn = QPushButton("< Back to Launcher")
        back_btn.setStyleSheet("QPushButton { color: #0284c7; border: none; font-size: 13px; }")
        back_btn.clicked.connect(self._go_back)
        left_layout.addWidget(back_btn)

        title = QLabel("Barnes Maze")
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

        # Videos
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
        self.video_count_label = QLabel("0 videos")
        self.video_count_label.setStyleSheet("color: #64748b;")
        video_layout.addWidget(self.video_count_label)
        left_layout.addWidget(video_group)

        # ROI
        roi_group = QGroupBox("ROI Calibration")
        roi_layout = QVBoxLayout(roi_group)
        self.btn_calibrate = QPushButton("Calibrate ROI (Circle)")
        self.btn_calibrate.setEnabled(False)
        self.btn_calibrate.setStyleSheet(
            "QPushButton { background-color: #0284c7; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #0369a1; }")
        self.btn_calibrate.clicked.connect(self._calibrate_roi)
        roi_layout.addWidget(self.btn_calibrate)
        self.roi_status_label = QLabel("Status: Not calibrated")
        self.roi_status_label.setStyleSheet("color: #64748b;")
        roi_layout.addWidget(self.roi_status_label)
        left_layout.addWidget(roi_group)

        # Parameters
        param_group = QGroupBox("Parameters")
        param_layout = QGridLayout(param_group)
        param_layout.addWidget(QLabel("Confidence:"), 0, 0)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 1.0)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setSingleStep(0.05)
        param_layout.addWidget(self.conf_spin, 0, 1)
        self.chk_time_range = QCheckBox("Time Range")
        self.chk_time_range.toggled.connect(self._toggle_time_range)
        param_layout.addWidget(self.chk_time_range, 1, 0)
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
        param_layout.addLayout(time_row, 1, 1)
        left_layout.addWidget(param_group)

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

        # Export Options
        export_group = QGroupBox("Export Options")
        export_layout = QVBoxLayout(export_group)
        self.chk_export_traj_video = QCheckBox("Trajectory Video")
        self.chk_export_traj_img = QCheckBox("Trajectory Image (on frame)")
        self.chk_export_white_traj = QCheckBox("White-bg Trajectory")
        self.chk_export_excel = QCheckBox("Excel Report")
        self.chk_export_traj_video.setChecked(True)
        self.chk_export_traj_img.setChecked(True)
        self.chk_export_white_traj.setChecked(False)
        self.chk_export_excel.setChecked(True)
        export_layout.addWidget(self.chk_export_traj_video)
        export_layout.addWidget(self.chk_export_traj_img)
        export_layout.addWidget(self.chk_export_white_traj)
        export_layout.addWidget(self.chk_export_excel)
        self.chk_export_heatmap = QCheckBox("Heatmap (PDF)")
        self.chk_export_heatmap.setChecked(False)
        export_layout.addWidget(self.chk_export_heatmap)
        exp_btn_row = QHBoxLayout()
        self.btn_export_now = QPushButton("Export Results")
        self.btn_export_now.setEnabled(False)
        self.btn_export_now.clicked.connect(self._export_results)
        exp_btn_row.addWidget(self.btn_export_now)
        self.btn_batch_export = QPushButton("Batch Export")
        self.btn_batch_export.setEnabled(False)
        self.btn_batch_export.clicked.connect(self._batch_export)
        exp_btn_row.addWidget(self.btn_batch_export)
        export_layout.addLayout(exp_btn_row)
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

        traj_widget = QWidget()
        traj_layout = QVBoxLayout(traj_widget)
        traj_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_trajectory = PlotCanvas()
        self.traj_toolbar = NavigationToolbar(self.tab_trajectory, self)
        traj_layout.addWidget(self.traj_toolbar)
        traj_layout.addWidget(self.tab_trajectory)
        self.tabs.addTab(traj_widget, "Trajectory")

        speed_widget = QWidget()
        speed_layout = QVBoxLayout(speed_widget)
        speed_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_speed = PlotCanvas()
        self.speed_toolbar = NavigationToolbar(self.tab_speed, self)
        speed_layout.addWidget(self.speed_toolbar)
        speed_layout.addWidget(self.tab_speed)
        self.tabs.addTab(speed_widget, "Speed")

        heat_widget = QWidget()
        heat_layout = QVBoxLayout(heat_widget)
        heat_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_heatmap = PlotCanvas()
        self.heat_toolbar = NavigationToolbar(self.tab_heatmap, self)
        heat_layout.addWidget(self.heat_toolbar)
        heat_layout.addWidget(self.tab_heatmap)
        self.tabs.addTab(heat_widget, "Heatmap")

        self.data_table = QTableWidget()
        self.tabs.addTab(self.data_table, "Data")

        self.batch_table = QTableWidget()
        self.batch_table.cellClicked.connect(self._on_batch_row_clicked)
        self.tabs.addTab(self.batch_table, "Batch")

        right_layout.addWidget(self.tabs, 1)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_panel)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([400, 800])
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
        if os.path.isfile(DEFAULT_BARNES_MODEL):
            self.model_path = DEFAULT_BARNES_MODEL
            self.model_label.setText(os.path.basename(DEFAULT_BARNES_MODEL))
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
            self.video_count_label.setText(f"{len(self.video_paths)} videos")
            self.video_count_label.setStyleSheet("color: #059669;")
            self.btn_calibrate.setEnabled(True)
            self._log(f"Added {len(paths)} videos")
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
            self.video_count_label.setText(f"{len(self.video_paths)} videos")
            self.video_count_label.setStyleSheet("color: #059669;")
            self.btn_calibrate.setEnabled(True)
            self._log(f"Added {count} videos from folder")
            self._check_ready()

    def _clear_videos(self):
        self.video_paths.clear()
        self.roi_data = None
        self.roi_data_by_video = None
        self.all_results.clear()
        self.video_count_label.setText("0 videos")
        self.video_count_label.setStyleSheet("color: #64748b;")
        self.btn_calibrate.setEnabled(False)
        self.roi_status_label.setText("Status: Not calibrated")
        self.roi_status_label.setStyleSheet("color: #64748b;")
        self._check_ready()

    def _calibrate_roi(self):
        if not self.video_paths:
            return
        dialog = BarnesRoiDialog(self.video_paths, self)
        if dialog.exec_() == BarnesRoiDialog.Accepted:
            self.roi_data_by_video = dialog.get_video_rois()
            if self.roi_data_by_video:
                self.roi_data = next(iter(self.roi_data_by_video.values()), None)
                configured = sum(1 for v in self.roi_data_by_video.values() if v)
                total = len(self.roi_data_by_video)
                self.roi_status_label.setText(
                    f"Status: {configured}/{total} videos calibrated")
                self.roi_status_label.setStyleSheet("color: #059669;")
                self._log(f"ROI calibrated for {configured}/{total} videos")
            self._check_ready()

    def _check_ready(self):
        ready = (self.model_path and len(self.video_paths) > 0 and self.roi_data_by_video)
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

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_pause.setEnabled(True)
        self._is_paused = False
        self.btn_pause.setText("Pause")
        self.progress_bar.setValue(0)
        self.all_results.clear()
        self._log(f"Starting analysis of {len(self.video_paths)} videos...")

        resolved_model = prefer_engine(self.model_path)
        if resolved_model != self.model_path:
            self._log(f"Using TensorRT engine: {os.path.basename(resolved_model)}")
        self.analysis_thread = BarnesAnalysisThread(
            self.video_paths, resolved_model, self.roi_data_by_video,
            confidence=self.conf_spin.value(),
            time_range=time_range,
            preview_interval=30,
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

    def _on_all_done(self):
        self.btn_stop.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_start.setEnabled(True)
        self.btn_export_now.setEnabled(True)
        self.btn_batch_export.setEnabled(True)
        self.current_video_label.setText("All completed")
        self._log(f"All done! {len(self.all_results)} videos processed")
        self.tabs.setCurrentIndex(3)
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
        self.current_result = result
        self._show_result(result)
        self._log(f"Viewing: {result.video_name}")

    def _roi_for(self, result: BarnesVideoResult):
        """Return the roi dict configured for this video (per-video independent)."""
        if self.roi_data_by_video:
            return self.roi_data_by_video.get(result.video_path, self.roi_data)
        return self.roi_data

    def _show_result(self, result: BarnesVideoResult):
        self.current_result = result
        # switch to this video's own roi before drawing
        self.roi_data = self._roi_for(result)
        self._draw_trajectory(result)
        self._draw_speed(result)
        self._draw_heatmap(result)
        self._update_data_table(result)

    def _draw_trajectory(self, result: BarnesVideoResult):
        self.tab_trajectory.figure.clear()
        ax = self.tab_trajectory.figure.add_subplot(111)
        ax.set_facecolor('white')
        if result.positions:
            xs = [p[0] for p in result.positions]
            ys = [p[1] for p in result.positions]
            ax.plot(xs, ys, color='#e53e3e', linewidth=0.8, alpha=0.8)
            ax.scatter([xs[0]], [ys[0]], color='green', s=80, zorder=5,
                       edgecolors='white', linewidth=1.5, label='Start')
            ax.scatter([xs[-1]], [ys[-1]], color='blue', s=80, marker='s', zorder=5,
                       edgecolors='white', linewidth=1.5, label='End')
            if self.roi_data and self.roi_data.get('circle_center'):
                cx, cy = self.roi_data['circle_center']
                r = self.roi_data.get('circle_radius', 100)
                circle = plt.Circle((cx, cy), r, fill=False, edgecolor='black', linewidth=1.5)
                ax.add_patch(circle)
            ax.invert_yaxis()
            ax.set_aspect('equal')
            ax.legend(loc='upper right', fontsize=8)
            ax.set_title('Trajectory', fontsize=11)
        else:
            ax.text(0.5, 0.5, 'No trajectory data', ha='center', va='center')
        ax.axis('off')
        self.tab_trajectory.draw()

    def _draw_speed(self, result: BarnesVideoResult):
        self.tab_speed.figure.clear()
        ax = self.tab_speed.figure.add_subplot(111)
        ax.set_facecolor('white')
        velocities = [fd.velocity_cm_s for fd in result.frame_data if fd.velocity_cm_s > 0]
        if velocities:
            ax.hist(velocities, bins=30, color='#38bdf8', edgecolor='white', alpha=0.8)
            ax.set_xlabel('Velocity (cm/s)')
            ax.set_ylabel('Frequency')
            ax.set_title('Velocity Distribution', fontsize=11)
        else:
            ax.text(0.5, 0.5, 'No velocity data', ha='center', va='center')
        self.tab_speed.draw()

    def _draw_heatmap(self, result: BarnesVideoResult, canvas=None):
        if canvas is None:
            canvas = self.tab_heatmap
        roi_data = self._roi_for(result)
        zones = []
        if roi_data and roi_data.get('circle_center'):
            cx, cy = roi_data['circle_center']
            r = roi_data.get('circle_radius', 100)
            zones = [{'circle': (cx, cy, r)}]
        # Shared drawer; mask to the circular arena so only the ROI is colored.
        draw_heatmap(canvas, result.positions, zones=zones,
                     colormap='viridis', sigma=5, title='Barnes Heatmap',
                     mask_to_zones=True)

    def _update_data_table(self, result: BarnesVideoResult):
        if not result.frame_data:
            return
        headers = ['Frame', 'Time(s)', 'X(px)', 'Y(px)', 'X(cm)', 'Y(cm)',
                   'Dist(cm)', 'Vel(cm/s)', 'Total(cm)', 'Conf']
        self.data_table.setColumnCount(len(headers))
        self.data_table.setHorizontalHeaderLabels(headers)
        max_rows = min(len(result.frame_data), 2000)
        self.data_table.setRowCount(max_rows)
        for i in range(max_rows):
            fd = result.frame_data[i]
            vals = [str(fd.frame), f"{fd.time_sec:.2f}",
                    f"{fd.x_px:.1f}", f"{fd.y_px:.1f}",
                    f"{fd.x_cm:.2f}", f"{fd.y_cm:.2f}",
                    f"{fd.distance_cm:.3f}", f"{fd.velocity_cm_s:.2f}",
                    f"{fd.total_distance_cm:.2f}", f"{fd.confidence:.2f}"]
            for j, v in enumerate(vals):
                self.data_table.setItem(i, j, QTableWidgetItem(v))
        self.data_table.resizeColumnsToContents()

    def _update_batch_table(self):
        if not self.all_results:
            return
        headers = ['Video', 'Duration(s)', 'Distance(cm)', 'Straight(cm)',
                   'Efficiency', 'Avg Vel(cm/s)', 'Max Vel(cm/s)', 'Area(cm2)']
        self.batch_table.setColumnCount(len(headers))
        self.batch_table.setHorizontalHeaderLabels(headers)
        self.batch_table.setRowCount(len(self.all_results))
        for i, (path, result) in enumerate(sorted(self.all_results.items())):
            m = result.metrics
            vals = [result.video_name, f"{m.total_time:.1f}",
                    f"{m.total_distance_cm:.1f}", f"{m.straight_distance_cm:.1f}",
                    f"{m.path_efficiency:.3f}", f"{m.avg_velocity_cm_s:.2f}",
                    f"{m.max_velocity_cm_s:.2f}", f"{m.activity_area_cm2:.1f}"]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if j == 0:
                    item.setToolTip(path)
                self.batch_table.setItem(i, j, item)
        self.batch_table.resizeColumnsToContents()
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    def _export_results(self):
        if not self.current_result:
            QMessageBox.warning(self, "Warning", "No results to export")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Export Folder")
        if not folder:
            return
        result = self.current_result
        name = os.path.splitext(result.video_name)[0]
        try:
            if self.chk_export_excel.isChecked():
                self._save_excel(os.path.join(folder, f"{name}_data.xlsx"), result)
            if self.chk_export_traj_img.isChecked():
                self._save_trajectory_image(os.path.join(folder, f"{name}_trajectory.pdf"), result)
            if self.chk_export_white_traj.isChecked():
                self._save_white_trajectory(os.path.join(folder, f"{name}_white_trajectory.pdf"), result)
            if self.chk_export_traj_video.isChecked():
                self._save_trajectory_video(os.path.join(folder, f"{name}_trajectory.mp4"), result)
            if self.chk_export_heatmap.isChecked():
                heat_canvas = PlotCanvas()
                self._draw_heatmap(result, canvas=heat_canvas)
                heat_canvas.save(os.path.join(folder, f"{name}_heatmap.pdf"), dpi=300)
            self._log(f"Results exported to: {folder}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")

    def _batch_export(self):
        if not self.all_results:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Batch Export Folder")
        if not folder:
            return
        import pandas as pd
        batch_dir = os.path.join(folder, f"barnes_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(batch_dir, exist_ok=True)
        summaries = []
        for vp, result in self.all_results.items():
            name = os.path.splitext(result.video_name)[0]
            try:
                if self.chk_export_excel.isChecked():
                    self._save_excel(os.path.join(batch_dir, f"{name}_data.xlsx"), result)
                if self.chk_export_traj_img.isChecked():
                    self._save_trajectory_image(os.path.join(batch_dir, f"{name}_trajectory.pdf"), result)
                if self.chk_export_white_traj.isChecked():
                    self._save_white_trajectory(os.path.join(batch_dir, f"{name}_white.pdf"), result)
                if self.chk_export_heatmap.isChecked():
                    heat_canvas = PlotCanvas()
                    self._draw_heatmap(result, canvas=heat_canvas)
                    heat_canvas.save(os.path.join(batch_dir, f"{name}_heatmap.pdf"), dpi=300)
                summaries.append({'Video': result.video_name, **result.metrics.to_dict()})
            except Exception as e:
                self._log(f"Error exporting {name}: {e}")
        if summaries:
            pd.DataFrame(summaries).to_excel(
                os.path.join(batch_dir, "summary.xlsx"), index=False)
        self._log(f"Batch export complete: {batch_dir}")
        QMessageBox.information(self, "Done", f"Batch export complete:\n{batch_dir}")

    def _save_excel(self, path, result: BarnesVideoResult):
        import pandas as pd
        m = result.metrics
        summary = pd.DataFrame([
            {'Metric': 'Total Distance (cm)', 'Value': round(m.total_distance_cm, 4)},
            {'Metric': 'Avg Velocity (cm/s)', 'Value': round(m.avg_velocity_cm_s, 4)},
            {'Metric': 'Straight Distance (cm)', 'Value': round(m.straight_distance_cm, 4)},
            {'Metric': 'Path Efficiency', 'Value': round(m.path_efficiency, 4)},
            {'Metric': 'Max Velocity (cm/s)', 'Value': round(m.max_velocity_cm_s, 4)},
            {'Metric': 'Activity Area (cm2)', 'Value': round(m.activity_area_cm2, 2)},
        ])
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            summary.to_excel(writer, sheet_name='Summary', index=False)
            rows = [{'Frame': fd.frame, 'Time(s)': fd.time_sec,
                     'X(px)': fd.x_px, 'Y(px)': fd.y_px,
                     'X(cm)': fd.x_cm, 'Y(cm)': fd.y_cm,
                     'Distance(cm)': fd.distance_cm,
                     'Velocity(cm/s)': fd.velocity_cm_s,
                     'Total(cm)': fd.total_distance_cm}
                    for fd in result.frame_data]
            pd.DataFrame(rows).to_excel(writer, sheet_name='Trajectory', index=False)

    def _save_trajectory_image(self, path, result: BarnesVideoResult):
        if not result.positions:
            return
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        cap = cv2.VideoCapture(result.video_path)
        ret, bg = cap.read()
        cap.release()
        if ret:
            bg_rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
            ax.imshow(bg_rgb)
        xs = [p[0] for p in result.positions]
        ys = [p[1] for p in result.positions]
        ax.plot(xs, ys, color='red', linewidth=1.0, alpha=0.8)
        ax.scatter([xs[0]], [ys[0]], color='green', s=80, zorder=5, label='Start')
        ax.scatter([xs[-1]], [ys[-1]], color='blue', s=80, marker='s', zorder=5, label='End')
        roi_data = self._roi_for(result)
        if roi_data and roi_data.get('circle_center'):
            cx, cy = roi_data['circle_center']
            r = roi_data.get('circle_radius', 100)
            circle = plt.Circle((cx, cy), r, fill=False, edgecolor='yellow', linewidth=2)
            ax.add_patch(circle)
        m = result.metrics
        ax.set_title(f"Dist: {m.total_distance_cm:.1f}cm | Avg Vel: {m.avg_velocity_cm_s:.1f}cm/s")
        self._add_scale_bar(ax, roi_data)
        ax.legend(loc='upper right')
        ax.set_aspect('equal')
        fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    def _save_white_trajectory(self, path, result: BarnesVideoResult):
        if not result.positions:
            return
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        roi_data = self._roi_for(result)
        if roi_data and roi_data.get('circle_center'):
            cx, cy = roi_data['circle_center']
            r = roi_data.get('circle_radius', 200)
            circle = plt.Circle((cx, cy), r, fill=False, edgecolor='gray', linewidth=1.5)
            ax.add_patch(circle)
        xs = [p[0] for p in result.positions]
        ys = [p[1] for p in result.positions]
        ax.plot(xs, ys, color='red', linewidth=1.5)
        ax.scatter([xs[0]], [ys[0]], color='green', s=100, zorder=5, label='START')
        ax.scatter([xs[-1]], [ys[-1]], color='blue', s=100, marker='s', zorder=5, label='END')
        m = result.metrics
        ax.set_title(f"Barnes Maze - {result.video_name}\n"
                     f"Distance: {m.total_distance_cm:.2f}cm | "
                     f"Avg Vel: {m.avg_velocity_cm_s:.2f}cm/s | "
                     f"Efficiency: {m.path_efficiency:.3f}", fontsize=10)
        self._add_scale_bar(ax, roi_data)
        ax.legend(loc='upper right')
        ax.set_aspect('equal')
        ax.invert_yaxis()
        fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    def _add_scale_bar(self, ax, roi_data=None):
        roi_data = roi_data if roi_data is not None else self.roi_data
        if not roi_data or roi_data.get('scale_cm_per_pixel', 0) <= 0:
            return
        scale = roi_data['scale_cm_per_pixel']
        bar_cm = 10
        bar_px = bar_cm / scale
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x_start = xlim[1] - bar_px - (xlim[1] - xlim[0]) * 0.05
        y_pos = ylim[1] - (ylim[1] - ylim[0]) * 0.05
        ax.plot([x_start, x_start + bar_px], [y_pos, y_pos], 'k-', linewidth=2)
        ax.plot([x_start, x_start], [y_pos - 5, y_pos + 5], 'k-', linewidth=2)
        ax.plot([x_start + bar_px, x_start + bar_px], [y_pos - 5, y_pos + 5], 'k-', linewidth=2)
        ax.text(x_start + bar_px / 2, y_pos - 15, f"{bar_cm} cm",
                ha='center', fontsize=9)

    def _save_trajectory_video(self, path, result: BarnesVideoResult):
        if not result.frame_data:
            return
        cap = cv2.VideoCapture(result.video_path)
        if not cap.isOpened():
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(path, fourcc, fps, (w, h))
        roi_data = self._roi_for(result)
        traj_idx = 0
        current_traj = []
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            while (traj_idx < len(result.frame_data) and
                   result.frame_data[traj_idx].frame <= frame_count):
                fd = result.frame_data[traj_idx]
                current_traj.append((int(fd.x_px), int(fd.y_px)))
                traj_idx += 1
            if len(current_traj) > 1:
                for i in range(1, len(current_traj)):
                    cv2.line(frame, current_traj[i-1], current_traj[i], (0, 0, 255), 2)
            if current_traj:
                cv2.circle(frame, current_traj[-1], 6, (255, 0, 0), -1)
            if roi_data and roi_data.get('circle_center'):
                cx, cy = roi_data['circle_center']
                r = roi_data.get('circle_radius', 100)
                cv2.circle(frame, (cx, cy), r, (0, 255, 0), 2)
            out.write(frame)
        cap.release()
        out.release()
        self._log(f"Trajectory video saved: {path}")
