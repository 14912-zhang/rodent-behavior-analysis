#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NOR Module - Main Widget (Multi-Object, PyQt5)"""

import os
import sys
import cv2
import numpy as np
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
DEFAULT_NOR_MODEL = os.path.join(SCRIPT_DIR, "..", "..", "..", "NOR", "model", "best.pt")

from .worker import NORAnalysisThread
from .dialogs import NORZoneDialog
from .models import NORVideoResult
from .roi_manager import NORZoneManager, ZONE_HEX

sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", ".."))
from widgets.plot_canvas import PlotCanvas, draw_heatmap
from widgets.model_utils import prefer_engine
from widgets.engine_export import add_export_button
from export.excel_export import default_filename, export_excel, export_batch_excel
from export.chart_export import export_charts
import pandas as pd


class NORWidget(QWidget):
    """Novel Object Recognition analysis widget - multi-object support."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_paths = []
        self.zone_data_by_video = None  # {video_path: {'zones': [...]}}
        self.zone_managers_by_video = {}  # {video_path: NORZoneManager}
        self.zone_manager = None  # manager for the currently viewed video (drawing)
        self.model_path = None
        self.analysis_thread = None
        self.all_results = {}
        self.current_result = None
        self._setup_ui()
        self._load_default_model()

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)

        left_panel = QWidget()
        left_panel.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)

        back_btn = QPushButton("< Back to Launcher")
        back_btn.setStyleSheet("QPushButton { color: #0284c7; border: none; font-size: 13px; }")
        back_btn.clicked.connect(self._go_back)
        left_layout.addWidget(back_btn)

        title = QLabel("Novel Object Recognition")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #1e293b;")
        left_layout.addWidget(title)

        model_group = QGroupBox("Model (YOLO Pose)")
        model_layout = QHBoxLayout(model_group)
        self.model_label = QLabel("No model")
        self.model_label.setStyleSheet("color: #64748b;")
        model_layout.addWidget(self.model_label, 1)
        btn_model = QPushButton("Select")
        btn_model.clicked.connect(self._select_model)
        model_layout.addWidget(btn_model)
        add_export_button(self, model_layout)
        left_layout.addWidget(model_group)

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

        zone_group = QGroupBox("Object Zones (Multi-Object)")
        zone_layout = QVBoxLayout(zone_group)
        self.btn_calibrate = QPushButton("Define Object Zones")
        self.btn_calibrate.setEnabled(False)
        self.btn_calibrate.setStyleSheet(
            "QPushButton { background-color: #0284c7; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #0369a1; }")
        self.btn_calibrate.clicked.connect(self._calibrate_zones)
        zone_layout.addWidget(self.btn_calibrate)
        self.zone_status_label = QLabel("Status: Not configured")
        self.zone_status_label.setStyleSheet("color: #64748b;")
        self.zone_status_label.setWordWrap(True)
        zone_layout.addWidget(self.zone_status_label)
        left_layout.addWidget(zone_group)

        param_group = QGroupBox("Parameters")
        param_layout = QGridLayout(param_group)
        param_layout.addWidget(QLabel("Confidence:"), 0, 0)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.0)
        self.conf_spin.setValue(0.08)
        self.conf_spin.setSingleStep(0.02)
        self.conf_spin.setDecimals(2)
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
        left_layout.addWidget(export_group)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        self.log_text.setStyleSheet("font-size: 11px; color: #64748b;")
        left_layout.addWidget(self.log_text)
        left_layout.addStretch()

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.preview_label = QLabel("Preview")
        self.preview_label.setMinimumSize(640, 400)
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

        timeline_widget = QWidget()
        tl_layout = QVBoxLayout(timeline_widget)
        tl_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_timeline = PlotCanvas()
        self.tl_toolbar = NavigationToolbar(self.tab_timeline, self)
        tl_layout.addWidget(self.tl_toolbar)
        tl_layout.addWidget(self.tab_timeline)
        self.tabs.addTab(timeline_widget, "Timeline")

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
        if os.path.isfile(DEFAULT_NOR_MODEL):
            self.model_path = DEFAULT_NOR_MODEL
            self.model_label.setText(os.path.basename(DEFAULT_NOR_MODEL))
            self.model_label.setStyleSheet("color: #059669;")
            self._check_ready()

    def _select_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Pose Model", "", "Model Files (*.pt *.onnx);;All Files (*.*)")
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
        self.zone_data_by_video = None
        self.zone_managers_by_video = {}
        self.zone_manager = None
        self.all_results.clear()
        self.video_count_label.setText("0 videos")
        self.video_count_label.setStyleSheet("color: #64748b;")
        self.btn_calibrate.setEnabled(False)
        self.zone_status_label.setText("Status: Not configured")
        self.zone_status_label.setStyleSheet("color: #64748b;")
        self._check_ready()

    def _calibrate_zones(self):
        if not self.video_paths:
            return
        dialog = NORZoneDialog(self.video_paths, self)
        if dialog.exec_() == NORZoneDialog.Accepted:
            zone_data_by_video = dialog.get_zone_data()
            if zone_data_by_video:
                self.zone_data_by_video = zone_data_by_video
                self.zone_managers_by_video = {
                    p: NORZoneManager.from_dict(d)
                    for p, d in zone_data_by_video.items()
                }
                self.zone_manager = next(iter(self.zone_managers_by_video.values()), None)
                configured = sum(1 for d in zone_data_by_video.values() if d.get('zones'))
                total = len(zone_data_by_video)
                names = []
                for mgr in self.zone_managers_by_video.values():
                    for z in mgr.zones:
                        if z.name not in names:
                            names.append(z.name)
                self.zone_status_label.setText(
                    f"Status: {configured}/{total} videos configured\n"
                    f"Objects: {', '.join(names) if names else 'none'}")
                self.zone_status_label.setStyleSheet("color: #059669;")
                self._log(f"Object zones configured for {configured}/{total} videos")
            self._check_ready()

    def _check_ready(self):
        ready = (self.model_path and len(self.video_paths) > 0 and self.zone_data_by_video)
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
        self.btn_pause.setText("Pause")
        self.progress_bar.setValue(0)
        self.all_results.clear()
        self._log(f"Starting analysis of {len(self.video_paths)} videos...")

        resolved_model = prefer_engine(self.model_path)
        if resolved_model != self.model_path:
            self._log(f"Using TensorRT engine: {os.path.basename(resolved_model)}")
        self.analysis_thread = NORAnalysisThread(
            self.video_paths, resolved_model, self.zone_data_by_video,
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

    def _stop_analysis(self):
        if self.analysis_thread:
            self.analysis_thread.stop()
            self.analysis_thread.wait()
        self.btn_stop.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_start.setEnabled(True)
        self._log("Analysis stopped")

    def _toggle_pause(self):
        if not self.analysis_thread:
            return
        if self.btn_pause.text() == "Pause":
            self.analysis_thread.pause()
            self.btn_pause.setText("Resume")
            self._log("Paused")
        else:
            self.analysis_thread.resume()
            self.btn_pause.setText("Pause")
            self._log("Resumed")

    def _on_progress(self, progress, video_name):
        self.progress_bar.setValue(progress)
        self.current_video_label.setText(f"Current: {video_name}")

    def _on_preview(self, frame, video_name, frame_id):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        label_size = self.preview_label.size()
        scaled = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(scaled)
        self.current_video_label.setText(f"Current: {video_name} | Frame {frame_id}")

    def _on_video_done(self, result, video_path):
        self.all_results[video_path] = result
        self._update_batch_table()

    def _on_all_done(self):
        self.btn_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self.btn_export_excel.setEnabled(True)
        self.btn_export_charts.setEnabled(True)
        self.current_video_label.setText("All completed")
        self._log(f"All done! {len(self.all_results)} videos processed")
        self.tabs.setCurrentIndex(3)
        if self.all_results:
            first = list(self.all_results.values())[0]
            self.current_result = first
            self._show_result(first)

    def _on_error(self, msg):
        self.btn_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self._log(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)

    def _show_result(self, result: NORVideoResult):
        # switch to this video's own zone manager before drawing
        self.zone_manager = self.zone_managers_by_video.get(
            result.video_path, self.zone_manager)
        self._draw_trajectory(result)
        self._draw_timeline(result)
        self._draw_heatmap(result)
        self._update_data_table(result)

    def _get_zone_color_map(self):
        if not self.zone_manager:
            return {}
        return {z.name: z.color_hex for z in self.zone_manager.zones}

    def _get_zone_type_map(self):
        if not self.zone_manager:
            return {}
        return {z.name: z.obj_type for z in self.zone_manager.zones}

    def _draw_trajectory(self, result: NORVideoResult, canvas=None):
        import matplotlib.pyplot as plt
        if canvas is None:
            canvas = self.tab_trajectory
        canvas.figure.clear()
        ax = canvas.figure.add_subplot(111)
        ax.set_facecolor('white')
        if result.positions:
            xs = [p[0] for p in result.positions]
            ys = [p[1] for p in result.positions]
            color_map = self._get_zone_color_map()
            for i in range(1, len(xs)):
                zone_name = result.frame_data[i].zone if i < len(result.frame_data) else "none"
                c = color_map.get(zone_name, '#94a3b8')
                ax.plot(xs[i-1:i+1], ys[i-1:i+1], color=c, linewidth=0.8, alpha=0.7)
            ax.scatter([xs[0]], [ys[0]], color='green', s=80, zorder=5,
                       edgecolors='white', linewidth=1.5, label='Start')
            ax.scatter([xs[-1]], [ys[-1]], color='blue', s=80, marker='s', zorder=5,
                       edgecolors='white', linewidth=1.5, label='End')
            if self.zone_manager:
                from matplotlib.patches import Rectangle as MplRect
                for zone in self.zone_manager.zones:
                    label = f"{zone.name} ({zone.obj_type[0].upper()})"
                    if zone.shape == "rect":
                        patch = MplRect((zone.cx, zone.cy), zone.width, zone.height,
                                        fill=False, edgecolor=zone.color_hex,
                                        linewidth=2, linestyle='--')
                        ax.add_patch(patch)
                        ax.text(zone.cx + zone.width // 2, zone.cy - 10, label,
                                ha='center', color=zone.color_hex, fontsize=8)
                    else:
                        patch = plt.Circle((zone.cx, zone.cy), zone.radius, fill=False,
                                           edgecolor=zone.color_hex, linewidth=2, linestyle='--')
                        ax.add_patch(patch)
                        ax.text(zone.cx, zone.cy - zone.radius - 10, label,
                                ha='center', color=zone.color_hex, fontsize=8)
            ax.invert_yaxis()
            ax.set_aspect('equal')
            ax.legend(loc='upper right', fontsize=8)
            ax.set_title('Nose Trajectory (Multi-Object)', fontsize=11)
        else:
            ax.text(0.5, 0.5, 'No trajectory data', ha='center', va='center')
        ax.axis('off')
        canvas.draw()

    def _draw_timeline(self, result: NORVideoResult, canvas=None):
        if canvas is None:
            canvas = self.tab_timeline
        canvas.figure.clear()
        ax = canvas.figure.add_subplot(111)
        ax.set_facecolor('white')
        if result.frame_data:
            zones = self.zone_manager.zones if self.zone_manager else []
            zone_names = [z.name for z in zones]
            zone_y = {name: i + 1 for i, name in enumerate(zone_names)}
            color_map = self._get_zone_color_map()

            times = [fd.time_sec for fd in result.frame_data]
            y_vals = [zone_y.get(fd.zone, 0) for fd in result.frame_data]
            colors = [color_map.get(fd.zone, '#cbd5e1') for fd in result.frame_data]

            ax.scatter(times, y_vals, c=colors, s=2, alpha=0.6)
            yticks = [0] + list(range(1, len(zone_names) + 1))
            ylabels = ['None'] + zone_names
            ax.set_yticks(yticks)
            ax.set_yticklabels(ylabels, fontsize=8)
            ax.set_xlabel('Time (s)')
            ax.set_title('Zone Timeline (Multi-Object)', fontsize=11)
            ax.set_ylim(-0.5, len(zone_names) + 1.5)
        else:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
        canvas.draw()

    def _draw_heatmap(self, result: NORVideoResult, canvas=None):
        if canvas is None:
            canvas = self.tab_heatmap
        zones = []
        if self.zone_manager:
            for z in self.zone_manager.zones:
                if z.shape == "rect":
                    zones.append({'x1': z.cx, 'y1': z.cy,
                                  'x2': z.cx + z.width, 'y2': z.cy + z.height})
                else:
                    zones.append({'circle': (z.cx, z.cy, z.radius)})
        # Full-extent heatmap (masking to the small object boxes would hide the
        # nose-trajectory density); object zones are outlined on top.
        draw_heatmap(canvas, result.positions, zones=zones,
                     colormap='viridis', sigma=5, title='NOR Heatmap',
                     mask_to_zones=False)

    def _update_data_table(self, result: NORVideoResult):
        if not result.frame_data:
            return
        headers = ['Frame', 'Time(s)', 'Nose X', 'Nose Y', 'Confidence', 'Zone']
        self.data_table.setColumnCount(len(headers))
        self.data_table.setHorizontalHeaderLabels(headers)
        max_rows = min(len(result.frame_data), 2000)
        self.data_table.setRowCount(max_rows)
        for i in range(max_rows):
            fd = result.frame_data[i]
            vals = [str(fd.frame), f"{fd.time_sec:.2f}",
                    f"{fd.nose_x:.1f}", f"{fd.nose_y:.1f}",
                    f"{fd.confidence:.2f}", fd.zone]
            for j, v in enumerate(vals):
                self.data_table.setItem(i, j, QTableWidgetItem(v))
        self.data_table.resizeColumnsToContents()

    def _on_batch_row_clicked(self, row, column):
        sorted_results = sorted(self.all_results.items())
        if row < 0 or row >= len(sorted_results):
            return
        video_path, result = sorted_results[row]
        self.current_result = result
        self._show_result(result)
        self._log(f"Viewing: {result.video_name}")

    def _update_batch_table(self):
        if not self.all_results:
            return
        # union of zone names across all videos (per-video zones may differ)
        zone_names = []
        for mgr in self.zone_managers_by_video.values():
            for z in mgr.zones:
                if z.name not in zone_names:
                    zone_names.append(z.name)

        headers = ['Video', 'Duration(s)', 'Exploration(s)', 'DI', 'Novel%']
        for zn in zone_names:
            headers.append(f'{zn}(s)')
            headers.append(f'{zn} Entries')

        self.batch_table.setColumnCount(len(headers))
        self.batch_table.setHorizontalHeaderLabels(headers)
        self.batch_table.setRowCount(len(self.all_results))

        for i, (path, result) in enumerate(sorted(self.all_results.items())):
            m = result.metrics
            vals = [result.video_name, f"{m.total_time:.1f}",
                    f"{m.total_exploration_sec:.1f}",
                    f"{m.discrimination_index:.3f}", f"{m.preference_ratio:.1f}"]
            for zn in zone_names:
                vals.append(f"{m.per_object_time.get(zn, 0):.1f}")
                vals.append(str(m.per_object_entries.get(zn, 0)))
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
            self, "Export Batch Excel", default_filename("NOR_Batch", "xlsx"),
            "Excel Files (*.xlsx)")
        if not path:
            return
        if not path.endswith('.xlsx'):
            path += '.xlsx'
        try:
            summaries = []
            trajectories = {}
            for vp, result in self.all_results.items():
                summaries.append({'Video': result.video_name, **result.metrics.to_dict()})
                rows = [{'Frame': fd.frame, 'Time(s)': fd.time_sec,
                         'Nose X': fd.nose_x, 'Nose Y': fd.nose_y,
                         'Confidence': fd.confidence, 'Zone': fd.zone}
                        for fd in result.frame_data]
                trajectories[result.video_name] = pd.DataFrame(rows)
            export_batch_excel(path, summaries, per_video_trajectories=trajectories)
            self._log(f"Batch Excel exported: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")

    def _export_charts(self):
        if not self.all_results:
            QMessageBox.warning(self, "Warning", "No results to export. Run analysis first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Chart Export Folder")
        if not folder:
            return
        # Export every video's charts, not just the currently-displayed one.
        # Each result is drawn onto reusable off-screen canvases so the live UI
        # is not disturbed. NOR zones are per-video, so switch the zone manager
        # for each video (mirroring _show_result) and restore it afterwards.
        saved_zone_manager = self.zone_manager
        try:
            traj_canvas = PlotCanvas()
            tl_canvas = PlotCanvas()
            heat_canvas = PlotCanvas()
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

                self.zone_manager = self.zone_managers_by_video.get(
                    video_path, saved_zone_manager)

                self._draw_trajectory(result, canvas=traj_canvas)
                traj_path = os.path.join(folder, f"{name}_trajectory.pdf")
                traj_canvas.save(traj_path, dpi=300)
                saved.append(traj_path)

                self._draw_timeline(result, canvas=tl_canvas)
                tl_path = os.path.join(folder, f"{name}_timeline.pdf")
                tl_canvas.save(tl_path, dpi=300)
                saved.append(tl_path)

                self._draw_heatmap(result, canvas=heat_canvas)
                heat_path = os.path.join(folder, f"{name}_heatmap.pdf")
                heat_canvas.save(heat_path, dpi=300)
                saved.append(heat_path)
            self._log(f"Charts exported: {len(saved)} files for "
                      f"{len(self.all_results)} videos to {folder}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")
        finally:
            self.zone_manager = saved_zone_manager
