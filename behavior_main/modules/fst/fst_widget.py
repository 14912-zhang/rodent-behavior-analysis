#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FST Module - Main Widget (Forced Swim Test, PyQt5).

Runs the MouseScope ``ForcedSwimTracker`` pipeline: background subtraction +
optical-flow motion score -> active/immobile/uncertain states. Mirrors the TST
widget layout (videos -> ROIs -> params -> control -> export -> log; preview +
tabs on the right).

All scoring thresholds / processing params live in the **Preview tab** (one
tuning place): background method + grey threshold, morphology, min/max area,
motion-score thresholds (auto or manual), smoothing, min episode durations.
"""

import os
import sys
import cv2
import numpy as np
from datetime import datetime
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QFileDialog, QMessageBox, QProgressBar,
    QTabWidget, QTableWidget, QTableWidgetItem, QGroupBox,
    QCheckBox, QDoubleSpinBox, QTextEdit, QSplitter, QComboBox, QSlider,
    QHeaderView, QSizePolicy, QScrollArea
)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

from .worker import FSTAnalysisThread
from .dialogs import FSTRoiDialog
from .models import FSTVideoResult
from .roi_manager import FSTRoiManager
from .analyzer import FSTAnalyzer
from .forced_swim import draw_forced_swim_results

sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", ".."))
from widgets.plot_canvas import PlotCanvas
from widgets.image_label import ScaledImageLabel, show_frame_on_label
from export.excel_export import default_filename, export_batch_excel
import pandas as pd

# Preview starts well into the video so the optical-flow / bg pipeline has
# history before the shown frame.
_DEFAULT_PREVIEW_FRAME = 200
_PREVIEW_CACHE = 90   # frames cached before the slider position
_ACTIVITY_BIN_S = 60.0


class FSTWidget(QWidget):
    """Forced Swim Test analysis widget - multiple chamber ROIs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_paths = []
        self.roi_data_by_video = None  # {video_path: {'rois':[..]}}
        self.roi_managers_by_video = {}  # {video_path: FSTRoiManager}
        self.roi_manager = None  # manager for the currently viewed video
        self.analysis_thread = None
        self.all_results = {}
        self.current_result = None
        self._batch_roi_map = []  # (video_path, roi_id) per batch row
        # preview tab state
        self._prev_frames = []
        self._prev_frames_start = 0
        self._prev_frame_idx = 0
        self._prev_fps = 30.0
        self._prev_video_path = None
        self._prev_roi_manager = None
        self._prev_frame_count = 0
        self._setup_ui()

    # ------------------------------------------------------------------ UI

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)

        left_panel = QWidget()
        left_panel.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)

        back_btn = QPushButton("< Back to Launcher")
        back_btn.setStyleSheet("QPushButton { color: #db2777; border: none; font-size: 13px; }")
        back_btn.clicked.connect(self._go_back)
        left_layout.addWidget(back_btn)

        title = QLabel("Forced Swim Test")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #1e293b;")
        left_layout.addWidget(title)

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

        roi_group = QGroupBox("ROIs (Multiple Chambers)")
        roi_layout = QVBoxLayout(roi_group)
        self.btn_calibrate = QPushButton("Define Chambers (ROIs)")
        self.btn_calibrate.setEnabled(False)
        self.btn_calibrate.setStyleSheet(
            "QPushButton { background-color: #db2777; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #be185d; }")
        self.btn_calibrate.clicked.connect(self._calibrate_rois)
        roi_layout.addWidget(self.btn_calibrate)
        self.roi_status_label = QLabel("Status: Not configured")
        self.roi_status_label.setStyleSheet("color: #64748b;")
        self.roi_status_label.setWordWrap(True)
        roi_layout.addWidget(self.roi_status_label)
        left_layout.addWidget(roi_group)

        param_group = QGroupBox("Time Range")
        param_layout = QGridLayout(param_group)
        self.chk_time_range = QCheckBox("Time Range")
        self.chk_time_range.toggled.connect(self._toggle_time_range)
        param_layout.addWidget(self.chk_time_range, 0, 0)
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
        param_layout.addLayout(time_row, 0, 1)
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

        self.preview_label = ScaledImageLabel("Preview")
        self.preview_label.setMinimumSize(320, 200)
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet(
            "background-color: #f1f5f9; border-radius: 8px; color: #64748b;")
        self.preview_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        right_layout.addWidget(self.preview_label, 1)

        self.tabs = QTabWidget()

        # ---- Preview tab (frame scrub + parameter tuning) ----
        prev_tab = QWidget()
        prev_tab_outer = QVBoxLayout(prev_tab)
        prev_tab_outer.setContentsMargins(0, 0, 0, 0)
        prev_scroll = QScrollArea()
        prev_scroll.setWidgetResizable(True)
        prev_content = QWidget()
        prev_layout = QVBoxLayout(prev_content)
        prev_layout.setContentsMargins(6, 6, 6, 6)
        row_video = QHBoxLayout()
        row_video.addWidget(QLabel("Video:"))
        self.prev_video_combo = QComboBox()
        self.prev_video_combo.currentIndexChanged.connect(self._on_prev_video_changed)
        row_video.addWidget(self.prev_video_combo, 1)
        prev_layout.addLayout(row_video)
        row_frame = QHBoxLayout()
        row_frame.addWidget(QLabel("Frame:"))
        self.prev_frame_slider = QSlider(Qt.Horizontal)
        self.prev_frame_slider.setEnabled(False)
        self.prev_frame_slider.valueChanged.connect(self._on_prev_frame_changed)
        row_frame.addWidget(self.prev_frame_slider, 1)
        self.prev_frame_label = QLabel("0")
        self.prev_frame_label.setMinimumWidth(60)
        self.prev_frame_label.setAlignment(Qt.AlignRight)
        row_frame.addWidget(self.prev_frame_label)
        prev_layout.addLayout(row_frame)

        # thresholds
        row_auto = QHBoxLayout()
        self.auto_threshold_chk = QCheckBox("Auto-estimate immobility threshold")
        self.auto_threshold_chk.setChecked(True)
        self.auto_threshold_chk.toggled.connect(self._render_fst_preview)
        row_auto.addWidget(self.auto_threshold_chk)
        row_auto.addStretch()
        prev_layout.addLayout(row_auto)
        row_low = QHBoxLayout()
        row_low.addWidget(QLabel("Immobility threshold:"))
        self.immobility_threshold_spin = QDoubleSpinBox()
        self.immobility_threshold_spin.setRange(0.0, 5.0)
        self.immobility_threshold_spin.setDecimals(4)
        self.immobility_threshold_spin.setValue(0.08)
        self.immobility_threshold_spin.valueChanged.connect(self._render_fst_preview)
        row_low.addWidget(self.immobility_threshold_spin, 1)
        row_low.addWidget(QLabel("Active (high):"))
        self.immobility_high_spin = QDoubleSpinBox()
        self.immobility_high_spin.setRange(0.0, 5.0)
        self.immobility_high_spin.setDecimals(4)
        self.immobility_high_spin.setValue(0.108)
        self.immobility_high_spin.valueChanged.connect(self._render_fst_preview)
        row_low.addWidget(self.immobility_high_spin, 1)
        prev_layout.addLayout(row_low)
        row_sens = QHBoxLayout()
        row_sens.addWidget(QLabel("Sensitivity (-3..3):"))
        self.sensitivity_spin = QDoubleSpinBox()
        self.sensitivity_spin.setRange(-3.0, 3.0)
        self.sensitivity_spin.setDecimals(1)
        self.sensitivity_spin.setValue(0.0)
        self.sensitivity_spin.valueChanged.connect(self._render_fst_preview)
        row_sens.addWidget(self.sensitivity_spin, 1)
        prev_layout.addLayout(row_sens)

        # temporal parameters
        row_smooth = QHBoxLayout()
        row_smooth.addWidget(QLabel("Smoothing (s):"))
        self.smoothing_spin = QDoubleSpinBox()
        self.smoothing_spin.setRange(0.0, 10.0)
        self.smoothing_spin.setDecimals(2)
        self.smoothing_spin.setValue(0.5)
        self.smoothing_spin.valueChanged.connect(self._render_fst_preview)
        row_smooth.addWidget(self.smoothing_spin)
        row_smooth.addWidget(QLabel("Min immobile (s):"))
        self.min_immobility_spin = QDoubleSpinBox()
        self.min_immobility_spin.setRange(0.0, 3600.0)
        self.min_immobility_spin.setDecimals(2)
        self.min_immobility_spin.setValue(1.0)
        self.min_immobility_spin.valueChanged.connect(self._render_fst_preview)
        row_smooth.addWidget(self.min_immobility_spin)
        row_smooth.addStretch()
        prev_layout.addLayout(row_smooth)
        row_smooth2 = QHBoxLayout()
        row_smooth2.addWidget(QLabel("Min active (s):"))
        self.min_active_spin = QDoubleSpinBox()
        self.min_active_spin.setRange(0.0, 3600.0)
        self.min_active_spin.setDecimals(2)
        self.min_active_spin.setValue(0.3)
        self.min_active_spin.valueChanged.connect(self._render_fst_preview)
        row_smooth2.addWidget(self.min_active_spin)
        row_smooth2.addWidget(QLabel("Gap merge (s):"))
        self.gap_merge_spin = QDoubleSpinBox()
        self.gap_merge_spin.setRange(0.0, 60.0)
        self.gap_merge_spin.setDecimals(2)
        self.gap_merge_spin.setValue(0.5)
        self.gap_merge_spin.valueChanged.connect(self._render_fst_preview)
        row_smooth2.addWidget(self.gap_merge_spin)
        row_smooth2.addStretch()
        prev_layout.addLayout(row_smooth2)

        # processing parameters
        row_bg = QHBoxLayout()
        row_bg.addWidget(QLabel("BG method:"))
        self.bg_method_combo = QComboBox()
        self.bg_method_combo.addItems(["threshold", "static", "MOG2", "KNN"])
        self.bg_method_combo.currentTextChanged.connect(self._render_fst_preview)
        row_bg.addWidget(self.bg_method_combo)
        row_bg.addWidget(QLabel("Grey:"))
        self.gray_threshold_spin = QDoubleSpinBox()
        self.gray_threshold_spin.setRange(0, 255)
        self.gray_threshold_spin.setDecimals(0)
        self.gray_threshold_spin.setValue(127)
        self.gray_threshold_spin.valueChanged.connect(self._render_fst_preview)
        row_bg.addWidget(self.gray_threshold_spin, 1)
        prev_layout.addLayout(row_bg)
        row_morph = QHBoxLayout()
        row_morph.addWidget(QLabel("Erode:"))
        self.erosion_spin = QDoubleSpinBox()
        self.erosion_spin.setRange(0, 20)
        self.erosion_spin.setDecimals(0)
        self.erosion_spin.setValue(1)
        self.erosion_spin.valueChanged.connect(self._render_fst_preview)
        row_morph.addWidget(self.erosion_spin)
        row_morph.addWidget(QLabel("Dilate:"))
        self.dilation_spin = QDoubleSpinBox()
        self.dilation_spin.setRange(0, 20)
        self.dilation_spin.setDecimals(0)
        self.dilation_spin.setValue(2)
        self.dilation_spin.valueChanged.connect(self._render_fst_preview)
        row_morph.addWidget(self.dilation_spin)
        row_morph.addWidget(QLabel("Min area:"))
        self.min_area_spin = QDoubleSpinBox()
        self.min_area_spin.setRange(1, 50000)
        self.min_area_spin.setDecimals(0)
        self.min_area_spin.setValue(80)
        self.min_area_spin.valueChanged.connect(self._render_fst_preview)
        row_morph.addWidget(self.min_area_spin)
        row_morph.addStretch()
        prev_layout.addLayout(row_morph)

        self.prev_preview_label = ScaledImageLabel("Add videos to preview FST scoring.")
        self.prev_preview_label.setMinimumSize(320, 200)
        self.prev_preview_label.setAlignment(Qt.AlignCenter)
        self.prev_preview_label.setStyleSheet(
            "background-color: #f1f5f9; border-radius: 8px; color: #64748b;")
        self.prev_preview_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        prev_layout.addWidget(self.prev_preview_label, 1)
        self.prev_status_label = QLabel("")
        self.prev_status_label.setStyleSheet("color: #64748b; font-size: 11px;")
        self.prev_status_label.setWordWrap(True)
        prev_layout.addWidget(self.prev_status_label)
        prev_scroll.setWidget(prev_content)
        prev_tab_outer.addWidget(prev_scroll)
        self.tabs.addTab(prev_tab, "Preview")

        # ---- Timeline tab ----
        timeline_widget = QWidget()
        tl_layout = QVBoxLayout(timeline_widget)
        tl_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_timeline = PlotCanvas()
        self.tl_toolbar = NavigationToolbar(self.tab_timeline, self)
        tl_layout.addWidget(self.tl_toolbar)
        tl_layout.addWidget(self.tab_timeline)
        self.tabs.addTab(timeline_widget, "Timeline")

        # ---- Ethogram / activity tab ----
        etho_widget = QWidget()
        etho_layout = QVBoxLayout(etho_widget)
        etho_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_ethogram = PlotCanvas()
        self.etho_toolbar = NavigationToolbar(self.tab_ethogram, self)
        etho_layout.addWidget(self.etho_toolbar)
        etho_layout.addWidget(self.tab_ethogram)
        etho_note = QLabel(f"Per-ROI activity curve: immobility % in {int(_ACTIVITY_BIN_S)} s bins "
                           "(from the scored states; red=active, green=immobile).")
        etho_note.setStyleSheet("color: #64748b; font-size: 10px;")
        etho_note.setWordWrap(True)
        etho_layout.addWidget(etho_note)
        self.tabs.addTab(etho_widget, "Ethogram")

        # ---- Data + Batch tabs ----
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

    # -------------------------------------------------------------- params

    def _current_params(self):
        """Scoring / processing parameters (single source = Preview tab)."""
        return {
            "auto_threshold": self.auto_threshold_chk.isChecked(),
            "immobility_threshold": (None if self.auto_threshold_chk.isChecked()
                                     else float(self.immobility_threshold_spin.value())),
            "immobility_high_threshold": (None if self.auto_threshold_chk.isChecked()
                                          else float(self.immobility_high_spin.value())),
            "threshold_sensitivity": float(self.sensitivity_spin.value()),
            "smoothing_window_s": float(self.smoothing_spin.value()),
            "min_immobility_duration_s": float(self.min_immobility_spin.value()),
            "min_active_duration_s": float(self.min_active_spin.value()),
            "gap_merge_s": float(self.gap_merge_spin.value()),
            "bg_method": self.bg_method_combo.currentText().lower(),
            "gray_threshold": int(self.gray_threshold_spin.value()),
            "erosion_iter": int(self.erosion_spin.value()),
            "dilation_iter": int(self.dilation_spin.value()),
            "min_area": int(self.min_area_spin.value()),
        }

    # ------------------------------------------------------- preview tab

    def _refresh_prev_videos(self):
        """Rebuild the preview video selector after the video list changes."""
        self.prev_video_combo.blockSignals(True)
        self.prev_video_combo.clear()
        for path in self.video_paths:
            self.prev_video_combo.addItem(os.path.basename(path), path)
        self.prev_video_combo.blockSignals(False)
        if not self.video_paths:
            self._prev_frames = []
            self._prev_video_path = None
            self._prev_roi_manager = None
            self._prev_frame_count = 0
            self.prev_preview_label.setText("Add videos to preview FST scoring.")
            self.prev_status_label.setText("")
            self.prev_frame_slider.blockSignals(True)
            self.prev_frame_slider.setMaximum(0)
            self.prev_frame_slider.setValue(0)
            self.prev_frame_slider.setEnabled(False)
            self.prev_frame_slider.blockSignals(False)
            self.prev_frame_label.setText("0")
            return
        if self._prev_video_path in self.video_paths:
            self.prev_video_combo.setCurrentIndex(self.video_paths.index(self._prev_video_path))
        self._prev_video_path = self.prev_video_combo.currentData()
        self._prev_roi_manager = self.roi_managers_by_video.get(self._prev_video_path)
        self._load_prev_frames(self._prev_video_path, _DEFAULT_PREVIEW_FRAME)
        self._render_fst_preview()

    def _on_prev_video_changed(self, index):
        path = self.prev_video_combo.itemData(index) if index >= 0 else None
        if not path:
            return
        self._prev_video_path = path
        self._prev_roi_manager = self.roi_managers_by_video.get(path)
        self._load_prev_frames(path, _DEFAULT_PREVIEW_FRAME)
        self._render_fst_preview()

    def _on_prev_frame_changed(self, value):
        self.prev_frame_label.setText(str(value))
        if not self._prev_video_path:
            return
        self._load_prev_frames(self._prev_video_path, value)
        self._render_fst_preview()

    def _load_prev_frames(self, video_path, frame_idx=0):
        """Cache up to ``_PREVIEW_CACHE`` frames ending at ``frame_idx``."""
        self._prev_frames = []
        if not video_path or not os.path.isfile(video_path):
            return
        cap = cv2.VideoCapture(video_path)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._prev_frame_count = max(total, 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            self._prev_fps = fps if fps > 0 else 30.0
            frame_idx = max(0, min(int(frame_idx), max(self._prev_frame_count - 1, 0)))
            start = max(frame_idx - (_PREVIEW_CACHE - 1), 0)
            if start > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            frames = []
            for _ in range(frame_idx - start + 1):
                ret, f = cap.read()
                if not ret:
                    break
                frames.append(f)
        finally:
            cap.release()
        self._prev_frames = frames
        self._prev_frames_start = start
        self._prev_frame_idx = frame_idx
        self.prev_frame_slider.blockSignals(True)
        self.prev_frame_slider.setMaximum(max(self._prev_frame_count - 1, 0))
        self.prev_frame_slider.setValue(frame_idx)
        self.prev_frame_slider.setEnabled(self._prev_frame_count > 1)
        self.prev_frame_slider.blockSignals(False)
        self.prev_frame_label.setText(str(frame_idx))

    def _render_fst_preview(self):
        """Run the tracker over the cached frames with the current params and
        draw the scored overlay (via ``draw_forced_swim_results``)."""
        frames = self._prev_frames
        if not frames:
            return
        roi_mgr = self._prev_roi_manager
        params = self._current_params()
        display = frames[-1].copy()
        status_parts = []
        if roi_mgr is not None and roi_mgr.rois and len(frames) >= 2:
            tmp = FSTAnalyzer(roi_mgr.rois, fps=self._prev_fps, params=params)
            trackers = results = None
            for i, fr in enumerate(frames):
                trackers, results = tmp.update(
                    fr,
                    float(self._prev_frames_start + i) / self._prev_fps,
                    self._prev_frames_start + i,
                    record=False,
                )
            display = draw_forced_swim_results(
                frames[-1], [(trackers[rid], results[rid]) for rid in results])
            for rid in results:
                r = results[rid]
                text = f"{r.get('roi_name', f'ROI {rid}')}: {r.get('state', 'uncertain')}"
                if r.get('motion_score') is not None:
                    text += f" score={float(r['motion_score']):.3f}"
                status_parts.append(text)
        else:
            status_parts.append("Define chambers to preview per-chamber scoring.")
        if len(frames) < _PREVIEW_CACHE:
            status_parts.append(
                "Move the Frame slider forward - scoring needs frame history.")
        self.prev_status_label.setText("   |   ".join(status_parts))
        show_frame_on_label(self.prev_preview_label, display)

    # ------------------------------------------------------------- videos / roi

    def _add_videos(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Videos", "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*.*)")
        if paths:
            for p in paths:
                if p not in self.video_paths:
                    self.video_paths.append(p)
            self.video_count_label.setText(f"{len(self.video_paths)} videos")
            self.video_count_label.setStyleSheet("color: #db2777;")
            self.btn_calibrate.setEnabled(True)
            self._log(f"Added {len(paths)} videos")
            self._refresh_prev_videos()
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
            self.video_count_label.setStyleSheet("color: #db2777;")
            self.btn_calibrate.setEnabled(True)
            self._log(f"Added {count} videos from folder")
            self._refresh_prev_videos()
            self._check_ready()

    def _clear_videos(self):
        self.video_paths.clear()
        self.roi_data_by_video = None
        self.roi_managers_by_video = {}
        self.roi_manager = None
        self.all_results.clear()
        self.video_count_label.setText("0 videos")
        self.video_count_label.setStyleSheet("color: #64748b;")
        self.btn_calibrate.setEnabled(False)
        self.roi_status_label.setText("Status: Not configured")
        self.roi_status_label.setStyleSheet("color: #64748b;")
        self._refresh_prev_videos()
        self._check_ready()

    def _calibrate_rois(self):
        if not self.video_paths:
            return
        dialog = FSTRoiDialog(self.video_paths, self)
        if dialog.exec_() == FSTRoiDialog.Accepted:
            roi_data_by_video = dialog.get_roi_data()
            if roi_data_by_video:
                self.roi_data_by_video = roi_data_by_video
                self.roi_managers_by_video = {
                    p: FSTRoiManager.from_dict(d)
                    for p, d in roi_data_by_video.items()
                }
                self.roi_manager = next(iter(self.roi_managers_by_video.values()), None)
                configured = sum(1 for d in roi_data_by_video.values() if d.get('rois'))
                total = len(roi_data_by_video)
                total_rois = sum(len(d.get('rois', [])) for d in roi_data_by_video.values())
                self.roi_status_label.setText(
                    f"Status: {configured}/{total} videos configured\n"
                    f"Total chambers: {total_rois}")
                self.roi_status_label.setStyleSheet("color: #be185d;")
                self._log(f"ROIs configured for {configured}/{total} videos "
                          f"({total_rois} chambers)")
                self._prev_roi_manager = self.roi_managers_by_video.get(self._prev_video_path)
                self._render_fst_preview()
            self._check_ready()

    def _check_ready(self):
        ready = (len(self.video_paths) > 0 and self.roi_data_by_video)
        self.btn_start.setEnabled(bool(ready))

    # -------------------------------------------------------------- analysis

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

        if self.roi_managers_by_video:
            self.roi_data_by_video = {
                path: mgr.to_dict()
                for path, mgr in self.roi_managers_by_video.items()
            }

        params = self._current_params()
        self.analysis_thread = FSTAnalysisThread(
            self.video_paths, self.roi_data_by_video,
            params,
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
        show_frame_on_label(self.preview_label, frame)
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
        self.tabs.setCurrentIndex(self.tabs.indexOf(self.batch_table))
        if self.all_results:
            first = list(self.all_results.values())[0]
            self.current_result = first
            self._show_result(first)

    def _on_error(self, msg):
        self.btn_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self._log(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)

    # --------------------------------------------------------------- results

    def _show_result(self, result: FSTVideoResult):
        self.roi_manager = self.roi_managers_by_video.get(
            result.video_path, self.roi_manager)
        self._draw_timeline(result)
        self._draw_activity(result)
        self._update_data_table(result)

    def _draw_timeline(self, result: FSTVideoResult, canvas=None):
        """Per-ROI scatter of the per-frame scored states."""
        if canvas is None:
            canvas = self.tab_timeline
        canvas.figure.clear()
        ax = canvas.figure.add_subplot(111)
        ax.set_facecolor('white')
        if result.frame_data:
            roi_ids = sorted({fd.roi_id for fd in result.frame_data})
            roi_y = {rid: i + 1 for i, rid in enumerate(roi_ids)}
            times = [fd.time_sec for fd in result.frame_data]
            y_vals = [roi_y[fd.roi_id] for fd in result.frame_data]
            colors = [
                '#e53e3e' if fd.is_active else ('#38a169' if fd.is_immobile else '#94a3b8')
                for fd in result.frame_data]
            ax.scatter(times, y_vals, c=colors, s=2, alpha=0.7)
            ax.set_yticks(list(roi_y.values()))
            ax.set_yticklabels([f"ROI {rid}" for rid in roi_ids], fontsize=8)
            ax.set_xlabel('Time (s)')
            ax.set_title('FST State Timeline '
                         '(red=Active, green=Immobile, gray=Uncertain)', fontsize=11)
            ax.set_ylim(0, len(roi_ids) + 1)
        else:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
        canvas.draw()

    def _draw_activity(self, result: FSTVideoResult, canvas=None):
        """Per-ROI immobility % per time bin (activity curve)."""
        if canvas is None:
            canvas = self.tab_ethogram
        canvas.figure.clear()
        ax = canvas.figure.add_subplot(111)
        ax.set_facecolor('white')
        roi_ids = sorted({fd.roi_id for fd in result.frame_data})
        if not roi_ids or not result.frame_data:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            canvas.draw()
            return
        for i, rid in enumerate(roi_ids):
            rows = [fd for fd in result.frame_data if fd.roi_id == rid]
            rows.sort(key=lambda fd: fd.time_sec)
            bins: dict = {}
            for fd in rows:
                idx = int(fd.time_sec // _ACTIVITY_BIN_S)
                b = bins.setdefault(idx, {"total": 0, "immobile": 0})
                b["total"] += 1
                if fd.is_immobile:
                    b["immobile"] += 1
            ts = sorted(bins)
            x = [(t + 0.5) * _ACTIVITY_BIN_S for t in ts]
            y = [bins[t]["immobile"] / max(bins[t]["total"], 1) * 100.0 for t in ts]
            ax.plot(x, y, marker='o', markersize=3, linewidth=1.5,
                    label=f"ROI {rid}")
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Immobility (%)')
        ax.set_title(f'FST Activity Curve ({int(_ACTIVITY_BIN_S)} s bins)', fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        canvas.draw()

    def _update_data_table(self, result: FSTVideoResult):
        if not result.frame_data:
            return
        headers = ['Frame', 'Time(s)', 'ROI', 'State', 'Active', 'Immobile',
                   'Detected', 'Motion Score', 'Speed(px/s)', 'Flow P90']
        self.data_table.setColumnCount(len(headers))
        self.data_table.setHorizontalHeaderLabels(headers)
        max_rows = min(len(result.frame_data), 5000)
        self.data_table.setRowCount(max_rows)
        for i in range(max_rows):
            fd = result.frame_data[i]
            vals = [
                str(fd.frame), f"{fd.time_sec:.2f}", str(fd.roi_id), fd.state,
                "Yes" if fd.is_active else "No", "Yes" if fd.is_immobile else "No",
                "Yes" if fd.detected else "No",
                f"{fd.motion_score:.4f}" if fd.motion_score is not None else "-",
                f"{fd.speed_cm_s:.2f}", f"{fd.flow_p90_cm_s:.2f}",
            ]
            for j, v in enumerate(vals):
                self.data_table.setItem(i, j, QTableWidgetItem(v))
        self.data_table.resizeColumnsToContents()

    def _on_batch_row_clicked(self, row, column):
        if row < 0 or row >= len(self._batch_roi_map):
            return
        video_path, _roi_id = self._batch_roi_map[row]
        result = self.all_results.get(video_path)
        if result:
            self.current_result = result
            self._show_result(result)
            self._log(f"Viewing: {result.video_name}")

    def _update_batch_table(self):
        if not self.all_results:
            return
        headers = ['Video', 'ROI', 'Duration(s)', 'Detected%', 'Active(s)',
                   'Active%', 'Immobility(s)', 'Immobility%', 'Immob. Bouts',
                   'Longest Bout(s)', 'Latency(s)', 'Mean Score', 'Thr Low']
        rows = []
        for path, result in sorted(self.all_results.items()):
            for m in result.roi_metrics:
                lat = f"{m.latency_to_immobility_s:.1f}" \
                    if m.latency_to_immobility_s is not None else "-"
                mean = f"{m.mean_motion_score:.3f}" \
                    if m.mean_motion_score is not None else "-"
                vals = [result.video_name, f"ROI {m.roi_id}",
                        f"{m.total_time_s:.1f}", f"{m.detected_rate_percent:.1f}",
                        f"{m.active_time_s:.1f}", f"{m.active_percent:.1f}",
                        f"{m.immobility_time_s:.1f}", f"{m.immobility_percent:.1f}",
                        str(m.immobility_bouts), f"{m.longest_immobility_bout_s:.1f}",
                        lat, mean, f"{m.immobility_threshold:.4f}"]
                rows.append((path, m.roi_id, vals))
        self._batch_roi_map = [(p, rid) for p, rid, _ in rows]
        self.batch_table.setColumnCount(len(headers))
        self.batch_table.setHorizontalHeaderLabels(headers)
        self.batch_table.setRowCount(len(rows))
        for i, (_p, _rid, vals) in enumerate(rows):
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if j == 0:
                    item.setToolTip(_p)
                self.batch_table.setItem(i, j, item)
        self.batch_table.resizeColumnsToContents()
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)

    # ---------------------------------------------------------------- export

    def _export_excel(self):
        if not self.all_results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Batch Excel", default_filename("FST_Batch", "xlsx"),
            "Excel Files (*.xlsx)")
        if not path:
            return
        if not path.endswith('.xlsx'):
            path += '.xlsx'
        try:
            summaries = []
            trajectories = {}
            for vp, result in self.all_results.items():
                for m in result.roi_metrics:
                    summaries.append({'Video': result.video_name, **m.to_dict()})
                log_rows = [fd.to_log_dict() for fd in result.frame_data]
                trajectories[result.video_name] = pd.DataFrame(log_rows)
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
        saved_roi_manager = self.roi_manager
        try:
            tl_canvas = PlotCanvas()
            eth_canvas = PlotCanvas()
            used_names = set()
            for video_path, result in self.all_results.items():
                base = os.path.splitext(result.video_name)[0]
                name = base
                n = 1
                while name in used_names:
                    name = f"{base}_{n}"
                    n += 1
                used_names.add(name)

                self.roi_manager = self.roi_managers_by_video.get(
                    video_path, saved_roi_manager)

                self._draw_timeline(result, canvas=tl_canvas)
                tl_canvas.save(os.path.join(folder, f"{name}_timeline.pdf"), dpi=300)
                self._draw_activity(result, canvas=eth_canvas)
                eth_canvas.save(os.path.join(folder, f"{name}_activity.pdf"), dpi=300)
            self._log(f"Charts exported for {len(self.all_results)} videos to {folder}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")
        finally:
            self.roi_manager = saved_roi_manager
