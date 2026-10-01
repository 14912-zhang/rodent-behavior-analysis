#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TST Module - Main Widget (Tail Suspension Test, PyQt5).

Mirrors the NOR widget layout (model -> videos -> ROI calibration -> params ->
control -> export -> log; preview + tabs on the right). The TST-specific tabs
show the per-frame behavior state (struggling / immobile / swinging) rather
than zone-based occupancy.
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
    QHeaderView, QSizePolicy, QScrollArea, QDialog
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

from .worker import TSTAnalysisThread
from .dialogs import TSTRoiDialog
from .models import TSTVideoResult
from .roi_manager import TSTRoiManager, ROI_HEX
from .segmentation import build_tst_processors

sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", ".."))
from widgets.plot_canvas import PlotCanvas
from widgets.image_label import ScaledImageLabel, show_frame_on_label
from export.excel_export import default_filename, export_batch_excel
import pandas as pd

_STATE_COLORS = {
    "struggling": "#e53e3e",
    "immobile": "#38a169",
    "swing": "#ed8936",
}


class _SegPreviewDialog(QDialog):
    """Fullscreen popup for the segmentation preview (re-scales on resize).

    Mirrors the global gray-threshold slider of the Segment tab; the value is
    owned by the parent ``TSTWidget`` (``_global_gray_threshold``) and pushed
    back through ``_global_thr_cb`` when the user drags here.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Segmentation Preview")
        self.resize(980, 720)
        layout = QVBoxLayout(self)
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Global Gray Threshold:"))
        self._seg_global_slider = QSlider(Qt.Horizontal)
        self._seg_global_slider.setRange(0, 255)
        self._seg_global_label = QLabel("127")
        self._seg_global_label.setMinimumWidth(34)
        self._seg_global_label.setAlignment(Qt.AlignRight)
        self._seg_global_slider.valueChanged.connect(self._on_global_slider)
        top_row.addWidget(self._seg_global_slider, 1)
        top_row.addWidget(self._seg_global_label)
        layout.addLayout(top_row)
        self._seg_popup_label = ScaledImageLabel("No preview yet.")
        self._seg_popup_label.setAlignment(Qt.AlignCenter)
        self._seg_popup_label.setStyleSheet("background-color: #0f172a;")
        self._seg_popup_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout.addWidget(self._seg_popup_label, 1)
        self._seg_popup_status = QLabel("")
        self._seg_popup_status.setStyleSheet("color: #e2e8f0; font-size: 12px;")
        self._seg_popup_status.setWordWrap(True)
        layout.addWidget(self._seg_popup_status)
        self._on_resize_cb = None
        self._global_thr_cb = None

    def _on_global_slider(self, value):
        self._seg_global_label.setText(str(value))
        if self._global_thr_cb is not None:
            self._global_thr_cb(value)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._on_resize_cb is not None:
            self._on_resize_cb()


class TSTWidget(QWidget):
    """Tail Suspension Test analysis widget - multiple chamber ROIs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_paths = []
        self.roi_data_by_video = None  # {video_path: {'pixel_to_mm':.., 'rois':[..]}}
        self.roi_managers_by_video = {}  # {video_path: TSTRoiManager}
        self.roi_manager = None  # manager for the currently viewed video
        self.analysis_thread = None
        self.all_results = {}
        self.current_result = None
        self._batch_roi_map = []  # (video_path, roi_id) per batch row
        self._seg_frame = None  # cached frame of the preview video
        self._seg_video_path = None
        self._seg_roi_manager = None
        self._seg_frame_count = 0
        self._seg_roi_slider_map = []  # (roi, slider, value_label)
        self._seg_display = None  # last rendered preview image (BGR)
        self._seg_status_text = ""
        self._seg_preview_popup = None
        # Global gray-threshold fallback (tuned on the Segment tab + fullscreen
        # popup). Per-ROI values override it; unset ROIs follow this value.
        self._global_gray_threshold = 127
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
        back_btn.setStyleSheet("QPushButton { color: #0284c7; border: none; font-size: 13px; }")
        back_btn.clicked.connect(self._go_back)
        left_layout.addWidget(back_btn)

        title = QLabel("Tail Suspension Test")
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
        self.btn_calibrate = QPushButton("Define ROIs")
        self.btn_calibrate.setEnabled(False)
        self.btn_calibrate.setStyleSheet(
            "QPushButton { background-color: #0284c7; color: white; font-weight: bold; "
            "border-radius: 5px; padding: 8px; }"
            "QPushButton:hover { background-color: #0369a1; }")
        self.btn_calibrate.clicked.connect(self._calibrate_rois)
        roi_layout.addWidget(self.btn_calibrate)
        self.roi_status_label = QLabel("Status: Not configured")
        self.roi_status_label.setStyleSheet("color: #64748b;")
        self.roi_status_label.setWordWrap(True)
        roi_layout.addWidget(self.roi_status_label)
        left_layout.addWidget(roi_group)

        seg_group = QGroupBox("Segmentation (Background Subtraction)")
        seg_layout = QGridLayout(seg_group)
        seg_layout.addWidget(QLabel("Background:"), 0, 0)
        self.bg_type_combo = QComboBox()
        self.bg_type_combo.addItems(["Light", "Dark"])
        seg_layout.addWidget(self.bg_type_combo, 0, 1)
        self.erosion_kernel_spin = self._make_spin(seg_layout, "Erosion Kernel:", 1, 0, 1, 15, 3)
        self.erosion_iter_spin = self._make_spin(seg_layout, "Erosion Iter:", 1, 1, 0, 10, 2)
        self.dilation_kernel_spin = self._make_spin(seg_layout, "Dilation Kernel:", 2, 0, 1, 15, 5)
        self.dilation_iter_spin = self._make_spin(seg_layout, "Dilation Iter:", 2, 1, 0, 10, 3)
        self.min_area_spin = self._make_spin(seg_layout, "Min Area (px):", 3, 0, 10, 1000, 100)
        left_layout.addWidget(seg_group)

        # Live segmentation preview: re-render on every parameter change.
        # The gray threshold is tuned on the Segment tab / fullscreen popup
        # (global slider there; per-ROI sliders there too).
        self.bg_type_combo.currentIndexChanged.connect(self._render_seg_preview)
        for _spin in (self.erosion_kernel_spin,
                      self.erosion_iter_spin, self.dilation_kernel_spin,
                      self.dilation_iter_spin, self.min_area_spin):
            _spin.valueChanged.connect(self._render_seg_preview)

        thr_group = QGroupBox("Behavior Thresholds")
        thr_layout = QGridLayout(thr_group)
        self.flow_thr_hi_spin = self._make_spin(thr_layout, "Flow High (mm/s):", 0, 0, 0, 500, 50)
        self.flow_thr_lo_spin = self._make_spin(thr_layout, "Flow Low (mm/s):", 0, 1, 0, 500, 35)
        self.speed_std_thr_hi_spin = self._make_spin(thr_layout, "Speed-Std High:", 1, 0, 0, 500, 40)
        self.speed_std_thr_lo_spin = self._make_spin(thr_layout, "Speed-Std Low:", 1, 1, 0, 500, 20)
        # Minimum-duration thresholds (seconds): an episode must sustain at
        # least this long to count. 0 = disabled (no additional filtering).
        self.immobility_min_spin = self._make_spin(thr_layout, "Immobility Min (s):", 2, 0, 0, 3600, 0.0, step=0.5, decimals=2)
        self.struggling_min_spin = self._make_spin(thr_layout, "Struggling Min (s):", 2, 1, 0, 3600, 0.0, step=0.5, decimals=2)
        left_layout.addWidget(thr_group)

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

        seg_tab = QWidget()
        seg_tab_outer = QVBoxLayout(seg_tab)
        seg_tab_outer.setContentsMargins(0, 0, 0, 0)
        seg_scroll = QScrollArea()
        seg_scroll.setWidgetResizable(True)
        seg_content = QWidget()
        seg_tab_layout = QVBoxLayout(seg_content)
        seg_tab_layout.setContentsMargins(6, 6, 6, 6)
        seg_top = QHBoxLayout()
        seg_top.addWidget(QLabel("Video:"))
        self.seg_video_combo = QComboBox()
        self.seg_video_combo.currentIndexChanged.connect(self._on_seg_video_changed)
        seg_top.addWidget(self.seg_video_combo, 1)
        self.btn_seg_fullscreen = QPushButton("Fullscreen Preview")
        self.btn_seg_fullscreen.clicked.connect(self._open_seg_preview_popup)
        seg_top.addWidget(self.btn_seg_fullscreen)
        seg_tab_layout.addLayout(seg_top)
        seg_frame_row = QHBoxLayout()
        seg_frame_row.addWidget(QLabel("Frame:"))
        self.seg_frame_slider = QSlider(Qt.Horizontal)
        self.seg_frame_slider.setEnabled(False)
        self.seg_frame_slider.valueChanged.connect(self._on_seg_frame_changed)
        seg_frame_row.addWidget(self.seg_frame_slider, 1)
        self.seg_frame_label = QLabel("0")
        self.seg_frame_label.setMinimumWidth(60)
        self.seg_frame_label.setAlignment(Qt.AlignRight)
        seg_frame_row.addWidget(self.seg_frame_label)
        seg_tab_layout.addLayout(seg_frame_row)
        seg_global_row = QHBoxLayout()
        seg_global_row.addWidget(QLabel("Global Gray Threshold:"))
        self.seg_global_slider = QSlider(Qt.Horizontal)
        self.seg_global_slider.setRange(0, 255)
        self.seg_global_slider.setValue(self._global_gray_threshold)
        self.seg_global_slider.valueChanged.connect(self._on_global_threshold_changed)
        seg_global_row.addWidget(self.seg_global_slider, 1)
        self.seg_global_label = QLabel(str(self._global_gray_threshold))
        self.seg_global_label.setMinimumWidth(34)
        self.seg_global_label.setAlignment(Qt.AlignRight)
        seg_global_row.addWidget(self.seg_global_label)
        seg_tab_layout.addLayout(seg_global_row)
        roi_slider_group = QGroupBox("Per-ROI Gray Threshold")
        self.seg_roi_sliders_layout = QVBoxLayout(roi_slider_group)
        self.seg_roi_sliders_layout.setSpacing(2)
        seg_tab_layout.addWidget(roi_slider_group)
        self.seg_preview_label = ScaledImageLabel("Add videos to preview segmentation.")
        self.seg_preview_label.setMinimumSize(320, 200)
        self.seg_preview_label.setAlignment(Qt.AlignCenter)
        self.seg_preview_label.setStyleSheet(
            "background-color: #f1f5f9; border-radius: 8px; color: #64748b;")
        self.seg_preview_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        seg_tab_layout.addWidget(self.seg_preview_label, 1)
        self.seg_status_label = QLabel("")
        self.seg_status_label.setStyleSheet("color: #64748b; font-size: 11px;")
        self.seg_status_label.setWordWrap(True)
        seg_tab_layout.addWidget(self.seg_status_label)
        seg_scroll.setWidget(seg_content)
        seg_tab_outer.addWidget(seg_scroll)
        self.tabs.addTab(seg_tab, "Segment")

        timeline_widget = QWidget()
        tl_layout = QVBoxLayout(timeline_widget)
        tl_layout.setContentsMargins(0, 0, 0, 0)
        self.tab_timeline = PlotCanvas()
        self.tl_toolbar = NavigationToolbar(self.tab_timeline, self)
        tl_layout.addWidget(self.tl_toolbar)
        tl_layout.addWidget(self.tab_timeline)
        self.tabs.addTab(timeline_widget, "Timeline")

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

    @staticmethod
    def _make_spin(grid, label, row, col, low, high, default,
                   step: int = 1, decimals: int = 0) -> QDoubleSpinBox:
        grid.addWidget(QLabel(label), row, col * 2)
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setValue(default)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        grid.addWidget(spin, row, col * 2 + 1)
        return spin

    # ------------------------------------------------- segmentation preview

    def _current_seg_config(self):
        """Segmentation params from the UI (shared by analysis and the preview)."""
        return {
            "bg_type": "dark" if self.bg_type_combo.currentText() == "Dark" else "light",
            "gray_threshold": self._global_gray_threshold,
            "erosion_kernel": self.erosion_kernel_spin.value(),
            "erosion_iter": self.erosion_iter_spin.value(),
            "dilation_kernel": self.dilation_kernel_spin.value(),
            "dilation_iter": self.dilation_iter_spin.value(),
            "min_area": self.min_area_spin.value(),
        }

    def _refresh_seg_videos(self):
        """Rebuild the preview video selector after the video list changes."""
        self.seg_video_combo.blockSignals(True)
        self.seg_video_combo.clear()
        for path in self.video_paths:
            self.seg_video_combo.addItem(os.path.basename(path), path)
        self.seg_video_combo.blockSignals(False)
        if not self.video_paths:
            self._seg_frame = None
            self._seg_video_path = None
            self._seg_roi_manager = None
            self._seg_frame_count = 0
            self.seg_preview_label.setText("Add videos to preview segmentation.")
            self.seg_status_label.setText("")
            self.seg_frame_slider.blockSignals(True)
            self.seg_frame_slider.setMaximum(0)
            self.seg_frame_slider.setValue(0)
            self.seg_frame_slider.setEnabled(False)
            self.seg_frame_slider.blockSignals(False)
            self.seg_frame_label.setText("0")
            self._rebuild_seg_roi_sliders()
            return
        if self._seg_video_path in self.video_paths:
            self.seg_video_combo.setCurrentIndex(self.video_paths.index(self._seg_video_path))
        self._seg_video_path = self.seg_video_combo.currentData()
        self._seg_roi_manager = self.roi_managers_by_video.get(self._seg_video_path)
        self._load_seg_frame(self._seg_video_path, 0)
        self._rebuild_seg_roi_sliders()
        self._render_seg_preview()

    def _on_seg_video_changed(self, index):
        path = self.seg_video_combo.itemData(index) if index >= 0 else None
        if not path:
            return
        self._seg_video_path = path
        self._seg_roi_manager = self.roi_managers_by_video.get(path)
        self._load_seg_frame(path, 0)
        self._rebuild_seg_roi_sliders()
        self._render_seg_preview()

    def _on_seg_frame_changed(self, value):
        self.seg_frame_label.setText(str(value))
        if not self._seg_video_path:
            return
        self._load_seg_frame(self._seg_video_path, value)
        self._render_seg_preview()

    def _load_seg_frame(self, video_path, frame_idx=0):
        """Cache one frame (at ``frame_idx``) of ``video_path`` for previews."""
        self._seg_frame = None
        self._seg_roi_manager = self.roi_managers_by_video.get(video_path)
        if not video_path or not os.path.isfile(video_path):
            return
        cap = cv2.VideoCapture(video_path)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._seg_frame_count = max(total, 0)
            frame_idx = max(0, min(int(frame_idx), max(self._seg_frame_count - 1, 0)))
            if frame_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
        finally:
            cap.release()
        if ret:
            self._seg_frame = frame
        # keep the frame slider in sync (block signals to avoid a re-render loop)
        self.seg_frame_slider.blockSignals(True)
        self.seg_frame_slider.setMaximum(max(self._seg_frame_count - 1, 0))
        self.seg_frame_slider.setValue(frame_idx)
        self.seg_frame_slider.setEnabled(self._seg_frame_count > 1)
        self.seg_frame_slider.blockSignals(False)
        self.seg_frame_label.setText(str(frame_idx))

    def _rebuild_seg_roi_sliders(self):
        """Per-ROI gray-threshold sliders for the selected video (edits ROI config)."""
        while self.seg_roi_sliders_layout.count():
            item = self.seg_roi_sliders_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._seg_roi_slider_map = []
        roi_mgr = self._seg_roi_manager
        if roi_mgr is None or not roi_mgr.rois:
            hint = QLabel("Define ROIs to tune each chamber's threshold separately.")
            hint.setStyleSheet("color: #64748b; font-size: 11px;")
            self.seg_roi_sliders_layout.addWidget(hint)
            return
        global_thr = self._global_gray_threshold
        for roi in roi_mgr.rois:
            row = QHBoxLayout()
            name_lbl = QLabel(f"{roi.name}:")
            name_lbl.setMinimumWidth(70)
            row.addWidget(name_lbl)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 255)
            eff = int(roi.gray_threshold) if roi.gray_threshold is not None else global_thr
            slider.setValue(eff)
            value_lbl = QLabel(str(eff))
            value_lbl.setMinimumWidth(34)
            value_lbl.setAlignment(Qt.AlignRight)
            slider.valueChanged.connect(
                lambda v, r=roi, vl=value_lbl: self._on_roi_threshold_changed(r, v, vl))
            row.addWidget(slider, 1)
            row.addWidget(value_lbl)
            self.seg_roi_sliders_layout.addLayout(row)
            self._seg_roi_slider_map.append((roi, slider, value_lbl))
        note = QLabel("Per-ROI value overrides the global threshold; unset follows the global slider.")
        note.setStyleSheet("color: #64748b; font-size: 10px;")
        note.setWordWrap(True)
        self.seg_roi_sliders_layout.addWidget(note)

    def _on_roi_threshold_changed(self, roi, value, value_label):
        roi.gray_threshold = float(value)
        value_label.setText(str(value))
        self._render_seg_preview()

    def _on_global_threshold_changed(self, value):
        """Global gray threshold moved (Segment tab slider or popup slider).

        The single source of truth is ``self._global_gray_threshold``; sync the
        other slider + the unset-per-ROI slider displays, then re-render.
        """
        self._global_gray_threshold = int(value)
        self.seg_global_label.setText(str(self._global_gray_threshold))
        self.seg_global_slider.blockSignals(True)
        self.seg_global_slider.setValue(self._global_gray_threshold)
        self.seg_global_slider.blockSignals(False)
        popup = self._seg_preview_popup
        if popup is not None and popup._seg_global_slider is not None:
            popup._seg_global_slider.blockSignals(True)
            popup._seg_global_slider.setValue(self._global_gray_threshold)
            popup._seg_global_slider.blockSignals(False)
            popup._seg_global_label.setText(str(self._global_gray_threshold))
        # sync the display of ROIs that still follow the global value
        for roi, slider, value_lbl in self._seg_roi_slider_map:
            if roi.gray_threshold is None:
                slider.blockSignals(True)
                slider.setValue(self._global_gray_threshold)
                slider.blockSignals(False)
                value_lbl.setText(str(self._global_gray_threshold))
        self._render_seg_preview()

    def _render_seg_preview(self):
        """Re-run threshold segmentation with the current params on the cached
        frame and show the mask overlay + per-ROI detection (live while tuning)."""
        if self._seg_frame is None:
            return
        frame = self._seg_frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        seg_config = self._current_seg_config()
        global_thr = int(seg_config["gray_threshold"])
        display = frame.copy()
        roi_mgr = self._seg_roi_manager
        status_parts = []
        if roi_mgr is not None and roi_mgr.rois:
            for roi in roi_mgr.rois:
                if len(roi.points) < 3:
                    continue
                thr = roi.gray_threshold if roi.gray_threshold is not None else global_thr
                bg_subtractor, morph, detector = build_tst_processors(seg_config, gray_threshold=thr)
                poly = np.asarray(roi.points, dtype=np.int32)
                x, y, w, h = cv2.boundingRect(poly)
                roi_frame = frame[y:y + h, x:x + w]
                roi_gray = gray[y:y + h, x:x + w]
                pmask = np.zeros((h, w), dtype=np.uint8)
                shifted = poly.copy()
                shifted[:, 0] -= x
                shifted[:, 1] -= y
                cv2.fillPoly(pmask, [shifted], 255)
                fg = bg_subtractor.apply(roi_frame, gray=roi_gray)
                fg = cv2.bitwise_and(fg, fg, mask=pmask)
                fg = morph.process(fg, inplace=True)
                detections = detector.detect(fg)
                self._overlay_mask(display, fg, (x, y))
                if detections:
                    d = detections[0]
                    bx, by, bw, bh = d["bbox"]
                    cv2.rectangle(display, (x + bx, y + by), (x + bx + bw, y + by + bh),
                                  (0, 180, 0), 2)
                    cx, cy = d["centroid"]
                    cv2.circle(display, (int(x + cx), int(y + cy)), 4, (0, 180, 0), -1)
                    status_parts.append(f"{roi.name}: OK area={int(d['area'])} ({bw}x{bh})")
                else:
                    status_parts.append(f"{roi.name}: no detection")
            display = roi_mgr.draw_on_frame(display)
        else:
            bg_subtractor, morph, _det = build_tst_processors(seg_config)
            fg = bg_subtractor.apply(frame, gray=gray)
            self._overlay_mask(display, fg, (0, 0))
            status_parts.append("No ROIs yet - full-frame threshold shown")
        self._seg_display = display
        self._seg_status_text = "   |   ".join(status_parts)
        self.seg_status_label.setText(self._seg_status_text)
        self._show_image_on_label(display, self.seg_preview_label)
        self._sync_seg_popup()

    @staticmethod
    def _overlay_mask(display, fg_mask, offset, color=(0, 0, 255), alpha=0.4):
        """Blend the binary mask over ``display`` (red where foreground)."""
        ox, oy = offset
        h, w = fg_mask.shape[:2]
        oy2 = min(oy + h, display.shape[0])
        ox2 = min(ox + w, display.shape[1])
        region = display[oy:oy2, ox:ox2]
        mask_bool = fg_mask[:oy2 - oy, :ox2 - ox] > 0
        if not np.any(mask_bool):
            return
        blend = region.copy().astype(np.float32)
        blend[mask_bool] = blend[mask_bool] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
        display[oy:oy2, ox:ox2] = blend.astype(np.uint8)

    @staticmethod
    def _show_image_on_label(frame, label):
        show_frame_on_label(label, frame)

    # ---------------------------------------------------- segmentation popup

    def _open_seg_preview_popup(self):
        """Open the fullscreen segmentation preview (updates live with the sliders)."""
        if self._seg_preview_popup is None:
            self._seg_preview_popup = _SegPreviewDialog(self)
            self._seg_preview_popup._on_resize_cb = self._sync_seg_popup
            self._seg_preview_popup._global_thr_cb = self._on_global_threshold_changed
        # mirror the current global threshold into the popup slider
        popup = self._seg_preview_popup
        popup._seg_global_slider.blockSignals(True)
        popup._seg_global_slider.setValue(self._global_gray_threshold)
        popup._seg_global_slider.blockSignals(False)
        popup._seg_global_label.setText(str(self._global_gray_threshold))
        popup.show()
        popup.raise_()
        popup.activateWindow()
        self._render_seg_preview()

    def _sync_seg_popup(self):
        """Re-render the cached preview into the popup (on param change / resize)."""
        popup = self._seg_preview_popup
        if popup is None or not popup.isVisible():
            return
        if self._seg_display is not None:
            self._show_image_on_label(self._seg_display, popup._seg_popup_label)
        popup._seg_popup_status.setText(self._seg_status_text)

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
            self.video_count_label.setStyleSheet("color: #059669;")
            self.btn_calibrate.setEnabled(True)
            self._log(f"Added {len(paths)} videos")
            self._refresh_seg_videos()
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
            self._refresh_seg_videos()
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
        self._refresh_seg_videos()
        self._check_ready()

    def _calibrate_rois(self):
        if not self.video_paths:
            return
        dialog = TSTRoiDialog(self.video_paths, self)
        if dialog.exec_() == TSTRoiDialog.Accepted:
            roi_data_by_video = dialog.get_roi_data()
            if roi_data_by_video:
                self.roi_data_by_video = roi_data_by_video
                self.roi_managers_by_video = {
                    p: TSTRoiManager.from_dict(d)
                    for p, d in roi_data_by_video.items()
                }
                self.roi_manager = next(iter(self.roi_managers_by_video.values()), None)
                configured = sum(1 for d in roi_data_by_video.values() if d.get('rois'))
                total = len(roi_data_by_video)
                total_rois = sum(len(d.get('rois', [])) for d in roi_data_by_video.values())
                self.roi_status_label.setText(
                    f"Status: {configured}/{total} videos configured\n"
                    f"Total chambers: {total_rois}")
                self.roi_status_label.setStyleSheet("color: #059669;")
                self._log(f"ROIs configured for {configured}/{total} videos ({total_rois} chambers)")
                # Refresh the segmentation preview now that ROIs are available.
                self._seg_roi_manager = self.roi_managers_by_video.get(self._seg_video_path)
                self._rebuild_seg_roi_sliders()
                self._render_seg_preview()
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

        # Persist the live per-ROI thresholds (tuned on the Segment tab / popup)
        # into the config the analysis thread reads, so analysis matches the
        # preview. The managers hold the current gray_threshold overrides; the
        # raw dialog dict has none, which is why per-ROI tuning never reached
        # analysis before.
        if self.roi_managers_by_video:
            self.roi_data_by_video = {
                path: mgr.to_dict()
                for path, mgr in self.roi_managers_by_video.items()
            }

        seg_config = self._current_seg_config()
        behavior_thresholds = {
            "flow_thr_hi": self.flow_thr_hi_spin.value(),
            "flow_thr_lo": self.flow_thr_lo_spin.value(),
            "speed_std_thr_hi": self.speed_std_thr_hi_spin.value(),
            "speed_std_thr_lo": self.speed_std_thr_lo_spin.value(),
            "immobility_min_s": self.immobility_min_spin.value(),
            "struggling_min_s": self.struggling_min_spin.value(),
        }
        self.analysis_thread = TSTAnalysisThread(
            self.video_paths, self.roi_data_by_video,
            seg_config, behavior_thresholds,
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

    def _show_result(self, result: TSTVideoResult):
        self.roi_manager = self.roi_managers_by_video.get(
            result.video_path, self.roi_manager)
        self._draw_timeline(result)
        self._update_data_table(result)

    def _get_roi_color_map(self):
        mgr = self.roi_manager
        if not mgr:
            return {}
        return {r.roi_id: r.color_hex for r in mgr.rois}

    def _draw_timeline(self, result: TSTVideoResult, canvas=None):
        """Ethogram: each ROI on its own row, dots colored by behavior state."""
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
            colors = []
            for fd in result.frame_data:
                if fd.is_swinging:
                    colors.append(_STATE_COLORS["swing"])
                elif fd.is_struggling:
                    colors.append(_STATE_COLORS["struggling"])
                else:
                    colors.append(_STATE_COLORS["immobile"])
            ax.scatter(times, y_vals, c=colors, s=2, alpha=0.7)
            ax.set_yticks(list(roi_y.values()))
            ax.set_yticklabels([f"ROI {rid}" for rid in roi_ids], fontsize=8)
            ax.set_xlabel('Time (s)')
            ax.set_title('Behavior State Timeline (red=struggling, green=immobile, orange=swing)',
                         fontsize=11)
            ax.set_ylim(0, len(roi_ids) + 1)
        else:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
        canvas.draw()

    def _update_data_table(self, result: TSTVideoResult):
        if not result.frame_data:
            return
        headers = ['Frame', 'Time(s)', 'ROI', 'Struggling', 'Swing', 'FlowP90',
                   'Entropy', 'Speed(mm/s)', 'SpeedStd', 'Reason', 'Conf']
        self.data_table.setColumnCount(len(headers))
        self.data_table.setHorizontalHeaderLabels(headers)
        max_rows = min(len(result.frame_data), 2000)
        self.data_table.setRowCount(max_rows)
        for i in range(max_rows):
            fd = result.frame_data[i]
            vals = [str(fd.frame), f"{fd.time_sec:.2f}", f"{fd.roi_id}",
                    "Yes" if fd.is_struggling else "No",
                    "Yes" if fd.is_swinging else "No",
                    f"{fd.flow_p90_mm_s:.1f}", f"{fd.flow_entropy:.2f}",
                    f"{fd.speed_mm_s:.1f}", f"{fd.speed_std_mm_s:.1f}",
                    fd.lis_reason, fd.lis_confidence]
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
        headers = ['Video', 'ROI', 'Duration(s)', 'Immobility(s)', 'Immobility%',
                   'Struggling(s)', 'Struggling%', 'Swing%', 'Detected%',
                   'Immob Ep.', 'Struggle Ep.', 'Latency(s)']
        rows = []  # (video_path, roi_id, values)
        for path, result in sorted(self.all_results.items()):
            for m in result.roi_metrics:
                lat = f"{m.latency_to_immobility_seconds:.1f}" \
                    if m.latency_to_immobility_seconds is not None else "-"
                vals = [result.video_name, f"ROI {m.roi_id}",
                        f"{m.total_time:.1f}", f"{m.immobility_time:.1f}",
                        f"{m.immobility_percent:.1f}", f"{m.struggling_time:.1f}",
                        f"{m.struggling_percent:.1f}", f"{m.swing_percent:.1f}",
                        f"{m.detected_rate_percent:.1f}",
                        str(m.immobility_episodes), str(m.struggling_episodes), lat]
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
            self, "Export Batch Excel", default_filename("TST_Batch", "xlsx"),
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
            self._log(f"Charts exported for {len(self.all_results)} videos to {folder}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")
        finally:
            self.roi_manager = saved_roi_manager
