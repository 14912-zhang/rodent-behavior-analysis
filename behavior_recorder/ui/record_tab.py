# -*- coding: utf-8 -*-
"""Record tab: camera enumeration, live preview, and recording control.

The camera capture, video writing, and (when a paradigm is selected) **live
analysis** all run on a background thread; only throttled preview frames and
periodic metrics cross into the GUI. When a paradigm + model + ROI are set, the
preview shows the live analysis overlay (zones + trail + current position) and
a metrics readout updates in real time. When recording stops, the video is
saved, registered in the library, and the session's results (trajectory /
heatmap / data table + Excel/chart export) are ready in-tab — no re-analysis.

With no paradigm selected the tab records only (no analysis), and afterwards
offers to send the video to the offline Analyze tab.

In ``--test-source`` mode no camera is needed: a synthetic moving-blob source
drives the same pipeline so the whole Record -> Library -> Analyze flow can be
exercised on any machine.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime
from functools import partial
from typing import Optional

import cv2
from PyQt5.QtCore import QTime, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from analysis.live_thread import LiveAnalysisThread
from analysis.model_cache import clear_model_cache, get_model, warmup_model
from analysis.rodentflow_live_thread import RodentFlowLiveThread
from analysis.registry import (
    PARADIGM_REGISTRY,
    get_paradigm,
    portable_model_path,
    resolve_model_path,
)
from camera.camera_manager import enumerate_cameras, get_native_props, open_camera
from camera.preview_thread import PreviewThread
from camera.recording_thread import RecordingThread
from camera.synthetic_source import SyntheticFrameSource
from camera.video_writer import probe_video
from config import Config, FPS_OPTIONS, RESOLUTIONS
from export.chart_export import export_charts
from export.csv_export import rows_from_dicts, write_rows_csv
from export.excel_export import default_filename, export_batch_excel
from external.rodentflow import find_install, workspace_models_dir
from external.rodentflow_engine import RodentFlowEngine
from external.rodentflow_live import RodentFlowLiveConfig
from external.rodentflow_onnx import MODEL_FILES
from hardware.arduino_io import ArduinoIO
from library.library_store import LibraryStore
from library.session import PARADIGM_LABELS, STATUS_PARTIAL, format_duration
from theme import COLORS
from ui.analyze_tab import ROI_SUFFIX
from ui.rodentflow_calibration_dialog import RodentFlowCalibrationDialog
from widgets.image_label import ScaledImageLabel
from widgets.plot_canvas import PlotCanvas, draw_heatmap, draw_trajectory

# Sidecar written next to the video when the paradigm produces exploration
# events (NOR). The per-frame timestamp log is <video>.timestamps.csv, written
# by the recording thread itself (see camera/session_log.py).
EVENTS_SUFFIX = ".events.csv"

# Paradigm choices for the Record tab; None = record only (no live analysis).
_LIVE_OPTIONS = [("None (record only)", None)] + \
                [(f"{spec.abbr} — {spec.name}", spec.id)
                 for spec in PARADIGM_REGISTRY] + \
                [("RodentFlow (live)", "rodentflow")]

# Colormap choices for the live heatmap (mirrors behavior_main's OFT widget).
HEATMAP_COLORMAPS = ["viridis", "plasma", "inferno", "magma", "hot", "jet"]


def _parse_resolution(text: str) -> tuple:
    """Return ``(width, height)`` or ``(0, 0)`` for 'Native'."""
    if text.lower() == "native":
        return 0, 0
    w, _, h = text.partition("x")
    try:
        return int(w), int(h)
    except ValueError:
        return 0, 0


def _parse_fps(text: str) -> float:
    if text.lower() == "native":
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


class RecordTab(QWidget):
    """The Record page: camera + preview + recording (and live analysis)."""

    analyze_requested = pyqtSignal(list)   # [video_path, ...] for record-only mode

    def __init__(self, config: Config, library: LibraryStore,
                 test_source: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._library = library
        self._test_source = test_source

        self._cap = None
        self._thread: Optional[RecordingThread] = None
        self._preview_thread: Optional[PreviewThread] = None
        self._last_preview_frame = None   # latest preview frame (BGR numpy)
        self._preview_mode = None         # (w, h, fps) the preview was opened with
        self._stop_timer: Optional[QTimer] = None
        self._pending_autostop_ms: Optional[int] = None
        self._paused_autostop_remaining_ms: Optional[int] = None
        self._stop_requested_ui = False
        self._in_shutdown = False
        self._active_session: Optional[dict] = None
        self._cameras = []
        self._paused = False
        self._had_error = False
        self._output_path = ""
        self._output_duration = 0.0

        # Live-analysis state.
        self._live_spec = None
        self._model = None
        self._live_roi_payload = None
        self._live_roi_ref = ""
        self._live_result = None
        # Result-plot style (changeable via the Trajectory/Heatmap tab controls).
        self._traj_color = '#e53e3e'
        self._heat_cmap = 'viridis'
        self._live_result_path = None
        self._live_frame_shape = None

        # RodentFlow live engine state (the ABI engine owns tracking/analysis).
        self._rf_mode = False
        self._rf_engine = None
        self._rf_catalogue = None
        self._rf_session = None       # calibration payload from the dialog
        self._rf_status = "Not calibrated"

        # Arduino TTL interface (D8 recording pulse, D9 NOR exploration).
        self._arduino: Optional[ArduinoIO] = None

        self._build_ui()
        self._refresh_cameras()
        self._on_paradigm_changed(0)
        self._apply_arduino_config()

    # -- UI ----------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)

        # ---- left: control panel ----
        left = QVBoxLayout()
        left.addWidget(self._camera_group())
        left.addWidget(self._settings_group())
        self._live_group_box = self._live_group()
        self._rf_group_box = self._rf_group()
        self._rf_group_box.setVisible(False)
        left.addWidget(self._arduino_group())
        left.addWidget(self._live_group_box)
        left.addWidget(self._rf_group_box)
        left.addWidget(self._control_group())
        left.addWidget(self._log_group())
        left.addStretch(1)

        # ---- right: preview + results ----
        right = QVBoxLayout()
        title = QLabel("Live Preview")
        title.setStyleSheet(
            f"font-weight: bold; font-size: 14px; color: {COLORS['accent']};")
        right.addWidget(title)

        self._tabs = QTabWidget()
        self._preview = ScaledImageLabel()
        self._preview.setAlignment(Qt.AlignCenter)
        self._preview.setMinimumSize(320, 240)
        self._preview.setStyleSheet(
            f"border: 1px solid {COLORS['border']}; background-color: #0b0f14;")
        self._tabs.addTab(self._preview, "Preview")

        # Trajectory tab: canvas + a line-color control row (enabled once a
        # live result exists).
        self._traj_canvas = PlotCanvas()
        self._traj_color_btn = QPushButton()
        self._traj_color_btn.setEnabled(False)
        self._traj_color_btn.setToolTip("Choose the trajectory line color")
        self._traj_color_btn.clicked.connect(self._pick_traj_color)
        self._update_traj_color_btn()
        traj_row = QHBoxLayout()
        traj_row.addWidget(QLabel("Line color:"))
        traj_row.addWidget(self._traj_color_btn)
        traj_row.addStretch(1)
        traj_page = QWidget()
        traj_layout = QVBoxLayout(traj_page)
        traj_layout.setContentsMargins(4, 4, 4, 4)
        traj_layout.addLayout(traj_row)
        traj_layout.addWidget(self._traj_canvas, 1)
        self._tabs.addTab(traj_page, "Trajectory")

        # Heatmap tab: canvas + a colormap control row.
        self._heat_canvas = PlotCanvas()
        self._heat_cmap_combo = QComboBox()
        self._heat_cmap_combo.setEnabled(False)
        self._heat_cmap_combo.addItems(HEATMAP_COLORMAPS)
        self._heat_cmap_combo.setCurrentText(self._heat_cmap)
        self._heat_cmap_combo.currentTextChanged.connect(self._on_heat_cmap_changed)
        heat_row = QHBoxLayout()
        heat_row.addWidget(QLabel("Colormap:"))
        heat_row.addWidget(self._heat_cmap_combo)
        heat_row.addStretch(1)
        heat_page = QWidget()
        heat_layout = QVBoxLayout(heat_page)
        heat_layout.setContentsMargins(4, 4, 4, 4)
        heat_layout.addLayout(heat_row)
        heat_layout.addWidget(self._heat_canvas, 1)
        self._tabs.addTab(heat_page, "Heatmap")

        self._table = QTableWidget(0, 0)
        self._tabs.addTab(self._table, "Data")

        right.addWidget(self._tabs, 1)

        export_row = QHBoxLayout()
        self._excel_btn = QPushButton("Export Excel")
        self._excel_btn.setEnabled(False)
        self._excel_btn.clicked.connect(self._export_live_excel)
        export_row.addWidget(self._excel_btn)
        self._chart_btn = QPushButton("Export Charts…")
        self._chart_btn.setEnabled(False)
        self._chart_btn.clicked.connect(self._export_live_charts)
        export_row.addWidget(self._chart_btn)
        export_row.addStretch(1)
        right.addLayout(export_row)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._wrap(left))
        splitter.addWidget(self._wrap(right))
        splitter.setSizes([380, 620])
        layout.addWidget(splitter)

    def _wrap(self, layout: QVBoxLayout) -> QWidget:
        w = QWidget()
        w.setLayout(layout)
        return w

    def _camera_group(self) -> QGroupBox:
        box = QGroupBox("Camera")
        v = QVBoxLayout()
        row = QHBoxLayout()
        self._camera_combo = QComboBox()
        row.addWidget(self._camera_combo, 1)
        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.clicked.connect(self._refresh_cameras)
        row.addWidget(self._refresh_btn)
        v.addLayout(row)
        self._preview_btn = QPushButton("Start Preview")
        self._preview_btn.setStyleSheet(
            f"background-color: {COLORS['bg_tertiary']};")
        self._preview_btn.clicked.connect(self._toggle_preview)
        v.addWidget(self._preview_btn)
        self._camera_info = QLabel("")
        self._camera_info.setStyleSheet(f"color: {COLORS['text_secondary']};")
        v.addWidget(self._camera_info)
        if self._test_source:
            self._camera_combo.setEnabled(False)
            self._refresh_btn.setEnabled(False)
            note = QLabel("Test mode (--test-source): using a synthetic camera.")
            note.setStyleSheet(
                f"color: {COLORS['warning']}; font-style: italic;")
            v.addWidget(note)
        box.setLayout(v)
        return box

    def _settings_group(self) -> QGroupBox:
        box = QGroupBox("Recording Settings")
        grid = QVBoxLayout()

        row = QHBoxLayout()
        row.addWidget(QLabel("Resolution:"))
        self._res_combo = QComboBox()
        self._res_combo.addItems(RESOLUTIONS)
        self._res_combo.setCurrentText(self._config.get("resolution") or "1280x720")
        row.addWidget(self._res_combo, 1)
        grid.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("FPS:"))
        self._fps_combo = QComboBox()
        self._fps_combo.addItems(FPS_OPTIONS)
        self._fps_combo.setCurrentText(self._config.get("fps") or "30")
        row.addWidget(self._fps_combo, 1)
        grid.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Output folder:"))
        self._dir_edit = QLineEdit(self._config.output_dir)
        row.addWidget(self._dir_edit, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_output_dir)
        row.addWidget(browse)
        grid.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Paradigm:"))
        self._tag_combo = QComboBox()
        for label, key in _LIVE_OPTIONS:
            self._tag_combo.addItem(label, key)
        self._tag_combo.currentIndexChanged.connect(self._on_paradigm_changed)
        row.addWidget(self._tag_combo, 1)
        grid.addLayout(row)

        self._keep_cam_check = QCheckBox(
            "Release camera cleanly after each recording")
        self._keep_cam_check.setChecked(True)
        self._keep_cam_check.setEnabled(False)
        self._keep_cam_check.setToolTip(
            "The recording thread always releases its camera capture on stop "
            "so the device is never left locked between sessions.")
        grid.addWidget(self._keep_cam_check)

        box.setLayout(grid)
        return box

    # -- Arduino TTL interface (D8 recording pulse, D9 NOR exploration) ----

    def _arduino_group(self) -> QGroupBox:
        box = QGroupBox("Arduino TTL Interface")
        grid = QVBoxLayout()

        row = QHBoxLayout()
        self._arduino_check = QCheckBox(
            "Enable (D8 pulse at record start/stop, D9 NOR exploration)")
        self._arduino_check.toggled.connect(self._on_arduino_toggled)
        row.addWidget(self._arduino_check)
        self._arduino_status = QLabel("Disabled")
        self._arduino_status.setStyleSheet(
            f"color: {COLORS['text_secondary']};")
        row.addWidget(self._arduino_status, 1)
        grid.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Port:"))
        self._arduino_port_combo = QComboBox()
        self._refresh_arduino_ports()
        self._arduino_port_combo.currentIndexChanged.connect(
            self._on_arduino_port_changed)
        row.addWidget(self._arduino_port_combo, 1)
        row.addWidget(QLabel("Baud:"))
        self._arduino_baud_combo = QComboBox()
        self._arduino_baud_combo.addItems(["115200", "9600"])
        self._arduino_baud_combo.currentTextChanged.connect(
            self._on_arduino_baud_changed)
        row.addWidget(self._arduino_baud_combo)
        grid.addLayout(row)

        row = QHBoxLayout()
        self._arduino_reconnect_btn = QPushButton("Reconnect")
        self._arduino_reconnect_btn.setEnabled(False)
        self._arduino_reconnect_btn.clicked.connect(self._on_arduino_reconnect)
        row.addWidget(self._arduino_reconnect_btn)
        hint = QLabel("Flash firmware/ttl_pulse.ino first")
        hint.setStyleSheet(f"color: {COLORS['text_secondary']};")
        row.addWidget(hint, 1)
        grid.addLayout(row)

        box.setLayout(grid)
        return box

    def _refresh_arduino_ports(self) -> None:
        """Populate the COM-port combo (Auto entry + enumerated ports)."""
        current = self._config.get("arduino_port") or ""
        self._arduino_port_combo.blockSignals(True)
        self._arduino_port_combo.clear()
        self._arduino_port_combo.addItem("Auto (first available)", "")
        try:
            from serial.tools import list_ports
            for p in sorted(list_ports.comports(), key=lambda c: c.device):
                self._arduino_port_combo.addItem(p.device, p.device)
        except Exception:
            pass
        idx = self._arduino_port_combo.findData(current)
        self._arduino_port_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._arduino_port_combo.blockSignals(False)

    def _apply_arduino_config(self) -> None:
        """Restore the persisted Arduino settings and (re)connect if enabled."""
        enabled = bool(self._config.get("arduino_enabled"))
        self._arduino_check.blockSignals(True)
        self._arduino_check.setChecked(enabled)
        self._arduino_check.blockSignals(False)
        self._arduino_baud_combo.blockSignals(True)
        self._arduino_baud_combo.setCurrentText(
            str(int(self._config.get("arduino_baud") or 115200)))
        self._arduino_baud_combo.blockSignals(False)
        self._arduino_reconnect_btn.setEnabled(enabled)
        if enabled:
            self._create_arduino()
        else:
            self._destroy_arduino()

    def _create_arduino(self, reconnect: bool = True) -> None:
        """Build an ArduinoIO from the current UI/config and connect to it."""
        self._destroy_arduino()
        port = self._arduino_port_combo.currentData() or ""
        try:
            baud = int(self._arduino_baud_combo.currentText() or "115200")
        except ValueError:
            baud = 115200
        pulse_ms = int(self._config.get("arduino_pulse_ms") or 10)
        dio = ArduinoIO(port=port, baud=baud, pulse_ms=pulse_ms)
        dio.log.connect(self._append_log)
        dio.state_changed.connect(self._on_arduino_state)
        self._arduino = dio
        if reconnect:
            dio.connect()

    def _destroy_arduino(self) -> None:
        if self._arduino is not None:
            try:
                self._arduino.close()
            except Exception:
                pass
            self._arduino = None

    def _on_arduino_state(self, connected: bool, desc: str) -> None:
        # Qt slot; runs on the GUI thread even when emitted by the worker.
        if connected:
            self._arduino_status.setText(f"Connected: {desc}")
            self._arduino_status.setStyleSheet(
                f"color: {COLORS['success']};")
        else:
            self._arduino_status.setText(f"Not connected ({desc})")
            self._arduino_status.setStyleSheet(
                f"color: {COLORS['warning']};")

    def _on_arduino_toggled(self, enabled: bool) -> None:
        self._config.set("arduino_enabled", bool(enabled))
        self._config.save()
        self._arduino_reconnect_btn.setEnabled(bool(enabled))
        if enabled:
            # Derive port/baud changes from the current combos and connect.
            self._on_arduino_port_changed()
        else:
            self._destroy_arduino()
            self._arduino_status.setText("Disabled")

    def _on_arduino_port_changed(self, *_args) -> None:
        self._config.set("arduino_port",
                         self._arduino_port_combo.currentData() or "")
        self._config.save()
        if self._arduino_check.isChecked():
            self._create_arduino()

    def _on_arduino_baud_changed(self, *_args) -> None:
        try:
            baud = int(self._arduino_baud_combo.currentText())
        except (TypeError, ValueError):
            return
        self._config.set("arduino_baud", baud)
        self._config.save()
        if self._arduino_check.isChecked():
            self._create_arduino()

    def _on_arduino_reconnect(self) -> None:
        if self._arduino_check.isChecked():
            self._create_arduino(reconnect=True)

    def _arduino_option(self) -> Optional[ArduinoIO]:
        """ArduinoIO for a recording thread when enabled, else ``None``."""
        if self._arduino_check.isChecked() and self._arduino is not None:
            return self._arduino
        return None

    def _live_group(self) -> QGroupBox:
        box = QGroupBox("Live Analysis")
        grid = QVBoxLayout()

        row = QHBoxLayout()
        row.addWidget(QLabel("Model:"))
        self._model_edit = QLineEdit()
        self._model_edit.setPlaceholderText("Path to a YOLO .pt model")
        row.addWidget(self._model_edit, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_model)
        row.addWidget(browse)
        grid.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Confidence:"))
        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.01, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(0.5)
        row.addWidget(self._conf_spin, 1)
        row.addWidget(QLabel("Detect every:"))
        self._stride_spin = QSpinBox()
        self._stride_spin.setRange(1, 30)
        self._stride_spin.setValue(1)
        row.addWidget(self._stride_spin, 1)
        row.addWidget(QLabel("frames"))
        grid.addLayout(row)

        row = QHBoxLayout()
        self._calibrate_btn = QPushButton("Calibrate ROI…")
        self._calibrate_btn.setStyleSheet(
            f"background-color: {COLORS['warning']}; color: #0f172a;")
        self._calibrate_btn.clicked.connect(self._calibrate_live_roi)
        row.addWidget(self._calibrate_btn)
        self._roi_status = QLabel("Not calibrated")
        self._roi_status.setStyleSheet(f"color: {COLORS['text_secondary']};")
        row.addWidget(self._roi_status, 1)
        grid.addLayout(row)

        self._metrics_label = QLabel("—")
        self._metrics_label.setWordWrap(True)
        self._metrics_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._metrics_label.setStyleSheet(
            f"color: {COLORS['text_secondary']}; font-family: 'Consolas', "
            f"monospace; font-size: 11px;")
        self._metrics_label.setMaximumHeight(160)
        grid.addWidget(self._metrics_label)

        box.setLayout(grid)
        return box

    def _rf_group(self) -> QGroupBox:
        box = QGroupBox("RodentFlow Live")
        grid = QVBoxLayout()

        row = QHBoxLayout()
        row.addWidget(QLabel("Task:"))
        self._rf_task_combo = QComboBox()
        self._rf_task_combo.addItem("Loading tasks…", "")
        self._rf_task_combo.currentIndexChanged.connect(self._rf_task_changed)
        row.addWidget(self._rf_task_combo, 1)
        grid.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Phase:"))
        self._rf_phase_combo = QComboBox()
        self._rf_phase_combo.currentIndexChanged.connect(self._rf_phase_changed)
        row.addWidget(self._rf_phase_combo, 1)
        grid.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Animals:"))
        self._rf_animals_spin = QSpinBox()
        self._rf_animals_spin.setRange(1, 10)
        self._rf_animals_spin.setValue(int(self._config.get("rodentflow_live_animals") or 1))
        self._rf_animals_spin.valueChanged.connect(self._rf_inference_changed)
        row.addWidget(self._rf_animals_spin)
        row.addWidget(QLabel("Coat:"))
        self._rf_coat_combo = QComboBox()
        self._rf_coat_combo.currentIndexChanged.connect(self._rf_inference_changed)
        row.addWidget(self._rf_coat_combo, 1)
        grid.addLayout(row)

        self._rf_model_label = QLabel("Model: —")
        self._rf_model_label.setWordWrap(True)
        self._rf_model_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        grid.addWidget(self._rf_model_label)
        self._rf_backend_label = QLabel("Backend: — (set on start)")
        self._rf_backend_label.setWordWrap(True)
        self._rf_backend_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        grid.addWidget(self._rf_backend_label)

        row = QHBoxLayout()
        row.addWidget(QLabel("Provider:"))
        self._rf_provider_combo = QComboBox()
        self._rf_provider_combo.addItem("GPU (DirectML)", "DML")
        self._rf_provider_combo.addItem("CPU", "CPU")
        saved_provider = str(self._config.get("rodentflow_live_provider") or "DML")
        provider_index = self._rf_provider_combo.findData(saved_provider)
        if provider_index < 0:
            provider_index = self._rf_provider_combo.findText(saved_provider)
        if provider_index >= 0:
            self._rf_provider_combo.setCurrentIndex(provider_index)
        self._rf_provider_combo.currentIndexChanged.connect(
            self._rf_provider_changed)
        row.addWidget(self._rf_provider_combo, 1)
        row.addWidget(QLabel("Every:"))
        self._rf_stride_spin = QSpinBox()
        self._rf_stride_spin.setRange(1, 10)
        self._rf_stride_spin.setValue(int(self._config.get("rodentflow_live_stride") or 1))
        row.addWidget(self._rf_stride_spin)
        row.addWidget(QLabel("frame(s)"))
        grid.addLayout(row)

        self._rf_gray_check = QCheckBox("Grayscale preprocessing")
        gray = self._config.get("rodentflow_live_grayscale")
        self._rf_gray_check.setChecked(True if gray is None else bool(gray))
        grid.addWidget(self._rf_gray_check)

        row = QHBoxLayout()
        self._rf_calibrate_btn = QPushButton("Calibrate RodentFlow…")
        self._rf_calibrate_btn.setStyleSheet(
            f"background-color: {COLORS['warning']}; color: #0f172a;")
        self._rf_calibrate_btn.clicked.connect(self._rf_calibrate)
        row.addWidget(self._rf_calibrate_btn)
        self._rf_cal_status = QLabel("Not calibrated")
        self._rf_cal_status.setWordWrap(True)
        self._rf_cal_status.setStyleSheet(f"color: {COLORS['text_secondary']};")
        row.addWidget(self._rf_cal_status, 1)
        grid.addLayout(row)

        self._rf_metrics_label = QLabel("—")
        self._rf_metrics_label.setWordWrap(True)
        self._rf_metrics_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._rf_metrics_label.setStyleSheet(
            f"color: {COLORS['text_secondary']}; font-family: 'Consolas', "
            f"monospace; font-size: 11px;")
        self._rf_metrics_label.setMaximumHeight(150)
        grid.addWidget(self._rf_metrics_label)

        box.setLayout(grid)
        self._rf_update_coat_choices()
        return box

    def _control_group(self) -> QGroupBox:
        box = QGroupBox("Record")
        v = QVBoxLayout()
        row = QHBoxLayout()
        self._record_btn = QPushButton("Start Recording")
        self._record_btn.setStyleSheet(
            f"background-color: {COLORS['danger']}; color: white;")
        self._record_btn.clicked.connect(self._start_recording)
        row.addWidget(self._record_btn)
        self._pause_btn = QPushButton("Pause")
        self._pause_btn.setEnabled(False)
        self._pause_btn.clicked.connect(self._toggle_pause)
        row.addWidget(self._pause_btn)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_recording)
        row.addWidget(self._stop_btn)
        v.addLayout(row)
        self._status_label = QLabel("Idle")
        self._status_label.setStyleSheet(
            f"color: {COLORS['text_secondary']};")
        v.addWidget(self._status_label)

        row = QHBoxLayout()
        self._autostop_check = QCheckBox("Auto-stop after:")
        self._autostop_check.toggled.connect(self._duration_edit_set_enabled)
        row.addWidget(self._autostop_check)
        self._duration_edit = QTimeEdit(QTime(0, 5, 0))   # default 05:00
        self._duration_edit.setDisplayFormat("mm:ss")
        self._duration_edit.setEnabled(False)
        row.addWidget(self._duration_edit)
        row.addStretch(1)
        v.addLayout(row)
        box.setLayout(v)
        return box

    def _duration_edit_set_enabled(self, checked: bool) -> None:
        self._duration_edit.setEnabled(checked)

    def _log_group(self) -> QGroupBox:
        box = QGroupBox("Log")
        v = QVBoxLayout()
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(140)
        v.addWidget(self._log)
        box.setLayout(v)
        return box

    # -- camera enumeration ------------------------------------------------

    def _refresh_cameras(self) -> None:
        # A running preview holds the old camera; stop it before re-enumerating.
        if self._preview_thread is not None and not self._stop_preview():
            return
        self._camera_combo.clear()
        self._camera_info.setText("Scanning for cameras…")
        if self._test_source:
            self._cameras = [{"index": -1, "name": "Synthetic source",
                              "native_w": 640, "native_h": 480,
                              "native_fps": 30.0}]
        else:
            self._cameras = enumerate_cameras()
        if not self._cameras:
            self._camera_info.setText(
                "No camera found. Connect a USB/webcam and press Refresh.")
        else:
            for cam in self._cameras:
                self._camera_combo.addItem(cam["name"], cam["index"])
            default_idx = self._config.get("camera_index") or 0
            self._select_camera_index(default_idx)
            self._update_camera_info()
        self._log.append(f"Detected {len(self._cameras)} camera(s).")

    def _select_camera_index(self, index: int) -> None:
        for i in range(self._camera_combo.count()):
            if self._camera_combo.itemData(i) == index:
                self._camera_combo.setCurrentIndex(i)
                return

    def _update_camera_info(self) -> None:
        cam = self._current_camera()
        if cam is None:
            return
        self._camera_info.setText(
            f"{cam['native_w']}x{cam['native_h']} @ {cam['native_fps']:.0f} fps")

    def _current_camera(self) -> Optional[dict]:
        idx = self._camera_combo.currentData()
        for cam in self._cameras:
            if cam["index"] == idx:
                return cam
        return None

    # -- pre-recording preview ----------------------------------------------

    def _toggle_preview(self) -> None:
        if self._preview_thread is not None and self._preview_thread.isRunning():
            self._stop_preview()
        else:
            self._start_preview()

    def _start_preview(self) -> None:
        if self._preview_thread is not None:
            if not self._stop_preview():
                return
        if self._thread is not None and self._thread.isRunning():
            self._append_log("Cannot preview while recording.")
            return
        width, height = _parse_resolution(self._res_combo.currentText())
        fps = _parse_fps(self._fps_combo.currentText())
        if self._test_source:
            cap = None
            source = SyntheticFrameSource(
                width=width or 640, height=height or 480, fps=30.0)
        else:
            cam = self._current_camera()
            if cam is None:
                self._append_log("No camera selected.")
                return
            # Open at the configured resolution (same mode as recording) so
            # the pre-recording preview frames the arena exactly as recorded.
            cap = open_camera(cam["index"], width, height, fps)
            if cap is None:
                self._append_log(
                    f"Cannot open camera {cam['index']} for preview.")
                return
            source = None
        self._preview_thread = PreviewThread(
            video_capture=cap, frame_source=source, parent=self)
        self._preview_thread.preview_frame.connect(self._on_preview_frame)
        self._preview_thread.error.connect(self._append_log)
        self._preview_thread.start()
        self._preview_mode = (width, height, fps)
        self._preview_btn.setText("Stop Preview")
        self._append_log("Preview started…")

    def _on_preview_frame(self, frame) -> None:
        # Keep the latest frame so ROI calibration can take a snapshot without
        # reopening the camera (the preview already holds the device — see
        # _grab_snapshot).
        self._last_preview_frame = frame
        self._preview.set_frame(frame)

    def _stop_preview(self) -> bool:
        """Stop preview thread and release its capture. Returns True if stopped.

        Never drops the reference of a still-running preview thread: doing so
        used to leave a second VideoCapture holding the device while recording
        tried to open it.
        """
        thread = self._preview_thread
        if thread is not None:
            thread.stop()
            deadline = time.monotonic() + 5.0
            while thread.isRunning() and time.monotonic() < deadline:
                QApplication.processEvents()
                thread.wait(50)
            if thread.isRunning():
                self._append_log(
                    "Preview did not stop cleanly (camera read still blocking).")
                return False
            self._preview_thread = None
        self._last_preview_frame = None
        self._preview_mode = None
        self._preview_btn.setText("Start Preview")
        return True

    # -- paradigm / live-analysis controls ---------------------------------

    def _tag_from_combo(self) -> Optional[str]:
        """Paradigm id, or None for record-only mode."""
        return self._tag_combo.currentData()

    def _on_paradigm_changed(self, _index: int) -> None:
        spec_id = self._tag_from_combo()
        self._rf_mode = (spec_id == "rodentflow")
        if self._rf_mode:
            # RodentFlow is a separate engine path; the YOLO live group stays
            # hidden and the existing four paradigms are untouched.
            self._live_spec = None
            self._live_roi_payload = None
            self._live_roi_ref = ""
            self._live_result = None
            self._roi_status.setText("Not calibrated")
            self._metrics_label.setText("—")
            self._rf_metrics_label.setText("—")
            self._rf_backend_label.setText("Backend: — (set on start)")
            self._rf_backend_label.setStyleSheet(
                f"color: {COLORS['text_secondary']};")
            self._rf_cal_status.setText("Not calibrated")
            self._clear_live_results()
            self._rf_group_box.setVisible(True)
            self._live_group_box.setVisible(False)
            self._rf_ensure_catalogue()
            self._rf_update_coat_choices()
            self._rf_model_hint()
            return

        self._rf_group_box.setVisible(False)
        if self._rf_session is not None:
            self._rf_session = None
        self._live_spec = get_paradigm(spec_id) if spec_id else None
        spec = self._live_spec
        self._live_roi_payload = None
        self._live_roi_ref = ""
        self._live_result = None
        self._roi_status.setText("Not calibrated")
        self._metrics_label.setText("—")
        self._clear_live_results()
        if spec is None:
            self._live_group_box.setVisible(False)
            return
        self._live_group_box.setVisible(True)
        # Default model: the spec's bundled model, else the user's last model.
        if spec.default_model:
            self._model_edit.setText(spec.default_model)
        elif not self._model_edit.text().strip():
            saved = self._config.get("model_path")
            if saved:
                self._model_edit.setText(saved)
        self._conf_spin.setValue(spec.default_confidence)
        self._stride_spin.setValue(spec.default_detection_stride)

    # -- RodentFlow live controls -----------------------------------------

    def _rf_session_file(self) -> str:
        configured = self._config.get("rodentflow_live_session_path") or ""
        if configured:
            return str(configured)
        return os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "rodentflow_live_session.json")

    def _rf_ensure_catalogue(self) -> bool:
        if self._rf_catalogue is not None:
            return True
        try:
            self._rf_engine = RodentFlowEngine()
            self._rf_catalogue = self._rf_engine.catalogue()
        except Exception as exc:
            self._rf_catalogue = None
            self._rf_cal_status.setText(f"Engine unavailable: {exc}")
            self._append_log(f"RodentFlow engine unavailable: {exc}")
            return False
        paradigms = self._rf_catalogue.get("paradigms") or []
        self._rf_task_combo.blockSignals(True)
        self._rf_task_combo.clear()
        for paradigm in paradigms:
            self._rf_task_combo.addItem(
                "{} ({})".format(paradigm.get("englishName") or
                                 paradigm.get("title"),
                                 paradigm.get("id")),
                paradigm.get("id"))
        self._rf_task_combo.blockSignals(False)
        saved = str(self._config.get("rodentflow_live_task") or "")
        index = self._rf_task_combo.findData(saved)
        if index < 0:
            index = self._rf_task_combo.findData("open_field")
        if index >= 0:
            self._rf_task_combo.blockSignals(True)
            self._rf_task_combo.setCurrentIndex(index)
            self._rf_task_combo.blockSignals(False)
        self._rf_task_changed()
        self._rf_load_saved_session()
        return True

    def _rf_load_saved_session(self) -> None:
        path = self._rf_session_file()
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict) or not payload.get("calibration"):
            return
        if payload.get("task") != self._rf_task_combo.currentData():
            return
        self._rf_session = payload
        ppc = payload.get("pixels_per_cm")
        objects = ""
        if payload.get("task") == "novel_object_recognition":
            objects = " | objects: {} (novel {})".format(
                payload.get("object_count") or 2,
                payload.get("novel_object") or "B")
        elif payload.get("task") == "barnes_maze":
            objects = " | holes: {}".format(
                (payload.get("params") or {}).get("holeCount", "?"))
        self._rf_cal_status.setText(
            "{} | {} | {}{}{}".format(
                payload.get("task"),
                (payload.get("calibration") or {}).get("kind"),
                "metric" if ppc else "pixel units",
                " | {:.2f} px/cm".format(ppc) if ppc else "",
                objects))

    def _rf_entry(self) -> dict:
        task = self._rf_task_combo.currentData()
        for paradigm in (self._rf_catalogue or {}).get("paradigms") or []:
            if paradigm.get("id") == task:
                return paradigm
        return {}

    def _rf_task_changed(self) -> None:
        entry = self._rf_entry()
        self._rf_animals_spin.blockSignals(True)
        if entry.get("isGroup"):
            self._rf_animals_spin.setEnabled(True)
            self._rf_animals_spin.setRange(3, 10)
            self._rf_animals_spin.setValue(
                max(3, min(10, int(self._config.get("rodentflow_live_animals") or 4))))
        else:
            self._rf_animals_spin.setRange(1, 10)
            self._rf_animals_spin.setValue(int(entry.get("animalCount") or 1))
            self._rf_animals_spin.setEnabled(False)
        self._rf_animals_spin.blockSignals(False)
        self._rf_update_coat_choices()
        self._rf_phase_combo.blockSignals(True)
        self._rf_phase_combo.clear()
        for phase in entry.get("phases") or []:
            self._rf_phase_combo.addItem(
                phase.get("title") or phase.get("key"), phase.get("key"))
        saved_phase = str(self._config.get("rodentflow_live_phase") or "")
        index = self._rf_phase_combo.findData(saved_phase)
        if index < 0 and self._rf_phase_combo.count():
            index = 0
        if index >= 0:
            self._rf_phase_combo.setCurrentIndex(index)
        self._rf_phase_combo.blockSignals(False)
        self._rf_session = None
        self._rf_cal_status.setText("Not calibrated")
        self._rf_metrics_label.setText("—")
        self._rf_model_hint()
        self._config.set("rodentflow_live_task", self._rf_task_combo.currentData())
        self._config.set("rodentflow_live_phase", self._rf_phase_combo.currentData() or "")
        self._config.save()

    def _rf_phase_changed(self) -> None:
        if self._rf_catalogue is None:
            return
        self._rf_session = None
        self._rf_cal_status.setText("Not calibrated")

    def _rf_update_coat_choices(self) -> None:
        animals = int(self._rf_animals_spin.value())
        current = str(self._rf_coat_combo.currentData() or
                      self._config.get("rodentflow_live_coat") or "dark")
        if animals >= 3:
            choices = [("Dark", "dark")]
        elif animals == 2:
            choices = [("Dark", "dark"), ("Dark + White", "darkWhite")]
        else:
            choices = [("Dark", "dark"), ("White", "white")]
        self._rf_coat_combo.blockSignals(True)
        self._rf_coat_combo.clear()
        for label, value in choices:
            self._rf_coat_combo.addItem(label, value)
        index = self._rf_coat_combo.findData(current)
        self._rf_coat_combo.setCurrentIndex(index if index >= 0 else 0)
        self._rf_coat_combo.blockSignals(False)
        self._rf_model_hint()

    def _rf_inference_changed(self) -> None:
        self._rf_update_coat_choices()
        self._rf_model_hint()
        self._config.set("rodentflow_live_animals", int(self._rf_animals_spin.value()))
        self._config.set("rodentflow_live_coat",
                         self._rf_coat_combo.currentData() or "dark")
        self._config.save()

    def _rf_model_hint(self) -> None:
        animals = int(self._rf_animals_spin.value()) if hasattr(
            self, "_rf_animals_spin") else 1
        coat = str(self._rf_coat_combo.currentData() or "dark") if hasattr(
            self, "_rf_coat_combo") else "dark"
        if animals >= 3:
            prefix = "GroupPose6"
        elif animals == 2:
            prefix = "MousePose6DyadBW" if coat == "darkWhite" else "MousePose6Dyad"
        else:
            prefix = "WhiteMousePose6" if coat == "white" else "MousePose6"
        filename = next((name for key, name in MODEL_FILES if key == prefix), "")
        self._rf_model_label.setText(f"Model: {filename or '-'}")

    def _rf_calibrate(self) -> None:
        if not self._rf_ensure_catalogue():
            return
        task = self._rf_task_combo.currentData()
        if not task:
            return
        frame = self._grab_snapshot()
        if frame is None:
            QMessageBox.warning(self, "No camera frame",
                                "Start a preview or connect the camera first.")
            return
        inference = {
            "stride": int(self._rf_stride_spin.value()),
            "grayscale": bool(self._rf_gray_check.isChecked()),
            "animalCount": int(self._rf_animals_spin.value()),
            "startTime": 0, "endTime": 0,
            "region": "arena", "arenaMargin": 0.12,
            "coat": str(self._rf_coat_combo.currentData() or "dark"),
        }
        dialog = RodentFlowCalibrationDialog(
            self._rf_engine, frame, task=str(task),
            phase=str(self._rf_phase_combo.currentData() or ""),
            animals=int(self._rf_animals_spin.value()),
            coat=str(self._rf_coat_combo.currentData() or "dark"),
            session=self._rf_session, inference=inference, parent=self)
        if not dialog.exec_():
            return
        payload = dialog.result_payload()
        if not payload.get("calibration"):
            return
        self._rf_session = payload
        ppc = payload.get("pixels_per_cm")
        objects = ""
        if payload.get("task") == "novel_object_recognition":
            objects = " | objects: {} (novel {})".format(
                payload.get("object_count") or 2,
                payload.get("novel_object") or "B")
        elif payload.get("task") == "barnes_maze":
            objects = " | holes: {}".format(
                (payload.get("params") or {}).get("holeCount", "?"))
        self._rf_cal_status.setText(
            "{} | {} | {}{}{}".format(
                payload.get("task"),
                (payload.get("calibration") or {}).get("kind"),
                "metric" if ppc else "pixel units",
                " | {:.2f} px/cm".format(ppc) if ppc else "",
                objects))
        path = self._rf_session_file()
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            self._config.set("rodentflow_live_session_path", path)
            self._config.save()
        except OSError as exc:
            self._append_log(f"Warning: could not save calibration: {exc}")

    def _rf_live_config(self):
        if self._rf_session is None:
            return None
        payload = self._rf_session
        params = payload.get("params") or {}
        object_radius = payload.get("object_radius")
        if object_radius is None:
            object_radius = params.get("objectRadius") or 2.5
        explore_margin = payload.get("explore_margin")
        if explore_margin is None:
            explore_margin = params.get("exploreMargin")
        if explore_margin is None:
            explore_margin = 2.0
        novel = payload.get("novel_object") or params.get("novelObject") or "B"
        models_dir = workspace_models_dir()
        if not os.path.isdir(models_dir):
            install = find_install()
            if install:
                models_dir = install["models_dir"]
        return RodentFlowLiveConfig(
            task=str(payload.get("task") or "open_field"),
            phase=str(payload.get("phase") or ""),
            animals=int(self._rf_animals_spin.value()),
            coat=str(self._rf_coat_combo.currentData() or "dark"),
            provider=str(self._rf_provider_combo.currentData() or "DML"),
            stride=int(self._rf_stride_spin.value()),
            grayscale=bool(self._rf_gray_check.isChecked()),
            calibration=payload.get("calibration"),
            params=payload.get("params"),
            zones=payload.get("zones") or [],
            pixels_per_cm=payload.get("pixels_per_cm"),
            region=payload.get("region"),
            model_dir=models_dir,
            object_count=int(payload.get("object_count") or 2),
            novel_object=str(novel),
            object_radius=float(object_radius),
            explore_margin=float(explore_margin),
        )

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose model", "", "Model files (*.pt *.onnx *.engine)")
        if path:
            path = portable_model_path(path)
            self._model_edit.setText(path)
            self._config.set("model_path", path)
            self._config.save()

    def _clear_live_results(self) -> None:
        self._traj_canvas.clear()
        self._heat_canvas.clear()
        self._table.setRowCount(0)
        self._table.setColumnCount(0)
        self._excel_btn.setEnabled(False)
        self._chart_btn.setEnabled(False)
        self._traj_color_btn.setEnabled(False)
        self._heat_cmap_combo.setEnabled(False)
        self._live_result_path = None
        self._live_frame_shape = None

    def _calibrate_live_roi(self) -> None:
        spec = self._live_spec
        if spec is None or not spec.calibrate_roi:
            return
        frame = self._grab_snapshot()
        if frame is None:
            QMessageBox.warning(
                self, "No frame", "Could not grab a frame from the camera.")
            return
        fd, png = tempfile.mkstemp(prefix="br_roi_", suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(png, frame)
            self._append_log(
                f"Opening ROI calibration on a live frame ({spec.id})…")
            payload = spec.calibrate_roi([png], self)
            if payload is None:
                self._append_log("ROI calibration cancelled.")
                return
            self._live_roi_payload = payload
            self._live_roi_ref = png
            self._roi_status.setText("Calibrated")
            self._append_log("ROI calibration complete (live).")
        finally:
            try:
                os.remove(png)
            except OSError:
                pass

    def _grab_snapshot(self) -> Optional[cv2.ndarray]:
        """One BGR frame from the selected camera (or the synthetic source).

        Grabs at the SAME configured resolution as ``_start_recording`` (and
        resizes to the exact recording size, mirroring RecordingThread._read_frame)
        so the calibrated ROI geometry matches the frames that get recorded —
        otherwise the ROI deforms/misaligns when the camera's native aspect
        ratio differs from the configured one.
        """
        width, height = _parse_resolution(self._res_combo.currentText())
        fps = _parse_fps(self._fps_combo.currentText())
        if self._test_source:
            return SyntheticFrameSource(
                width=width or 640, height=height or 480, fps=30.0)()
        cam = self._current_camera()
        if cam is None:
            return None
        # A running preview already holds the camera. Opening a second DSHOW
        # capture on the same device can fail outright or throw from cap.set
        # ("Unknown C++ exception from OpenCV code"), so reuse the frame the
        # preview is already showing — as long as it was opened with the
        # current resolution/fps (if the user changed either since starting
        # the preview, fall through and reopen at the new mode).
        if (self._preview_thread is not None
                and self._preview_thread.isRunning()
                and self._last_preview_frame is not None
                and self._preview_mode == (width, height, fps)):
            return self._last_preview_frame.copy()

        # No preview frame yet: temporarily release the device so our own
        # capture can open, then restart the preview afterwards.
        preview_was_running = (self._preview_thread is not None
                               and self._preview_thread.isRunning())
        if preview_was_running:
            if not self._stop_preview():
                return None
        try:
            cap = open_camera(cam["index"], width, height, fps)
            if cap is None:
                return None
            try:
                ok, frame = cap.read()
                if not ok or frame is None:
                    return None
                # Always use the camera's ACTUAL delivered size (not the
                # requested one) so the snapshot exactly matches what
                # recording captures — otherwise the ROI auto-fit runs on a
                # stretched image when the camera ignores the requested mode,
                # producing a non-standard cross.
                props = get_native_props(cap)
                width, height = props["width"], props["height"]
                if width > 0 and height > 0 and (
                        frame.shape[1] != width or frame.shape[0] != height):
                    frame = cv2.resize(frame, (width, height))
                return frame
            except Exception as exc:
                self._append_log(
                    f"Could not grab a frame from camera {cam['index']}: {exc}")
                return None
            finally:
                try:
                    cap.release()
                except Exception:
                    pass
        finally:
            if preview_was_running and self._thread is None:
                self._start_preview()

    def _release_camera(self) -> None:
        """Release any GUI-owned capture and clear the reference."""
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    # -- recording ----------------------------------------------------------

    def _browse_output_dir(self) -> None:
        start = self._dir_edit.text() or os.path.expanduser("~")
        chosen = QFileDialog.getExistingDirectory(self, "Choose output folder", start)
        if chosen:
            self._dir_edit.setText(chosen)

    def _make_filename(self, tag: Optional[str], now: datetime) -> str:
        prefix = (PARADIGM_LABELS.get(tag) or "REC").upper()
        return f"{prefix}_{now.strftime('%Y%m%d_%H%M%S')}.mp4"

    def _resolve_output_path(self) -> Optional[str]:
        out_dir = self._dir_edit.text().strip()
        if not out_dir:
            out_dir = self._config.output_dir
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as exc:
            self._append_log(f"Error: cannot create output folder: {exc}")
            return None
        now = datetime.now()
        path = os.path.join(out_dir, self._make_filename(self._tag_from_combo(), now))
        # Guard against same-second collisions.
        n = 1
        while os.path.exists(path):
            base, ext = os.path.splitext(path)
            path = f"{base}_{n}{ext}"
            n += 1
        return path

    @staticmethod
    def _rekey_live_payload(spec, payload, ref_path: str, out_path: str):
        """Re-key a per-path ROI payload to the output path.

        EPM's payload is an index-keyed triple (no path key) -> unchanged.
        OFT/Barnes/NOR calibrate on a snapshot whose path is the payload's
        only key; remap that entry to the recorded file's path so the live
        thread (and the offline Analyze tab) can look it up by video path.
        """
        if spec.id == "epm":
            return payload
        d = payload or {}
        if not d:
            return {}
        return {out_path: next(iter(d.values()))}

    def _save_live_roi(self, spec, payload, out_path: str) -> None:
        try:
            path = out_path + ROI_SUFFIX
            data = {"paradigm": spec.id, "roi": spec.roi_payload_to_dict(payload)}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self._append_log(f"Saved live ROI -> {os.path.basename(path)}")
        except Exception as exc:
            self._append_log(f"Could not save live ROI: {exc}")

    def _open_recording_capture(self, width: int, height: int, fps: float):
        """Open capture AFTER model warmup/calibration so no stale frames queue.

        Returns ``(cap, frame_source, width, height, fps)`` or None on failure.
        On real hardware ``self._cap`` holds ``cap`` until handed to the worker.
        """
        if self._test_source:
            if width <= 0:
                width = 640
            if height <= 0:
                height = 480
            if fps <= 0:
                fps = 30.0
            source = SyntheticFrameSource(width=width, height=height, fps=fps)
            self._release_camera()
            self._append_log(f"Synthetic source: {width}x{height} @ {fps:.0f} fps")
            return None, source, width, height, fps

        cam = self._current_camera()
        if cam is None:
            self._append_log("Error: no camera selected.")
            return None
        self._release_camera()
        cap = open_camera(cam["index"], width, height, fps)
        if cap is None:
            self._append_log(
                f"Error: cannot open camera {cam['index']}. "
                "It may be in use by another application.")
            return None
        self._cap = cap
        try:
            props = get_native_props(cap)
            if props["width"] > 0 and props["height"] > 0:
                if width <= 0 or height <= 0 or (
                        props["width"] != width or props["height"] != height):
                    # Camera didn't deliver the requested size — use its
                    # actual frame size so frames match ROI geometry.
                    width, height = props["width"], props["height"]
            if width <= 0 or height <= 0:
                width = props["width"] if props["width"] > 0 else 640
                height = props["height"] if props["height"] > 0 else 480
            width = max(2, int(width) - (int(width) % 2))
            height = max(2, int(height) - (int(height) % 2))
            if fps <= 0:
                fps = props["fps"] or 30.0
            if fps <= 0:
                fps = 30.0
            fourcc_note = f", {props['fourcc']}" if props.get("fourcc") else ""
            self._append_log(
                f"Camera {cam['index']} opened: {width}x{height} @ {fps:.0f} fps"
                f"{fourcc_note}")
            return cap, None, width, height, fps
        except Exception as exc:
            self._append_log(f"Error preparing camera {cam['index']}: {exc}")
            self._release_camera()
            return None

    def _start_recording(self) -> None:
        if self._thread is not None:
            return
        if self._preview_thread is not None and not self._stop_preview():
            self._append_log(
                "Cannot start recording until preview releases the camera.")
            return
        self._release_camera()
        if self._stop_timer is not None:
            self._stop_timer.stop()
            self._stop_timer = None
        self._pending_autostop_ms = None
        self._paused_autostop_remaining_ms = None
        self._stop_requested_ui = False
        self._in_shutdown = False

        out_path = self._resolve_output_path()
        if out_path is None:
            return
        self._output_path = out_path
        paradigm_tag = self._tag_from_combo()
        tag_live_spec = self._live_spec
        self._live_result = None
        self._clear_live_results()

        width, height = _parse_resolution(self._res_combo.currentText())
        fps = _parse_fps(self._fps_combo.currentText())

        if self._rf_mode:
            rf_config = self._resolve_rf_config()
            if rf_config is None:
                self._release_camera()
                return
            opened = self._open_recording_capture(width, height, fps)
            if opened is None:
                return
            cap, frame_source, width, height, fps = opened
            self._rf_begin(out_path, width, height, fps, frame_source,
                           video_capture=cap, rf_config=rf_config)
            return

        # Resolve live analysis (model preloaded + warmed + ROI calibrated)
        # BEFORE opening the camera, so the camera never sits unread buffering
        # stale pre-start frames during model load/warmup.
        live_spec = self._live_spec
        payload = None
        if live_spec is not None:
            model_path = resolve_model_path(self._model_edit.text().strip())
            if not model_path or not os.path.isfile(model_path):
                self._append_log(
                    f"Warning: no valid model for {live_spec.name}. "
                    "Recording without live analysis.")
                live_spec = None
            elif self._live_roi_payload is None:
                QMessageBox.information(
                    self, "ROI required",
                    "Calibrate the ROI first — or pick 'None (record only)' "
                    "to record without live analysis.")
                self._release_camera()
                return
            else:
                self._status_label.setText(
                    f"Loading model ({live_spec.abbr})…")
                QApplication.processEvents()
                try:
                    self._model = get_model(model_path)
                except Exception as exc:
                    self._append_log(
                        f"Warning: could not load model ({exc}). "
                        "Recording without live analysis.")
                    live_spec = None
                else:
                    warmup_model(self._model, (height or 480, width or 640),
                                 self._conf_spin.value())
                    payload = self._rekey_live_payload(
                        live_spec, self._live_roi_payload,
                        self._live_roi_ref, out_path)
                    self._save_live_roi(live_spec, payload, out_path)

        opened = self._open_recording_capture(width, height, fps)
        if opened is None:
            self._release_camera()
            return
        cap, frame_source, width, height, fps = opened

        self._paused = False
        self._had_error = False
        self._output_duration = 0.0

        if live_spec is not None:
            self._thread = LiveAnalysisThread(
                video_capture=cap, output_path=out_path,
                width=width, height=height, fps=fps,
                spec=live_spec, roi_payload=payload,
                model=self._model,
                confidence=self._conf_spin.value(),
                detection_stride=self._stride_spin.value(),
                frame_source=frame_source,
                arduino=self._arduino_option(), parent=self)
            self._thread.metrics_ready.connect(self._on_live_metrics)
            self._thread.session_finished.connect(self._on_session_finished)
        else:
            self._thread = RecordingThread(
                video_capture=cap, output_path=out_path,
                width=width, height=height, fps=fps,
                frame_source=frame_source,
                arduino=self._arduino_option(), parent=self)
        # Ownership of cap (and its release) belongs to the worker now.
        self._cap = None
        self._wire_recording_thread(self._thread, out_path, width, height, fps,
                                    live_spec, payload,
                                    paradigm_tag=paradigm_tag)
        self._active_session["offer_analyze"] = (
            tag_live_spec is None and live_spec is None)
        self._thread.start()

    def _wire_recording_thread(self, thread, out_path: str, width: int, height: int,
                               fps: float, live_spec, payload,
                               paradigm_tag, rf_mode: bool = False) -> None:
        self._active_session = {
            "thread": thread,
            "path": out_path,
            "width": width,
            "height": height,
            "fps": fps,
            "live_spec": live_spec,
            "roi_payload": payload,
            "paradigm": paradigm_tag,
            "rf_mode": rf_mode,
            "finalized": False,
        }
        thread.preview_frame.connect(self._preview.set_frame)
        thread.frame_written.connect(self._on_frame_written)
        thread.state_changed.connect(self._on_state_changed)
        thread.log.connect(self._append_log)
        thread.error.connect(self._on_error)
        thread.low_disk.connect(self._on_low_disk)
        thread.finished.connect(
            partial(self._on_thread_finished, thread_obj=thread))

        # Auto-stop countdown starts when worker reports 'recording' (after
        # pre-roll/writer open), so requested duration = active recording time.
        if self._autostop_check.isChecked():
            t = self._duration_edit.time()
            duration_ms = (t.hour() * 3600 + t.minute() * 60 + t.second()) * 1000
            if duration_ms > 0:
                self._pending_autostop_ms = duration_ms
                self._append_log(
                    f"Auto-stop in {format_duration(duration_ms / 1000.0)}.")

    def _resolve_rf_config(self):
        config = self._rf_live_config()
        if config is None:
            self._rf_calibrate()
            config = self._rf_live_config()
        if config is None:
            QMessageBox.information(
                self, "Calibration required",
                "Calibrate the RodentFlow task/arena first.")
            return None
        if not config.calibration:
            QMessageBox.information(
                self, "Calibration required",
                "The RodentFlow setup has no calibration.")
            return None
        return config

    def _rf_begin(self, out_path: str, width: int, height: int, fps: float,
                  frame_source, video_capture=None, rf_config=None) -> None:
        config = rf_config if rf_config is not None else self._resolve_rf_config()
        if config is None:
            self._release_camera()
            if video_capture is not None:
                try:
                    video_capture.release()
                except Exception:
                    pass
            return

        # Keep a copy of the calibration next to the video for reproducibility.
        stem, _ = os.path.splitext(out_path)
        try:
            with open(stem + ".rodentflow_session.json", "w",
                      encoding="utf-8") as handle:
                json.dump({
                    "task": config.task, "phase": config.phase,
                    "calibration": config.calibration, "params": config.params,
                    "object_count": config.object_count,
                    "novel_object": config.novel_object,
                    "object_radius": config.object_radius,
                    "explore_margin": config.explore_margin,
                    "inference": config.settings(),
                }, handle, ensure_ascii=False, indent=2)
        except OSError:
            pass

        for key, value in (
                ("rodentflow_live_provider",
                 str(self._rf_provider_combo.currentData() or "DML")),
                ("rodentflow_live_stride", int(self._rf_stride_spin.value())),
                ("rodentflow_live_grayscale", bool(self._rf_gray_check.isChecked()))):
            self._config.set(key, value)
        self._config.save()

        self._paused = False
        self._had_error = False
        self._output_duration = 0.0
        self._status_label.setText("Loading RodentFlow model…")
        self._rf_metrics_label.setText("—")
        self._rf_backend_label.setText("Backend: starting…")
        self._rf_backend_label.setStyleSheet(
            f"color: {COLORS['text_secondary']};")

        self._thread = RodentFlowLiveThread(
            video_capture=video_capture, output_path=out_path,
            width=width, height=height, fps=fps, config=config,
            frame_source=frame_source,
            arduino=self._arduino_option(), parent=self)
        self._thread.metrics_ready.connect(self._on_rf_metrics)
        self._thread.backend_ready.connect(self._on_rf_backend)
        self._thread.session_finished.connect(self._on_session_finished)
        self._cap = None
        self._wire_recording_thread(self._thread, out_path, width, height, fps,
                                    None, None, "rodentflow", rf_mode=True)
        self._thread.start()

    def _on_rf_metrics(self, metrics: dict) -> None:
        try:
            self._rf_metrics_label.setText(
                "\n".join(f"{key}: {value}" for key, value in metrics.items()))
        except Exception:
            pass

    def _on_rf_backend(self, label: str) -> None:
        self._rf_backend_label.setText("Backend: {}".format(label))
        color = COLORS["success"] if "GPU" in label else COLORS["warning"]
        self._rf_backend_label.setStyleSheet(f"color: {color};")

    def _rf_provider_changed(self) -> None:
        if not hasattr(self, "_rf_backend_label"):
            return
        self._rf_backend_label.setText(
            "Backend: {} (set on start)".format(
                self._rf_provider_combo.currentText()))
        self._rf_backend_label.setStyleSheet(
            f"color: {COLORS['text_secondary']};")

    def _toggle_pause(self) -> None:
        if self._thread is None:
            return
        if self._paused:
            self._thread.resume()
            self._paused = False
            self._pause_btn.setText("Pause")
            self._append_log("Recording resumed.")
            if self._paused_autostop_remaining_ms:
                if self._stop_timer is None:
                    self._stop_timer = QTimer(self)
                    self._stop_timer.setSingleShot(True)
                    self._stop_timer.timeout.connect(self._stop_recording)
                self._stop_timer.start(self._paused_autostop_remaining_ms)
            self._paused_autostop_remaining_ms = None
        else:
            self._thread.pause()
            self._paused = True
            self._pause_btn.setText("Resume")
            self._append_log("Recording paused.")
            if self._stop_timer is not None and self._stop_timer.isActive():
                self._paused_autostop_remaining_ms = max(
                    1, self._stop_timer.remainingTime())
                self._stop_timer.stop()

    def _stop_recording(self) -> None:
        if self._thread is None:
            return
        self._stop_requested_ui = True
        self._pending_autostop_ms = None
        self._paused_autostop_remaining_ms = None
        if self._stop_timer is not None:
            self._stop_timer.stop()
            self._stop_timer = None
        self._append_log("Stopping recording…")
        self._stop_btn.setEnabled(False)
        self._record_btn.setEnabled(False)
        self._thread.stop()

    # -- thread slots -------------------------------------------------------

    def _on_frame_written(self, count: int) -> None:
        fps = max(self._thread_fps(), 1.0)
        shown = count / fps
        if self._thread is not None:
            active = float(getattr(self._thread, "elapsed_sec", 0.0) or 0.0)
            if active > 0:
                shown = active
        self._output_duration = shown
        text = (f"Recording… {count} frames "
                f"({format_duration(shown)})")
        if self._stop_timer is not None and self._stop_timer.isActive():
            text += f" — stop in {format_duration(self._stop_timer.remainingTime() / 1000.0)}"
        self._status_label.setText(text)

    def _thread_fps(self) -> float:
        t = self._thread
        if t is None and self._active_session is not None:
            t = self._active_session.get("thread")
        return float(getattr(t, "fps", 30.0) or 30.0)

    def _on_state_changed(self, state: str) -> None:
        if state == "recording":
            self._record_btn.setEnabled(False)
            self._pause_btn.setEnabled(True)
            self._stop_btn.setEnabled(not self._stop_requested_ui)
            if hasattr(self, "_rf_calibrate_btn"):
                self._rf_calibrate_btn.setEnabled(False)
            self._status_label.setText("Recording…")
            # Start the auto-stop countdown now that writer + capture are up,
            # unless user already pressed Stop during startup.
            if self._pending_autostop_ms and not self._stop_requested_ui:
                duration_ms = self._pending_autostop_ms
                self._pending_autostop_ms = None
                if self._stop_timer is not None:
                    self._stop_timer.stop()
                self._stop_timer = QTimer(self)
                self._stop_timer.setSingleShot(True)
                self._stop_timer.timeout.connect(self._stop_recording)
                self._stop_timer.start(duration_ms)
            elif self._stop_requested_ui:
                self._pending_autostop_ms = None

    def _on_error(self, message: str) -> None:
        self._had_error = True
        self._append_log(f"Error: {message}")
        self._status_label.setText("Recording stopped with error (partial file).")

    def _on_low_disk(self, message: str) -> None:
        self._append_log(f"Warning: {message}")
        self._status_label.setText(f"Low disk warning: {message}")

    def _on_live_metrics(self, metrics: dict) -> None:
        # Qt slots must never raise; this one only formats text.
        try:
            lines = [f"{k}: {v}" for k, v in metrics.items()]
            self._metrics_label.setText("\n".join(lines))
        except Exception:
            pass

    def _on_session_finished(self, result, video_path: str) -> None:
        # Qt slots must never raise: PyQt turns an uncaught exception into a
        # qFatal -> abort, killing the whole app. Guard the body and report.
        try:
            s = self._active_session or {}
            if s.get("rf_mode", self._rf_mode):
                self._finalize_rf_result(result, video_path)
            else:
                self._finalize_live_result(result, video_path)
        except Exception as exc:
            import traceback
            self._append_log(f"Error rendering live results: {exc}")
            self._append_log(traceback.format_exc())

    def _finalize_rf_result(self, result, video_path: str) -> None:
        self._live_result = result
        self._live_result_path = video_path
        self._live_spec = None
        self._live_frame_shape = None
        self._redraw_live_plots()
        self._populate_live_table(result.summary_row())
        self._excel_btn.setEnabled(True)
        self._chart_btn.setEnabled(True)
        self._traj_color_btn.setEnabled(True)
        self._heat_cmap_combo.setEnabled(True)
        self._append_log(
            "RodentFlow analysis complete: {} metrics, {} frames. "
            "Run folder: {}".format(
                len(result.metrics), len(result.frames), result.run_dir))
        if self._rf_session and (self._rf_session.get("task") ==
                                 "novel_object_recognition"):
            self._append_log(
                "RodentFlow full metrics cover A/B only; live objects: {} "
                "({}).".format(
                    self._rf_session.get("object_count") or 2,
                    os.path.join(result.run_dir, "rodentflow_objects.csv")))
        self._status_label.setText("Recording saved — RodentFlow analysis done.")

    def _finalize_live_result(self, result, video_path: str) -> None:
        self._live_result = result
        self._live_result_path = video_path
        s = self._active_session or {}
        spec = s.get("live_spec") or self._live_spec
        if spec is None:
            return
        frame_shape = None
        if self._thread is not None:
            frame_shape = (self._thread.height, self._thread.width)
        self._live_frame_shape = frame_shape
        self._redraw_live_plots()
        positions = spec.positions_of(result)
        self._populate_live_table(spec.summary_row(result))
        self._write_events_csv(spec, result, video_path)
        self._excel_btn.setEnabled(True)
        self._chart_btn.setEnabled(True)
        self._traj_color_btn.setEnabled(True)
        self._heat_cmap_combo.setEnabled(True)
        self._append_log(
            f"Live analysis complete: {len(positions)} detections.")
        self._status_label.setText("Recording saved — live analysis done.")

    def _write_events_csv(self, spec, result, video_path: str) -> None:
        """Write ``<video>.events.csv`` when the paradigm produces events (NOR).

        Fully guarded: exporting the event sidecar must never break result
        rendering, which is the reason the user is looking at this tab.
        """
        if spec.events_of is None or spec.events_header is None or result is None:
            return
        try:
            events = spec.events_of(result)
        except Exception as exc:
            self._append_log(f"Could not derive session events: {exc}")
            return
        if not events:
            self._append_log("No exploration events recorded.")
            return
        stem, _ = os.path.splitext(video_path)
        path = stem + EVENTS_SUFFIX
        try:
            write_rows_csv(path, spec.events_header,
                           rows_from_dicts(events, spec.events_header))
        except Exception as exc:
            self._append_log(f"Could not write events CSV: {exc}")
            return
        self._append_log(
            f"Events exported -> {os.path.basename(path)} ({len(events)} rows)")

    def _redraw_live_plots(self) -> None:
        """Re-render the trajectory/heatmap canvases with the current colors.

        Guarded: called from Qt slots (color changes) after a session finished.
        """
        try:
            if self._rf_mode:
                if self._live_result is None:
                    return
                positions = self._live_result.positions
                draw_trajectory(
                    self._traj_canvas, positions, line_color=self._traj_color,
                    title="RodentFlow — Trajectory")
                draw_heatmap(
                    self._heat_canvas, positions, colormap=self._heat_cmap,
                    title="RodentFlow — Heatmap")
                return
            if self._live_result is None or self._live_spec is None:
                return
            spec = self._live_spec
            path = self._live_result_path or ""
            frame_shape = self._live_frame_shape
            positions = spec.positions_of(self._live_result)
            zones = spec.display_zones(
                self._live_roi_payload, path, [path], frame_shape) \
                if frame_shape else []
            draw_trajectory(self._traj_canvas, positions, zones=zones,
                            line_color=self._traj_color,
                            title=f"{spec.abbr} — Trajectory")
            draw_heatmap(self._heat_canvas, positions, zones=zones,
                         colormap=self._heat_cmap,
                         mask_to_zones=zones and spec.id in ("epm", "barnes"),
                         title=f"{spec.abbr} — Heatmap")
        except Exception as exc:
            import traceback
            self._append_log(f"Error redrawing live plots: {exc}")
            self._append_log(traceback.format_exc())

    def _pick_traj_color(self) -> None:
        color = QColorDialog.getColor(
            QColor(self._traj_color), self, "Trajectory line color")
        if color.isValid():
            self._traj_color = color.name()
            self._update_traj_color_btn()
            self._redraw_live_plots()

    def _on_heat_cmap_changed(self, text: str) -> None:
        self._heat_cmap = text or 'viridis'
        self._redraw_live_plots()

    def _update_traj_color_btn(self) -> None:
        self._traj_color_btn.setText(self._traj_color)
        self._traj_color_btn.setStyleSheet(
            f"border: 1px solid #94a3b8; border-left: 8px solid {self._traj_color};")

    def _populate_live_table(self, row: dict) -> None:
        columns = list(row.keys())
        self._table.setColumnCount(len(columns))
        self._table.setHorizontalHeaderLabels(columns)
        self._table.setRowCount(1)
        for col, key in enumerate(columns):
            self._table.setItem(0, col, QTableWidgetItem(str(row.get(key, ""))))
        self._table.resizeColumnsToContents()

    def _on_thread_finished(self, thread_obj=None) -> None:
        # Qt slots must never raise: PyQt turns an uncaught exception into a
        # qFatal -> abort, killing the whole app. Guard the body and report.
        try:
            # Ignore stale 'finished' from an earlier thread (e.g. delivered
            # inside a nested modal dialog loop after a new session started).
            if thread_obj is not None and thread_obj is not self._thread:
                return
            self._finalize_recording()
        except Exception as exc:
            import traceback
            self._append_log(f"Error finalizing recording: {exc}")
            self._append_log(traceback.format_exc())

    def _finalize_recording(self) -> None:
        s = self._active_session or {}
        if s.get("finalized"):
            return
        s["finalized"] = True

        self._pending_autostop_ms = None
        self._paused_autostop_remaining_ms = None
        self._stop_requested_ui = False
        if self._stop_timer is not None:
            self._stop_timer.stop()
            self._stop_timer = None
        self._record_btn.setEnabled(True)
        self._pause_btn.setEnabled(False)
        self._stop_btn.setEnabled(False)
        if hasattr(self, "_rf_calibrate_btn"):
            self._rf_calibrate_btn.setEnabled(True)
        self._pause_btn.setText("Pause")
        self._paused = False

        thread_obj = s.get("thread") or self._thread
        path = s.get("path") or self._output_path
        frames_written = int(getattr(thread_obj, "frames_written", 0) or 0)
        info = probe_video(path) if path else probe_video("")

        if (frames_written > 0 and info["opened"]
                and info["frame_count"] > 0 and info["width"] > 0
                and info["height"] > 0 and info["size_bytes"] > 0):
            duration_sec = info["duration_sec"] or (
                info["frame_count"] / info["fps"] if info["fps"] > 0 else 0.0)
            fps_val = info["fps"] or self._thread_fps()
            self._output_duration = duration_sec
            status = STATUS_PARTIAL if self._had_error else "ok"
            self._library.register_recording(
                path,
                paradigm=s.get("paradigm", self._tag_from_combo()),
                duration_sec=duration_sec,
                fps=fps_val,
                width=info["width"],
                height=info["height"],
                size_bytes=info["size_bytes"], status=status)
            self._append_log(
                f"Saved: {path} ({duration_sec:.2f}s video, {info['frame_count']} "
                f"frames @ {fps_val:.2f} fps, codec {info.get('fourcc') or '-'})")
            if self._had_error:
                self._status_label.setText(
                    "Recording ended early — partial video saved and playable.")
            else:
                self._status_label.setText("Recording saved.")

            # Only offer the offline Analyze tab when no live analysis ran
            # (its results are already shown in-tab), and never mid-shutdown.
            if (not self._had_error and not self._in_shutdown
                    and s.get("offer_analyze",
                              s.get("live_spec") is None and not s.get("rf_mode"))
                    and self._config.get("ask_analyze_after_record")):
                self.analyze_requested.emit([path])
        else:
            self._append_log(
                f"Recording produced no playable video to register "
                f"({path}, frames written: {frames_written}, "
                f"file size: {info.get('size_bytes', 0)} bytes).")
            if self._had_error:
                self._status_label.setText(
                    "Recording stopped with error — no video frames saved.")
            else:
                self._status_label.setText(
                    "Recording stopped before any frames were written.")

        self._thread = None
        self._release_camera()

    # -- export -------------------------------------------------------------

    def _export_live_excel(self) -> None:
        if self._rf_mode:
            if self._live_result is None:
                return
            out_dir = self._config.get("export_dir") or ""
            default_path = os.path.join(
                out_dir or os.path.expanduser("~"),
                default_filename("RodentFlow"))
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Excel", default_path, "Excel files (*.xlsx)")
            if not path:
                return
            try:
                save = export_batch_excel(
                    path, [self._live_result.summary_row()],
                    per_video_trajectories={
                        self._live_result.video_name:
                            self._live_result.trajectory_dataframe()})
                self._append_log(f"Excel exported -> {save}")
            except Exception as exc:
                QMessageBox.critical(self, "Export failed", str(exc))
            return
        if self._live_result is None or self._live_spec is None:
            return
        spec = self._live_spec
        out_dir = self._config.get("export_dir") or ""
        default_path = os.path.join(
            out_dir or os.path.expanduser("~"),
            default_filename(spec.export_prefix))
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Excel", default_path, "Excel files (*.xlsx)")
        if not path:
            return
        try:
            save = export_batch_excel(
                path, [spec.summary_row(self._live_result)],
                per_video_trajectories={
                    self._live_result.video_name:
                        spec.trajectory_df(self._live_result)})
            self._append_log(f"Excel exported -> {save}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def _export_live_charts(self) -> None:
        if self._live_result is None:
            return
        out_dir = QFileDialog.getExistingDirectory(
            self, "Choose chart output folder", self._config.get("export_dir") or "")
        if not out_dir:
            return
        try:
            saved = export_charts(
                out_dir,
                {"Trajectory": self._traj_canvas,
                 "Heatmap": self._heat_canvas},
                fmt="pdf")
            for s in saved:
                self._append_log(f"Chart exported -> {os.path.basename(s)}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    # -- misc ---------------------------------------------------------------

    def _append_log(self, message: str) -> None:
        self._log.append(message)

    def shutdown(self) -> bool:
        """Stop any running recording/preview and finalize files (window close).

        Pumps Qt events while waiting so ``session_finished`` / ``finished``
        slots run (registering the video and writing sidecars) BEFORE the
        window and its child QThreads are destroyed.  Returns False if a
        thread refuses to stop — the caller must then keep the window open
        instead of destroying a running QThread (which corrupts MP4 moov).
        """
        self._in_shutdown = True
        if self._preview_thread is not None:
            if not self._stop_preview():
                self._in_shutdown = False
                return False

        thread = self._thread
        if thread is not None:
            if thread.isRunning():
                timeout_s = (60.0 if isinstance(thread, RodentFlowLiveThread)
                             else 30.0)
                self._stop_recording()
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    QApplication.processEvents()
                    if self._thread is None or not thread.isRunning():
                        break
                    thread.wait(50)
                # Deliver queued session_finished/finished signals.
                for _ in range(10):
                    QApplication.processEvents()
                    if self._thread is None:
                        break
            if thread.isRunning():
                self._append_log(
                    "Recording is still finalizing; close request postponed.")
                self._in_shutdown = False
                return False
            if self._thread is not None:
                # Thread finished but finished-slot not processed yet.
                self._finalize_recording()

        if self._stop_timer is not None:
            self._stop_timer.stop()
            self._stop_timer = None
        self._release_camera()
        self._destroy_arduino()
        clear_model_cache()
        return True
