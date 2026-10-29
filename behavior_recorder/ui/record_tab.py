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
from datetime import datetime
from typing import Optional

import cv2
from PyQt5.QtCore import QTime, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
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
from analysis.model_cache import clear_model_cache, get_model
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
from config import Config, FPS_OPTIONS, RESOLUTIONS
from export.chart_export import export_charts
from export.csv_export import rows_from_dicts, write_rows_csv
from export.excel_export import default_filename, export_batch_excel
from hardware.arduino_io import ArduinoIO
from library.library_store import LibraryStore
from library.session import PARADIGM_LABELS, STATUS_PARTIAL, format_duration
from theme import COLORS
from ui.analyze_tab import ROI_SUFFIX
from widgets.image_label import ScaledImageLabel
from widgets.plot_canvas import PlotCanvas, draw_heatmap, draw_trajectory

# Sidecar written next to the video when the paradigm produces exploration
# events (NOR). The per-frame timestamp log is <video>.timestamps.csv, written
# by the recording thread itself (see camera/session_log.py).
EVENTS_SUFFIX = ".events.csv"

# Paradigm choices for the Record tab; None = record only (no live analysis).
_LIVE_OPTIONS = [("None (record only)", None)] + \
                [(f"{spec.abbr} — {spec.name}", spec.id)
                 for spec in PARADIGM_REGISTRY]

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
        self._stop_timer: Optional[QTimer] = None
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
        left.addWidget(self._arduino_group())
        left.addWidget(self._live_group_box)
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
            "Keep camera open between recordings")
        self._keep_cam_check.setChecked(True)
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
        if self._preview_thread is not None and self._preview_thread.isRunning():
            self._stop_preview()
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
        if self._preview_thread is not None and self._preview_thread.isRunning():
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
        self._preview_thread.preview_frame.connect(self._preview.set_frame)
        self._preview_thread.error.connect(self._append_log)
        self._preview_thread.start()
        self._preview_btn.setText("Stop Preview")
        self._append_log("Preview started…")

    def _stop_preview(self) -> None:
        if self._preview_thread is not None:
            self._preview_thread.stop()
            self._preview_thread.wait(2000)
            self._preview_thread = None
        self._preview_btn.setText("Start Preview")

    # -- paradigm / live-analysis controls ---------------------------------

    def _tag_from_combo(self) -> Optional[str]:
        """Paradigm id, or None for record-only mode."""
        return self._tag_combo.currentData()

    def _on_paradigm_changed(self, _index: int) -> None:
        spec_id = self._tag_from_combo()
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
        cap = open_camera(cam["index"], width, height, fps)
        if cap is None:
            return None
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            # Always use the camera's ACTUAL delivered size (not the requested
            # one) so the snapshot exactly matches what recording captures —
            # otherwise the ROI auto-fit runs on a stretched image when the
            # camera ignores the requested mode, producing a non-standard cross.
            props = get_native_props(cap)
            width, height = props["width"], props["height"]
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            return frame
        finally:
            cap.release()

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
            data = {"paradigm": spec.id,
                    "videos": [os.path.basename(out_path)],
                    "roi": spec.roi_payload_to_dict(payload)}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self._append_log(f"Saved live ROI -> {os.path.basename(path)}")
        except Exception as exc:
            self._append_log(f"Could not save live ROI: {exc}")

    def _start_recording(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        # Free the camera for the recording thread (it opens its own capture).
        if self._preview_thread is not None and self._preview_thread.isRunning():
            self._stop_preview()
        self._stop_timer = None

        out_path = self._resolve_output_path()
        if out_path is None:
            return
        self._output_path = out_path
        self._live_result = None
        self._clear_live_results()

        width, height = _parse_resolution(self._res_combo.currentText())
        fps = _parse_fps(self._fps_combo.currentText())

        if self._test_source:
            # Synthetic source: fixed 640x480@30 unless overridden.
            if width <= 0:
                width = 640
            if height <= 0:
                height = 480
            if fps <= 0:
                fps = 30.0
            source = SyntheticFrameSource(width=width, height=height, fps=fps)
            self._cap = None
            frame_source = source
            self._append_log(
                f"Synthetic source: {width}x{height} @ {fps:.0f} fps")
        else:
            cam = self._current_camera()
            if cam is None:
                self._append_log("Error: no camera selected.")
                return
            self._cap = open_camera(cam["index"], width, height, fps)
            if self._cap is None:
                self._append_log(
                    f"Error: cannot open camera {cam['index']}. "
                    "It may be in use by another application.")
                return
            props = get_native_props(self._cap)
            if width <= 0 or height <= 0 or (
                    props["width"] != width or props["height"] != height):
                # Camera didn't deliver the requested mode — record at its
                # actual size so the frames match the calibration snapshot
                # exactly (no aspect-ratio stretch / ROI deformation).
                width, height = props["width"], props["height"]
            if fps <= 0:
                fps = props["fps"] or 30.0
            frame_source = None
            self._append_log(
                f"Camera {cam['index']} opened: {width}x{height} @ {fps:.0f} fps")

        if fps <= 0:
            fps = 30.0

        # Resolve live analysis: model preloaded + ROI calibrated -> analyze.
        live_spec = self._live_spec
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
                return
            else:
                # Preload (or reuse cached) model before recording begins.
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
                    payload = self._rekey_live_payload(
                        live_spec, self._live_roi_payload,
                        self._live_roi_ref, out_path)
                    self._save_live_roi(live_spec, payload, out_path)

        self._paused = False
        self._had_error = False
        self._output_duration = 0.0

        if live_spec is not None:
            self._thread = LiveAnalysisThread(
                video_capture=self._cap, output_path=out_path,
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
                video_capture=self._cap, output_path=out_path,
                width=width, height=height, fps=fps,
                frame_source=frame_source,
                arduino=self._arduino_option(), parent=self)
        self._thread.preview_frame.connect(self._preview.set_frame)
        self._thread.frame_written.connect(self._on_frame_written)
        self._thread.state_changed.connect(self._on_state_changed)
        self._thread.log.connect(self._append_log)
        self._thread.error.connect(self._on_error)
        self._thread.low_disk.connect(self._on_low_disk)
        self._thread.finished.connect(self._on_thread_finished)

        # Timed auto-stop: stop the recording cleanly after the set duration.
        if self._autostop_check.isChecked():
            t = self._duration_edit.time()
            duration_ms = (t.hour() * 3600 + t.minute() * 60 + t.second()) * 1000
            if duration_ms > 0:
                self._stop_timer = QTimer(self)
                self._stop_timer.setSingleShot(True)
                self._stop_timer.timeout.connect(self._stop_recording)
                self._stop_timer.start(duration_ms)
                self._append_log(
                    f"Auto-stop in {format_duration(duration_ms / 1000.0)}.")

        self._thread.start()

    def _toggle_pause(self) -> None:
        if self._thread is None:
            return
        if self._paused:
            self._thread.resume()
            self._paused = False
            self._pause_btn.setText("Pause")
            self._append_log("Recording resumed.")
        else:
            self._thread.pause()
            self._paused = True
            self._pause_btn.setText("Resume")
            self._append_log("Recording paused.")

    def _stop_recording(self) -> None:
        if self._thread is None:
            return
        if self._stop_timer is not None:
            self._stop_timer.stop()
            self._stop_timer = None
        self._append_log("Stopping recording…")
        self._stop_btn.setEnabled(False)
        self._record_btn.setEnabled(False)
        self._thread.stop()

    # -- thread slots -------------------------------------------------------

    def _on_frame_written(self, count: int) -> None:
        self._output_duration = count / max(self._thread_fps(), 1.0)
        text = (f"Recording… {count} frames "
                f"({format_duration(self._output_duration)})")
        if self._stop_timer is not None and self._stop_timer.isActive():
            text += f" — stop in {format_duration(self._stop_timer.remainingTime() / 1000.0)}"
        self._status_label.setText(text)

    def _thread_fps(self) -> float:
        return float(getattr(self._thread, "fps", 30.0) or 30.0)

    def _on_state_changed(self, state: str) -> None:
        if state == "recording":
            self._record_btn.setEnabled(False)
            self._pause_btn.setEnabled(True)
            self._stop_btn.setEnabled(True)
            self._status_label.setText("Recording…")

    def _on_error(self, message: str) -> None:
        self._had_error = True
        self._append_log(f"Error: {message}")
        self._status_label.setText("Recording stopped with error (partial file).")

    def _on_low_disk(self, message: str) -> None:
        self._append_log(f"Warning: {message}")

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
            self._finalize_live_result(result, video_path)
        except Exception as exc:
            import traceback
            self._append_log(f"Error rendering live results: {exc}")
            self._append_log(traceback.format_exc())

    def _finalize_live_result(self, result, video_path: str) -> None:
        self._live_result = result
        self._live_result_path = video_path
        spec = self._live_spec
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

    def _on_thread_finished(self) -> None:
        # Qt slots must never raise: PyQt turns an uncaught exception into a
        # qFatal -> abort, killing the whole app. Guard the body and report.
        try:
            self._finalize_recording()
        except Exception as exc:
            import traceback
            self._append_log(f"Error finalizing recording: {exc}")
            self._append_log(traceback.format_exc())

    def _finalize_recording(self) -> None:
        if self._stop_timer is not None:
            self._stop_timer.stop()
            self._stop_timer = None
        self._record_btn.setEnabled(True)
        self._pause_btn.setEnabled(False)
        self._stop_btn.setEnabled(False)
        self._pause_btn.setText("Pause")
        self._paused = False
        if self._had_error:
            self._status_label.setText("Recording ended with an error.")
        else:
            self._status_label.setText("Recording saved.")

        # Register in the library.
        if self._output_path and os.path.isfile(self._output_path):
            size = os.path.getsize(self._output_path)
            status = STATUS_PARTIAL if self._had_error else "ok"
            self._library.register_recording(
                self._output_path,
                paradigm=self._tag_from_combo(),
                duration_sec=self._output_duration,
                fps=self._thread_fps(),
                width=getattr(self._thread, "width", 0),
                height=getattr(self._thread, "height", 0),
                size_bytes=size, status=status)
            self._append_log(f"Saved: {self._output_path}")

            # Only offer the offline Analyze tab when no live analysis ran
            # (its results are already shown in-tab).
            if (not self._had_error
                    and self._live_spec is None
                    and self._config.get("ask_analyze_after_record")):
                self.analyze_requested.emit([self._output_path])

        self._thread = None
        if self._cap is not None and not self._keep_cam_check.isChecked():
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    # -- export -------------------------------------------------------------

    def _export_live_excel(self) -> None:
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

    def shutdown(self) -> None:
        """Stop any running recording/preview (called on window close)."""
        if self._preview_thread is not None and self._preview_thread.isRunning():
            self._preview_thread.stop()
            self._preview_thread.wait(2000)
        if self._thread is not None and self._thread.isRunning():
            self._thread.stop()
            self._thread.wait(5000)
        if self._stop_timer is not None:
            self._stop_timer.stop()
            self._stop_timer = None
        self._destroy_arduino()
        clear_model_cache()
