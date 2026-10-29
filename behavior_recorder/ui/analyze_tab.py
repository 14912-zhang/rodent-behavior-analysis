# -*- coding: utf-8 -*-
"""Analyze tab: generic, paradigm-driven analysis UI.

One tab serves all four paradigms (EPM / OFT / Barnes / NOR). Everything
paradigm-specific lives in the :class:`~analysis.registry.ParadigmSpec`
callables; this widget only wires the uniform 6-signal worker contract
(progress / video_finished / all_finished / log / error / preview_frame) to
progress bar, preview, log, charts, and table.

Workflow: choose paradigm -> add videos -> pick model -> Calibrate ROI (or a
saved <video>.roi.json is reused) -> Start Analysis -> view Trajectory /
Heatmap / Data -> Export Excel / Charts.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from analysis.registry import (
    PARADIGM_REGISTRY,
    ParadigmSpec,
    portable_model_path,
    resolve_model_path,
)
from analysis.runner import ParadigmRunner
from config import Config
from export.chart_export import export_charts
from export.excel_export import default_filename, export_batch_excel
from theme import COLORS
from widgets.image_label import ScaledImageLabel
from widgets.plot_canvas import (
    PlotCanvas,
    draw_heatmap,
    draw_trajectory,
)

ROI_SUFFIX = ".roi.json"


def _first_frame(path: str):
    """Best-effort: first decodable frame of a video, or None."""
    cap = cv2.VideoCapture(path)
    try:
        frame = None
        for _ in range(30):
            ok, f = cap.read()
            if ok:
                frame = f
                break
        return frame
    finally:
        cap.release()


def _first_frame_shape(path: str):
    f = _first_frame(path)
    return (f.shape[0], f.shape[1]) if f is not None else None


class AnalyzeTab(QWidget):
    """The Analyze page: paradigm selection + video list + analysis controls."""

    def __init__(self, config: Config, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._video_paths: List[str] = []
        self._roi_payload = None
        self._runner: Optional[ParadigmRunner] = None
        self._summary_rows: List[dict] = []

        self._build_ui()
        self._select_paradigm(0)

    # -- UI ----------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([400, 640])
        layout.addWidget(splitter)

    def _build_left(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)

        # Paradigm.
        v.addWidget(self._group("Paradigm", self._paradigm_group()))
        # Videos.
        v.addWidget(self._group("Videos", self._videos_group()))
        # Model.
        v.addWidget(self._group("Detection Model", self._model_group()))
        # ROI.
        v.addWidget(self._group("ROI", self._roi_group()))
        # Parameters.
        v.addWidget(self._group("Parameters", self._params_group()))
        # Run.
        v.addWidget(self._group("Analysis", self._run_group()))
        # Log.
        self._log_view = QTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumHeight(150)
        v.addWidget(self._log_view)
        v.addStretch(1)
        return panel

    @staticmethod
    def _group(title: str, content: QWidget) -> QGroupBox:
        box = QGroupBox(title)
        box.setLayout(QVBoxLayout())
        box.layout().addWidget(content)
        return box

    def _paradigm_group(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self._paradigm_combo = QComboBox()
        for spec in PARADIGM_REGISTRY:
            self._paradigm_combo.addItem(f"{spec.abbr} — {spec.name}", spec.id)
        self._paradigm_combo.currentIndexChanged.connect(
            lambda i: self._select_paradigm(i))
        lay.addWidget(self._paradigm_combo)
        self._paradigm_desc = QLabel("")
        self._paradigm_desc.setWordWrap(True)
        self._paradigm_desc.setStyleSheet(
            f"color: {COLORS['text_secondary']}; font-size: 11px;")
        lay.addWidget(self._paradigm_desc)
        return w

    def _videos_group(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self._video_list = QListWidget()
        self._video_list.setMinimumHeight(90)
        lay.addWidget(self._video_list)
        row = QHBoxLayout()
        btn_add = QPushButton("Add Videos…")
        btn_add.clicked.connect(self._add_videos)
        row.addWidget(btn_add)
        btn_folder = QPushButton("Add Folder…")
        btn_folder.clicked.connect(self._add_folder)
        row.addWidget(btn_folder)
        btn_remove = QPushButton("Remove")
        btn_remove.clicked.connect(self._remove_selected)
        row.addWidget(btn_remove)
        btn_clear = QPushButton("Clear")
        btn_clear.clicked.connect(self._clear_videos)
        row.addWidget(btn_clear)
        lay.addLayout(row)
        return w

    def _model_group(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self._model_edit = QLineEdit()
        self._model_edit.setPlaceholderText("Path to a YOLO .pt model")
        row.addWidget(self._model_edit, 1)
        btn = QPushButton("Browse…")
        btn.clicked.connect(self._browse_model)
        row.addWidget(btn)
        lay.addLayout(row)
        return w

    def _roi_group(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self._calibrate_btn = QPushButton("Calibrate ROI…")
        self._calibrate_btn.setStyleSheet(
            f"background-color: {COLORS['warning']}; color: #0f172a;")
        self._calibrate_btn.clicked.connect(self._calibrate_roi)
        lay.addWidget(self._calibrate_btn)
        self._roi_status = QLabel("Not calibrated")
        self._roi_status.setStyleSheet(f"color: {COLORS['text_secondary']};")
        lay.addWidget(self._roi_status, 1)
        return w

    def _params_group(self) -> QWidget:
        w = QWidget()
        grid = QVBoxLayout(w)
        grid.setContentsMargins(0, 0, 0, 0)

        row = QHBoxLayout()
        row.addWidget(QLabel("Confidence:"))
        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.01, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(0.5)
        row.addWidget(self._conf_spin, 1)
        grid.addLayout(row)

        row = QHBoxLayout()
        self._range_check = QCheckBox("Time range (s):")
        row.addWidget(self._range_check)
        self._start_spin = QDoubleSpinBox()
        self._start_spin.setRange(0, 100000)
        self._start_spin.setValue(0)
        row.addWidget(self._start_spin, 1)
        row.addWidget(QLabel("to"))
        self._end_spin = QDoubleSpinBox()
        self._end_spin.setRange(0, 100000)
        self._end_spin.setValue(0)
        row.addWidget(self._end_spin, 1)
        grid.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Preview every:"))
        self._preview_spin = QSpinBox()
        self._preview_spin.setRange(1, 600)
        self._preview_spin.setValue(30)
        row.addWidget(self._preview_spin, 1)
        row.addWidget(QLabel("frames"))
        grid.addLayout(row)
        return w

    def _run_group(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self._start_btn = QPushButton("Start Analysis")
        self._start_btn.setStyleSheet(
            f"background-color: {COLORS['success']}; color: white;")
        self._start_btn.clicked.connect(self._start_analysis)
        row.addWidget(self._start_btn)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_analysis)
        row.addWidget(self._stop_btn)
        v.addLayout(row)
        self._progress = QProgressBar()
        self._progress.setValue(0)
        v.addWidget(self._progress)
        row2 = QHBoxLayout()
        self._excel_btn = QPushButton("Export Excel")
        self._excel_btn.setEnabled(False)
        self._excel_btn.clicked.connect(self._export_excel)
        row2.addWidget(self._excel_btn)
        self._chart_btn = QPushButton("Export Charts…")
        self._chart_btn.setEnabled(False)
        self._chart_btn.clicked.connect(self._export_charts)
        row2.addWidget(self._chart_btn)
        v.addLayout(row2)
        return w

    def _build_right(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)

        header = QHBoxLayout()
        header.addWidget(QLabel("Display video:"))
        self._display_combo = QComboBox()
        self._display_combo.currentIndexChanged.connect(
            lambda _i: self._redraw_display())
        header.addWidget(self._display_combo, 1)
        v.addLayout(header)

        self._tabs = QTabWidget()
        self._preview = ScaledImageLabel()
        self._preview.setAlignment(Qt.AlignCenter)
        self._preview.setMinimumSize(320, 240)
        self._preview.setStyleSheet(
            f"border: 1px solid {COLORS['border']}; background-color: #0b0f14;")
        self._tabs.addTab(self._preview, "Preview")

        self._traj_canvas = PlotCanvas()
        self._tabs.addTab(self._traj_canvas, "Trajectory")

        self._heat_canvas = PlotCanvas()
        self._tabs.addTab(self._heat_canvas, "Heatmap")

        self._table = QTableWidget(0, 0)
        self._tabs.addTab(self._table, "Data")

        v.addWidget(self._tabs, 1)
        return panel

    # -- paradigm / videos -------------------------------------------------

    def _select_paradigm(self, index: int) -> None:
        spec = PARADIGM_REGISTRY[index]
        self._spec = spec
        self._paradigm_desc.setText(spec.desc)
        self._roi_payload = None
        self._roi_status.setText("Not calibrated")
        self._conf_spin.setValue(spec.default_confidence)
        # Default model: the spec's bundled default, else keep the user's last.
        if spec.default_model:
            self._model_edit.setText(spec.default_model)
        elif not self._model_edit.text().strip():
            saved = self._config.get("model_path")
            if saved:
                self._model_edit.setText(saved)
        self._reset_results()
        self._update_ready()

    def set_videos(self, paths: List[str]) -> None:
        """Seed the video list from Record/Library (deduplicated)."""
        added = 0
        for p in paths:
            if p not in self._video_paths and os.path.isfile(p):
                self._video_paths.append(p)
                self._video_list.addItem(os.path.basename(p))
                added += 1
        if added:
            self._log(f"Added {added} video(s).")
            # Preview the first frame so the user sees what they loaded.
            first = _first_frame(self._video_paths[0])
            if first is not None:
                self._preview.set_frame(first)
            self._update_ready()

    def _add_videos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Add videos",
            self._config.get("output_dir") or "",
            "Video files (*.mp4 *.avi *.mkv *.mov)")
        if files:
            self.set_videos(files)

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Add folder of videos", self._config.get("output_dir") or "")
        if not folder:
            return
        paths = [os.path.join(folder, f) for f in os.listdir(folder)
                 if f.lower().endswith((".mp4", ".avi", ".mkv", ".mov"))]
        if paths:
            self.set_videos(paths)
        else:
            self._log("No video files found in the selected folder.")

    def _remove_selected(self) -> None:
        rows = sorted({i.row() for i in self._video_list.selectedIndexes()},
                      reverse=True)
        for row in rows:
            del self._video_paths[row]
            self._video_list.takeItem(row)
        self._roi_payload = None
        self._roi_status.setText("Not calibrated")
        self._reset_results()
        self._update_ready()

    def _clear_videos(self) -> None:
        self._video_paths = []
        self._video_list.clear()
        self._roi_payload = None
        self._roi_status.setText("Not calibrated")
        self._preview.clear_frame()
        self._reset_results()
        self._update_ready()

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose model", "", "Model files (*.pt *.onnx *.engine)")
        if path:
            path = portable_model_path(path)
            self._model_edit.setText(path)
            self._config.set("model_path", path)
            self._config.save()
            self._update_ready()

    # -- ROI ---------------------------------------------------------------

    def _roi_path_for(self, video_path: str) -> str:
        return video_path + ROI_SUFFIX

    def _save_roi(self) -> None:
        if not self._video_paths or self._roi_payload is None:
            return
        path = self._roi_path_for(self._video_paths[0])
        try:
            data = {"paradigm": self._spec.id,
                    "videos": [os.path.basename(p) for p in self._video_paths],
                    "roi": self._spec.roi_payload_to_dict(self._roi_payload)}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self._log(f"Saved ROI -> {os.path.basename(path)}")
        except Exception as exc:
            self._log(f"Could not save ROI: {exc}")

    def _try_load_roi(self) -> bool:
        if self._roi_payload is not None or not self._video_paths:
            return self._roi_payload is not None
        path = self._roi_path_for(self._video_paths[0])
        if not os.path.isfile(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("paradigm") != self._spec.id:
                return False
            saved_videos = data.get("videos")
            if saved_videos and saved_videos != [os.path.basename(p)
                                                 for p in self._video_paths]:
                # EPM stores its ROI keyed by list index, so a saved file from a
                # different/reordered batch would be applied to the wrong videos.
                self._log("Saved ROI was calibrated for a different video list - "
                          "calibrate the ROI for this batch.")
                return False
            self._roi_payload = self._spec.roi_payload_from_dict(data["roi"])
            self._roi_status.setText("Loaded from saved file")
            self._log(f"Loaded saved ROI from {os.path.basename(path)}")
            return True
        except Exception:
            return False

    def _calibrate_roi(self) -> None:
        if not self._video_paths:
            QMessageBox.information(self, "No videos",
                                    "Add at least one video before calibrating.")
            return
        if not self._spec.calibrate_roi:
            return
        self._log("Opening ROI calibration…")
        payload = self._spec.calibrate_roi(self._video_paths, self)
        if payload is None:
            self._log("ROI calibration cancelled.")
            return
        self._roi_payload = payload
        self._roi_status.setText("Calibrated")
        self._log("ROI calibration complete.")
        self._save_roi()
        self._update_ready()

    # -- analysis ----------------------------------------------------------

    def _time_range(self):
        if not self._range_check.isChecked():
            return None
        return (self._start_spin.value(), self._end_spin.value())

    def _check_ready(self) -> bool:
        model = resolve_model_path(self._model_edit.text().strip())
        if not model or not os.path.isfile(model):
            return False
        if not self._video_paths:
            return False
        if self._roi_payload is None:
            return False
        return True

    def _update_ready(self) -> None:
        self._start_btn.setEnabled(
            not (self._runner is not None and self._runner.is_running())
            and self._check_ready())

    def _start_analysis(self) -> None:
        if self._runner is not None and self._runner.is_running():
            return
        model = resolve_model_path(self._model_edit.text().strip())
        if not model or not os.path.isfile(model):
            QMessageBox.warning(self, "Model missing",
                                "Select a valid YOLO model file first.")
            return
        if not self._video_paths:
            QMessageBox.warning(self, "No videos", "Add at least one video.")
            return
        if self._roi_payload is None and not self._try_load_roi():
            QMessageBox.warning(
                self, "ROI not calibrated",
                "Calibrate the ROI first (or a saved <video>.roi.json is "
                "required to reuse a previous calibration).")
            return

        self._reset_results()
        runner = ParadigmRunner(
            self._spec, self._video_paths, model, self._roi_payload,
            confidence=self._conf_spin.value(),
            time_range=self._time_range(),
            preview_interval=self._preview_spin.value(), parent=self)
        self._runner = runner

        w = runner.worker
        w.progress.connect(self._on_progress)
        w.video_finished.connect(self._on_video_finished)
        w.all_finished.connect(self._on_all_finished)
        w.log.connect(self._log)
        w.error.connect(self._on_error)
        w.preview_frame.connect(self._on_preview)
        w.finished.connect(self._on_worker_finished)

        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._progress.setValue(0)
        self._log(f"Starting {self._spec.name} analysis on "
                  f"{len(self._video_paths)} video(s)…")
        runner.start()

    def _stop_analysis(self) -> None:
        if self._runner is not None:
            self._runner.stop()
            self._log("Analysis stop requested…")

    def _reset_results(self) -> None:
        self._summary_rows = []
        self._display_combo.clear()
        self._table.setRowCount(0)
        self._table.setColumnCount(0)
        self._excel_btn.setEnabled(False)
        self._chart_btn.setEnabled(False)
        self._traj_canvas.clear()
        self._heat_canvas.clear()

    # -- worker slots ------------------------------------------------------

    def _on_progress(self, percent: int, _video_name: str) -> None:
        self._progress.setValue(percent)

    def _on_video_finished(self, _result, video_path: str) -> None:
        self._log(f"Finished: {os.path.basename(video_path)}")

    def _on_all_finished(self) -> None:
        # Qt slots must never raise (PyQt turns an uncaught exception into
        # qFatal -> abort). Guard the post-analysis bookkeeping.
        try:
            self._finalize_analysis()
        except Exception as exc:
            import traceback
            self._log(f"Error finalizing analysis: {exc}")
            self._log(traceback.format_exc())

    def _finalize_analysis(self) -> None:
        if self._runner is None:
            return
        self._summary_rows = self._runner.summary_rows()
        # Populate the display-video selector from completed results.
        self._display_combo.blockSignals(True)
        self._display_combo.clear()
        for r in self._runner.completed_results():
            self._display_combo.addItem(r.video_name, r.video_path)
        self._display_combo.blockSignals(False)
        if self._display_combo.count():
            self._display_combo.setCurrentIndex(0)
        self._populate_table()
        self._redraw_display()
        self._excel_btn.setEnabled(True)
        self._chart_btn.setEnabled(True)
        self._log(f"Analysis complete: {len(self._summary_rows)} video(s).")

    def _on_error(self, message: str) -> None:
        self._log(f"Error: {message}")

    def _on_preview(self, frame, _video_name: str, _frame_id: int) -> None:
        self._preview.set_frame(frame)

    def _on_worker_finished(self) -> None:
        self._stop_btn.setEnabled(False)
        self._update_ready()

    # -- display -----------------------------------------------------------

    def _current_display_path(self) -> Optional[str]:
        return self._display_combo.currentData()

    def _redraw_display(self) -> None:
        if self._runner is None:
            return
        path = self._current_display_path()
        if not path:
            return
        positions = self._runner.positions_for(path)
        frame_shape = _first_frame_shape(path)
        zones = self._runner.zones_for(path, frame_shape) \
            if frame_shape else []

        draw_trajectory(self._traj_canvas, positions, zones=zones,
                        title=f"{self._spec.abbr} — Trajectory")
        draw_heatmap(self._heat_canvas, positions, zones=zones,
                     mask_to_zones=zones and self._spec.id in ("epm", "barnes"),
                     title=f"{self._spec.abbr} — Heatmap")

    def _populate_table(self) -> None:
        rows = self._summary_rows
        if not rows:
            self._table.setRowCount(0)
            self._table.setColumnCount(0)
            return
        columns = []
        seen = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    columns.append(k)
        self._table.setColumnCount(len(columns))
        self._table.setHorizontalHeaderLabels(columns)
        self._table.setRowCount(len(rows))
        for row, r in enumerate(rows):
            for col, key in enumerate(columns):
                item = QTableWidgetItem(str(r.get(key, "")))
                self._table.setItem(row, col, item)
        self._table.resizeColumnsToContents()

    # -- export ------------------------------------------------------------

    def _export_excel(self) -> None:
        if not self._summary_rows or self._runner is None:
            return
        out_dir = self._config.get("export_dir") or ""
        default_path = os.path.join(out_dir or os.path.expanduser("~"),
                                    default_filename(self._spec.export_prefix))
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Excel", default_path, "Excel files (*.xlsx)")
        if not path:
            return
        try:
            save = export_batch_excel(
                path, self._runner.summary_rows(),
                per_video_trajectories=self._runner.trajectory_frames())
            self._log(f"Excel exported -> {save}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def _export_charts(self) -> None:
        if self._runner is None:
            return
        path = self._current_display_path()
        if not path:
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
                self._log(f"Chart exported -> {os.path.basename(s)}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    # -- misc ---------------------------------------------------------------

    def _log(self, message: str) -> None:
        self._log_view.append(message)

    def shutdown(self) -> None:
        if self._runner is not None and self._runner.is_running():
            self._runner.stop()
            self._runner.wait(5000)
