# -*- coding: utf-8 -*-
"""RodentFlow tab: launch the installed app and import its analysis results.

RodentFlow performs pose tracking and analysis in its own Microsoft Store app.
This tab activates that app and loads the run folders it writes, showing the
same Metrics / Segments / Trajectory / Heatmap / Summary views used elsewhere
in this application. Excel export reuses the shared batch exporter.
"""

from __future__ import annotations

import os

from PyQt5.QtCore import Qt, QProcess
from PyQt5.QtWidgets import (
    QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPushButton, QSplitter, QTabWidget,
    QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget
)
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

from config import Config
from external.rodentflow import (
    RodentFlowResult, find_install, launch_argv, load as load_results,
    model_status, open_folder, recent_runs, work_folder, workspace_models_dir,
)
from export.excel_export import default_filename, export_batch_excel
from widgets.plot_canvas import PlotCanvas, draw_heatmap, draw_trajectory


class RodentFlowTab(QWidget):
    """Browse RodentFlow runs without duplicating them in the library."""

    def __init__(self, config: Config, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._result = None                 # RodentFlowResult | None
        self._setup_ui()
        self._refresh_status()

        saved = str(config.get("rodentflow_last_results_dir") or "")
        if saved:
            self.path_edit.setText(saved)

    # -- ui ---------------------------------------------------------------

    def _setup_ui(self) -> None:
        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        left_panel = QWidget()
        left_panel.setMaximumWidth(390)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)

        app_group = QGroupBox("RodentFlow Application")
        app_layout = QVBoxLayout(app_group)
        self.app_status_label = QLabel("Checking installation...")
        self.app_status_label.setWordWrap(True)
        app_layout.addWidget(self.app_status_label)
        self.models_label = QLabel("-")
        self.models_label.setWordWrap(True)
        app_layout.addWidget(self.models_label)
        self.work_label = QLabel("-")
        self.work_label.setWordWrap(True)
        app_layout.addWidget(self.work_label)

        app_buttons = QHBoxLayout()
        self.btn_launch = QPushButton("Launch RodentFlow")
        self.btn_launch.clicked.connect(self._launch_app)
        app_buttons.addWidget(self.btn_launch)
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self._refresh_status)
        app_buttons.addWidget(self.btn_refresh)
        app_layout.addLayout(app_buttons)
        left_layout.addWidget(app_group)

        import_group = QGroupBox("Import Run")
        import_layout = QVBoxLayout(import_group)
        hint = QLabel("Analyse a video in RodentFlow, then load the run folder "
                      "(the folder that contains a results/ subfolder).")
        hint.setWordWrap(True)
        import_layout.addWidget(hint)

        self.recent_combo = QComboBox()
        self.recent_combo.addItem("Recent runs...", "")
        self.recent_combo.activated.connect(self._on_recent_selected)
        import_layout.addWidget(self.recent_combo)

        path_row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Run folder or results folder")
        path_row.addWidget(self.path_edit)
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.clicked.connect(self._browse_results)
        path_row.addWidget(self.btn_browse)
        import_layout.addLayout(path_row)

        load_row = QHBoxLayout()
        self.btn_load = QPushButton("Load Results")
        self.btn_load.clicked.connect(self._load_results)
        load_row.addWidget(self.btn_load)
        self.btn_export = QPushButton("Export Excel")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_excel)
        load_row.addWidget(self.btn_export)
        self.btn_open = QPushButton("Open Folder")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(self._open_results_folder)
        load_row.addWidget(self.btn_open)
        import_layout.addLayout(load_row)

        self.load_status_label = QLabel("No results loaded.")
        self.load_status_label.setWordWrap(True)
        import_layout.addWidget(self.load_status_label)
        left_layout.addWidget(import_group)
        left_layout.addStretch(1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.metrics_table = QTableWidget(0, 3)
        self.metrics_table.setHorizontalHeaderLabels(["Metric", "Value", "Unit"])
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch)
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents)
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeToContents)
        self.metrics_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabs.addTab(self.metrics_table, "Metrics")

        self.segments_table = QTableWidget(0, 0)
        self.segments_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabs.addTab(self.segments_table, "Segments")

        traj_page = QWidget()
        traj_layout = QVBoxLayout(traj_page)
        traj_layout.setContentsMargins(0, 0, 0, 0)
        self.traj_canvas = PlotCanvas(width=7, height=5)
        self.traj_toolbar = NavigationToolbar(self.traj_canvas, traj_page)
        traj_layout.addWidget(self.traj_toolbar)
        traj_layout.addWidget(self.traj_canvas)
        self.tabs.addTab(traj_page, "Trajectory")

        heat_page = QWidget()
        heat_layout = QVBoxLayout(heat_page)
        heat_layout.setContentsMargins(0, 0, 0, 0)
        self.heat_canvas = PlotCanvas(width=7, height=5)
        self.heat_toolbar = NavigationToolbar(self.heat_canvas, heat_page)
        heat_layout.addWidget(self.heat_toolbar)
        heat_layout.addWidget(self.heat_canvas)
        self.tabs.addTab(heat_page, "Heatmap")

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.tabs.addTab(self.summary_text, "Summary")

        right_layout.addWidget(self.tabs)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        main_layout.addWidget(splitter)

    # -- installation -----------------------------------------------------

    def _refresh_status(self) -> None:
        install = find_install()
        if install:
            self.app_status_label.setText(
                "Installed: version {} (Microsoft Store)\n{}".format(
                    install["version"], install["install_dir"]))
        else:
            self.app_status_label.setText(
                "RodentFlow is not installed (Microsoft Store package "
                "ZiqingShi.RodentFlow not found).")

        rows = model_status()
        required = [row for row in rows if row["required"]]
        installed = sum(1 for row in required if row["installed"])
        workspace = sum(1 for row in required if row["workspace"])
        self.models_label.setText(
            "Pose models: {}/{} in the app, {}/{} in {}".format(
                installed, len(required), workspace, len(required),
                workspace_models_dir()))

        folder = str(self._config.get("rodentflow_work_folder") or "") or work_folder()
        self.work_label.setText("Work folder: {}".format(folder))
        if not self.path_edit.text().strip():
            self.path_edit.setText(folder)
        self.btn_launch.setEnabled(bool(install))
        self._refresh_recent(folder)

    def _refresh_recent(self, folder: str) -> None:
        self.recent_combo.blockSignals(True)
        current = self.recent_combo.currentData()
        self.recent_combo.clear()
        self.recent_combo.addItem("Recent runs...", "")
        for run_dir in recent_runs(folder, 12):
            try:
                label = os.path.relpath(run_dir, folder)
            except ValueError:
                label = run_dir
            self.recent_combo.addItem(label, run_dir)
        index = self.recent_combo.findData(current) if current else -1
        if index >= 0:
            self.recent_combo.setCurrentIndex(index)
        self.recent_combo.blockSignals(False)

    def _on_recent_selected(self, index: int) -> None:
        run_dir = self.recent_combo.itemData(index)
        if run_dir:
            self.path_edit.setText(str(run_dir))

    def _launch_app(self) -> None:
        if not find_install():
            QMessageBox.warning(self, "RodentFlow not installed",
                                "The RodentFlow Store package was not found.")
            return
        program, argument = launch_argv()
        if not QProcess.startDetached(program, [argument]):
            QMessageBox.warning(self, "Launch failed",
                                "Windows could not activate the RodentFlow app.")

    # -- import -----------------------------------------------------------

    def _browse_results(self) -> None:
        start = self.path_edit.text().strip() or work_folder()
        folder = QFileDialog.getExistingDirectory(
            self, "Select RodentFlow run folder", start)
        if folder:
            self.path_edit.setText(folder)

    def _load_results(self) -> None:
        path = self.path_edit.text().strip()
        if not path:
            QMessageBox.warning(self, "No folder", "Choose a run folder first.")
            return
        try:
            result = load_results(path)
        except (FileNotFoundError, OSError) as exc:
            QMessageBox.warning(self, "Cannot load results", str(exc))
            return

        self._result = result
        self._fill_metrics(result.metrics)
        self._fill_segments(result.segments)
        self._draw_figures(result)
        self.summary_text.setPlainText(self._compose_summary(result))

        message = "Loaded {} ({} metrics, {} segments, {} frames).".format(
            result.run_dir, len(result.metrics), len(result.segments),
            len(result.frames))
        if result.missing:
            message += "\nMissing files: {}".format(", ".join(result.missing))
        self.load_status_label.setText(message)
        self.btn_export.setEnabled(bool(result.metrics or result.frames))
        self.btn_open.setEnabled(True)
        self._config.set("rodentflow_last_results_dir", result.run_dir)
        self._config.save()

    def _fill_metrics(self, metrics) -> None:
        self.metrics_table.setRowCount(len(metrics))
        for row, metric in enumerate(metrics):
            values = [
                metric.get("title") or metric.get("key") or "",
                self._display(metric.get("value")),
                metric.get("unit") or "",
            ]
            for column, text in enumerate(values):
                item = QTableWidgetItem(str(text))
                if column == 1:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.metrics_table.setItem(row, column, item)

    def _fill_segments(self, segments) -> None:
        if not segments:
            self.segments_table.setRowCount(0)
            self.segments_table.setColumnCount(0)
            return
        headers = list(segments[0].keys())
        self.segments_table.setColumnCount(len(headers))
        self.segments_table.setHorizontalHeaderLabels(headers)
        self.segments_table.setRowCount(len(segments))
        for row, segment in enumerate(segments):
            for column, header in enumerate(headers):
                self.segments_table.setItem(
                    row, column,
                    QTableWidgetItem(str(segment.get(header, ""))))
        self.segments_table.resizeColumnsToContents()

    def _draw_figures(self, result: RodentFlowResult) -> None:
        draw_trajectory(self.traj_canvas, result.positions,
                        title="{} - {}".format(result.video_name, result.task))
        draw_heatmap(self.heat_canvas, result.positions,
                     title="{} - density".format(result.video_name))

    def _compose_summary(self, result: RodentFlowResult) -> str:
        lines = [
            "Task: {}".format(result.task),
            "Subject: {}".format(result.subject or "-"),
            "Video: {}".format(result.video_name),
            "Model: {}".format(result.model or "-"),
            "App: {}".format(result.app_version or "-"),
            "Run folder: {}".format(result.run_dir),
        ]
        if result.summary_text:
            lines.extend(["", result.summary_text.strip()])
        if result.warnings_list:
            lines.extend(["", "Warnings:"] +
                         ["- {}".format(item) for item in result.warnings_list])
        if result.methods_list:
            lines.extend(["", "Methods:"])
            for item in result.methods_list:
                lines.append("- {}".format(item))
        return "\n".join(lines)

    @staticmethod
    def _display(value):
        if isinstance(value, float):
            return "{:.4g}".format(value)
        return "" if value is None else str(value)

    # -- export -----------------------------------------------------------

    def _export_excel(self) -> None:
        if self._result is None:
            return
        default_dir = os.path.dirname(self._result.run_dir)
        default_name = default_filename(
            os.path.splitext(self._result.video_name)[0] + "_rodentflow")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export RodentFlow results",
            os.path.join(default_dir, default_name), "Excel (*.xlsx)")
        if not path:
            return
        try:
            export_batch_excel(
                path, [self._result.summary_row()],
                per_video_trajectories={
                    self._result.video_name: self._result.trajectory_dataframe()})
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
            return
        QMessageBox.information(self, "Export complete",
                                "Results written to:\n{}".format(path))

    def _open_results_folder(self) -> None:
        if self._result is None or not open_folder(self._result.results_dir):
            QMessageBox.warning(self, "Open folder failed",
                                "The results folder is no longer available.")

    # -- lifecycle --------------------------------------------------------

    def shutdown(self) -> None:
        """No background resources: the analysis runs in RodentFlow itself."""
