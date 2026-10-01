# -*- coding: utf-8 -*-
"""Shared TensorRT export button + background thread for the module widgets.

Each paradigm widget (EPM/OFT/NOR/Barnes) has the same model-selection UI and
the same need: a one-click "export this model to a TensorRT engine" action that
runs off the GUI thread. Rather than duplicate the QThread + handlers in every
widget, this module exposes :func:`add_export_button`, which wires the button
and all its behaviour onto any widget that exposes the standard model fields:

    - ``model_path``            -- path to the currently-loaded ``.pt`` model
    - ``model_path_label``      -- ``QLabel`` showing the model name
    - ``_log(str)``             -- appends a line to the widget's log pane
    - ``_check_ready()``        -- re-evaluates the Start-button enabled state

The widget just calls ``add_export_button(self, model_layout, row)`` inside its
model UI and ``prefer_engine(self.model_path)`` when starting analysis (see
:mod:`widgets.model_utils`). The export itself runs on an ``EngineExportThread``
so the GUI stays responsive during the 5-12 minute engine build.
"""

import os

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QPushButton, QMessageBox, QGridLayout

from .model_utils import prefer_engine, engine_path_for, export_engine  # noqa: F401  (re-exported for convenience)


class EngineExportThread(QThread):
    """Exports a YOLO ``.pt`` model to a TensorRT engine off the GUI thread.

    Engine builds take 5-12 minutes; running them on a worker thread keeps the
    UI responsive and streams progress to the widget log.
    """
    log = pyqtSignal(str)
    finished_ok = pyqtSignal(str)   # engine path
    failed = pyqtSignal(str)        # error message

    def __init__(self, model_path, half=True, imgsz=640, parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.half = half
        self.imgsz = imgsz

    def run(self):
        try:
            engine_path = export_engine(
                self.model_path, half=self.half, imgsz=self.imgsz,
                log=lambda m: self.log.emit(m),
            )
            self.finished_ok.emit(engine_path)
        except Exception as e:
            self.failed.emit(str(e))


def add_export_button(widget, layout, row=None, col=0, colspan=2):
    """Create and wire an "Export to TensorRT" button onto ``widget``'s ``layout``.

    Works with both ``QGridLayout`` (pass ``row``) and box layouts (omit it).
    The button is stored on the widget as ``_export_engine_btn``; the export
    thread is stored as ``_export_thread`` while running.
    """
    btn = QPushButton("Export to TensorRT (faster)")
    btn.setToolTip(
        "Build a GPU-specific TensorRT engine from the current model.\n"
        "Fuses the graph -> ~2-3x faster inference. Takes 5-12 min once per model.\n"
        "The .engine is saved next to the .pt and auto-used afterwards.\n"
        "Requires ultralytics >= 8.4 and the `tensorrt` package (one-time env setup)."
    )
    btn.clicked.connect(lambda: _run_export(widget, btn))
    if isinstance(layout, QGridLayout) and row is not None:
        layout.addWidget(btn, row, col, 1, colspan)
    else:
        layout.addWidget(btn)
    widget._export_engine_btn = btn
    return btn


def _run_export(widget, btn):
    model_path = getattr(widget, "model_path", None)
    if not model_path or not os.path.isfile(model_path):
        QMessageBox.warning(widget, "Warning", "Load a model first.")
        return
    if model_path.lower().endswith(".engine"):
        QMessageBox.information(widget, "TensorRT", "This model is already a TensorRT engine.")
        return
    if getattr(widget, "_export_thread", None) and widget._export_thread.isRunning():
        QMessageBox.information(widget, "TensorRT", "An export is already running. See log.")
        return

    existing = engine_path_for(model_path)
    if os.path.isfile(existing):
        reply = QMessageBox.question(
            widget, "Re-export?",
            f"An engine already exists:\n{existing}\n\nRe-export and overwrite?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return

    reply = QMessageBox.question(
        widget, "Export to TensorRT",
        "Export the current model to a TensorRT engine?\n\n"
        "This builds a GPU-specific FP16 engine and takes 5-12 minutes.\n"
        "The app stays usable; progress is logged here. Afterwards the engine\n"
        "is used automatically for ~2-3x faster inference.\n\n"
        "Requires ultralytics >= 8.4 and the `tensorrt` package.",
        QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
    if reply != QMessageBox.Yes:
        return

    btn.setEnabled(False)
    widget._log("Starting TensorRT export...")
    thread = EngineExportThread(model_path, parent=widget)
    widget._export_thread = thread
    thread.log.connect(widget._log)
    thread.finished_ok.connect(lambda eng: _on_exported(widget, btn, eng))
    thread.failed.connect(lambda msg: _on_failed(widget, btn, msg))
    thread.start()


def _on_exported(widget, btn, engine_path):
    btn.setEnabled(True)
    widget.model_path = engine_path
    # EPM uses model_path_label; OFT/NOR/Barnes use model_label.
    label = getattr(widget, "model_path_label", None) or getattr(widget, "model_label", None)
    if label is not None:
        label.setText(os.path.basename(engine_path) + "  [TensorRT]")
        label.setStyleSheet("color: #059669;")
    widget._log(f"TensorRT engine ready: {engine_path}")
    widget._log("Inference should now run ~2-3x faster.")
    if hasattr(widget, "_check_ready"):
        widget._check_ready()


def _on_failed(widget, btn, msg):
    btn.setEnabled(True)
    widget._log(f"TensorRT export failed: {msg}")
    QMessageBox.critical(widget, "Export failed", msg)
