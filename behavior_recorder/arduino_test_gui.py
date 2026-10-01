# -*- coding: utf-8 -*-
"""Standalone Arduino TTL test/diagnostic GUI.

A self-contained tool for exercising the same firmware sketch that the
Behavior Recorder drives (``firmware/ttl_pulse.ino``), without any recording
or analysis: connect to the board, then fire every command and watch the pins
with a scope/LED/multimeter.

Commands exposed (newline-terminated ASCII):
    P8/P9   pulse D8/D9 HIGH for PULSE_MS     (recording marker / exploration onset)
    H8/L8   set D8 HIGH / LOW
    H9/L9   set D9 HIGH / LOW (NOR exploration level)

Run from inside this folder (like main.py):

    cd behavior_recorder
    python arduino_test_gui.py
"""

from __future__ import annotations

import sys
import time

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from hardware.arduino_io import ArduinoIO
from theme import COLORS, STYLESHEET


class SequenceThread(QThread):
    """Runs a scripted TTL sequence off the GUI thread (sleeps + sends)."""

    log = pyqtSignal(str)
    done = pyqtSignal()

    def __init__(self, io: ArduinoIO, steps, parent=None) -> None:
        super().__init__(parent)
        self._io = io
        self._steps = steps      # list of (label, action, pause_after_s)

    def run(self) -> None:
        for label, action, pause in self._steps:
            self.log.emit(label)
            action()
            if pause > 0:
                time.sleep(pause)
        self.done.emit()


class ArduinoTestWindow(QWidget):
    """Connect to the Arduino and control D8/D9 directly."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Arduino TTL Test")
        self.setMinimumSize(560, 520)

        self._io: ArduinoIO = None
        self._seq: SequenceThread = None
        self._pin_buttons = []   # enabled/disabled with connectivity
        self._sim_buttons = []   # also disabled while a sequence runs
        self._busy_buttons = []  # everything disabled during a sequence

        root = QVBoxLayout(self)
        root.addLayout(self._connection_row())
        root.addWidget(self._pin_group(
            "Recording boundary", 8,
            "Pulse D8 (start/stop marker)", "D8 High", "D8 Low"))
        root.addWidget(self._pin_group(
            "NOR exploration", 9,
            "Pulse D9 (onset)", "D9 High (exploring)", "D9 Low (not)"))
        root.addWidget(self._simulate_group())
        root.addWidget(self._log_group(), 1)

        self._set_connected(False)

    # -- UI construction ---------------------------------------------------

    def _connection_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel("Port:"))
        self.port_combo = QComboBox()
        self._refresh_ports()
        row.addWidget(self.port_combo, 1)
        row.addWidget(QLabel("Baud:"))
        self.baud_combo = QComboBox()
        self.baud_combo.addItems(["115200", "9600", "57600"])
        row.addWidget(self.baud_combo)

        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self._toggle_connect)
        self._busy_buttons.append(self.connect_btn)
        row.addWidget(self.connect_btn)

        self.status_label = QLabel("Not connected")
        self.status_label.setStyleSheet(
            f"color: {COLORS['text_secondary']};")
        row.addWidget(self.status_label)
        return row

    def _pin_group(self, title: str, pin: int, pulse_label: str,
                   high_label: str, low_label: str) -> QGroupBox:
        box = QGroupBox(f"{title} (pin D{pin})")
        row = QHBoxLayout()
        pulse = QPushButton(pulse_label)
        pulse.clicked.connect(lambda: self._io and self._io.pulse(pin))
        high = QPushButton(high_label)
        high.clicked.connect(lambda: self._io and self._io.set_pin(pin, True))
        low = QPushButton(low_label)
        low.clicked.connect(lambda: self._io and self._io.set_pin(pin, False))
        for b in (pulse, high, low):
            row.addWidget(b)
            self._pin_buttons.append(b)
            self._busy_buttons.append(b)
        box.setLayout(row)
        return box

    def _simulate_group(self) -> QGroupBox:
        sim = QGroupBox("Simulate a session")
        h = QHBoxLayout()
        rec = QPushButton("Recording cycle")
        rec.clicked.connect(lambda: self._run_sequence([
            ("Pulse D8 (record start)", lambda: self._io.pulse(8), 0.4),
            ("Pulse D8 (record stop)", lambda: self._io.pulse(8), 0.0),
        ]))
        nor = QPushButton("NOR exploration")
        nor.clicked.connect(lambda: self._run_sequence([
            ("D9 HIGH — exploring", lambda: self._io.set_pin(9, True), 0.8),
            ("D9 LOW — leaving zone", lambda: self._io.set_pin(9, False), 0.3),
            ("D9 HIGH — exploring again", lambda: self._io.set_pin(9, True), 0.8),
            ("D9 LOW — session end", lambda: self._io.set_pin(9, False), 0.0),
        ]))
        allc = QPushButton("All commands")
        allc.clicked.connect(lambda: self._run_sequence([
            ("P8  (pulse D8)", lambda: self._io.pulse(8), 0.15),
            ("H8  (D8 high)", lambda: self._io.set_pin(8, True), 0.15),
            ("L8  (D8 low)", lambda: self._io.set_pin(8, False), 0.15),
            ("P9  (pulse D9)", lambda: self._io.pulse(9), 0.15),
            ("H9  (D9 high)", lambda: self._io.set_pin(9, True), 0.15),
            ("L9  (D9 low)", lambda: self._io.set_pin(9, False), 0.0),
        ]))
        for b in (rec, nor, allc):
            h.addWidget(b)
            self._sim_buttons.append(b)
            self._busy_buttons.append(b)
        sim.setLayout(h)
        return sim

    def _log_group(self) -> QTextEdit:
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(180)
        return self.log_view

    # -- behavior ----------------------------------------------------------

    def _refresh_ports(self) -> None:
        current = self.port_combo.currentData()
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        self.port_combo.addItem("Auto (first available)", "")
        try:
            from serial.tools import list_ports
            for p in sorted(list_ports.comports(), key=lambda c: c.device):
                self.port_combo.addItem(p.device, p.device)
        except Exception:
            pass
        idx = self.port_combo.findData(current)
        self.port_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.port_combo.blockSignals(False)

    def _toggle_connect(self) -> None:
        if self._seq is not None and self._seq.isRunning():
            return
        if self._io is not None and self._io.connected:
            self._io.close()
            self._io = None
            self._set_connected(False)
            self._append("Disconnected.")
            return
        self._append("Connecting…")
        self._io = ArduinoIO(
            port=self.port_combo.currentData() or "",
            baud=int(self.baud_combo.currentText()),
            parent=self)
        self._io.log.connect(self._append)
        self._io.state_changed.connect(self._on_state)
        self._io.connect()   # emits state_changed with the outcome

    def _on_state(self, connected: bool, desc: str) -> None:
        self._set_connected(connected)
        if connected:
            self._append(f"Connected on {desc}.")
        else:
            self._append(f"Could not connect ({desc}).")

    def _set_connected(self, connected: bool) -> None:
        self.connect_btn.setText("Disconnect" if connected else "Connect")
        self.status_label.setText(
            f"Connected: {self._io.port}" if connected else "Not connected")
        self.status_label.setStyleSheet(
            f"color: {COLORS['success']};" if connected
            else f"color: {COLORS['text_secondary']};")
        seq_running = self._seq is not None and self._seq.isRunning()
        for b in self._pin_buttons:
            b.setEnabled(connected and not seq_running)
        for b in self._sim_buttons:
            b.setEnabled(connected and not seq_running)

    def _run_sequence(self, steps) -> None:
        if self._io is None or not self._io.connected:
            return
        if self._seq is not None and self._seq.isRunning():
            return
        for b in self._busy_buttons:
            b.setEnabled(False)
        self._seq = SequenceThread(self._io, steps, parent=self)
        self._seq.log.connect(self._append)
        self._seq.done.connect(lambda: self._set_connected(True))
        self._seq.start()

    def _append(self, text: str) -> None:
        if hasattr(self, "log_view") and self.log_view is not None:
            self.log_view.append(f"{time.strftime('%H:%M:%S')}  {text}")

    def closeEvent(self, event) -> None:
        if self._seq is not None:
            self._seq.wait(2000)
        if self._io is not None:
            self._io.close()
        super().closeEvent(event)


def main(argv: list) -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    win = ArduinoTestWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main(sys.argv)