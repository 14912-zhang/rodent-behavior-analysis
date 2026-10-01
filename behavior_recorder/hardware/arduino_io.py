# -*- coding: utf-8 -*-
"""Arduino TTL interface: D8 recording pulse, D9 NOR-exploration level.

Talks to the bundled firmware sketch ``firmware/ttl_pulse.ino`` over a
newline-terminated ASCII protocol. All TTL timing lives on the Arduino, so
Python never sleeps for a pulse:

    P8        pulse D8 HIGH for PULSE_MS ms   (recording started / stopped)
    H9 / L9   set D9 HIGH / LOW               (NOR exploration level)

Everything is best-effort and never raises: a missing port or an unplugged
cable degrades to a status/log message while recording keeps running. Log and
state flow to the GUI as Qt signals, so calls from the recording worker
thread (``RecordingThread`` / ``LiveAnalysisThread``) are safe.
"""

from __future__ import annotations

import threading
from typing import Optional

from PyQt5.QtCore import QObject, pyqtSignal


class ArduinoIO(QObject):
    """Thin pyserial wrapper: connect once, send ASCII commands on demand."""

    log = pyqtSignal(str)
    state_changed = pyqtSignal(bool, str)   # connected?, description

    def __init__(self, port: Optional[str] = None, baud: int = 115200,
                 pulse_ms: int = 10, parent=None) -> None:
        super().__init__(parent)
        self._port = port or ""
        self._baud = int(baud)
        self._pulse_ms = int(pulse_ms)
        self._lock = threading.Lock()
        self._serial = None
        self._connected = False
        self._logged_failure = False

    # -- properties ---------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def port(self) -> str:
        return self._port

    @property
    def pulse_ms(self) -> int:
        return self._pulse_ms

    # -- lifecycle ----------------------------------------------------------

    def connect(self) -> bool:
        """Open the serial port; auto-detect the first port when not configured."""
        with self._lock:
            if self._connected and self._serial is not None:
                return True
            try:
                import serial
            except ImportError:
                self.log.emit(
                    "Arduino: pyserial not installed — TTL interface disabled.")
                self.state_changed.emit(False, "pyserial missing")
                return False

            port = self._port or self._find_port(serial)
            if not port:
                self.log.emit(
                    "Arduino: no serial port found — TTL interface disabled.")
                self.state_changed.emit(False, "no port")
                return False
            try:
                ser = serial.Serial(port=port, baudrate=self._baud,
                                    timeout=0.5)
            except Exception as exc:
                self._serial = None
                self._connected = False
                self.state_changed.emit(False, f"{port}: {exc}")
                return False

            self._serial = ser
            self._connected = True
            self._logged_failure = False
            self.log.emit(
                f"Arduino connected on {port} @ {self._baud} baud "
                f"(D8 pulse {self._pulse_ms} ms, D9 NOR exploration level).")
            self.state_changed.emit(True, port)
            return True

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    # -- public TTL commands (never raise) ---------------------------------

    def pulse(self, pin: int) -> None:
        """Pulse the given digital pin HIGH for ``pulse_ms`` (e.g. ``pulse(8)``)."""
        self._send(f"P{pin}")

    def set_pin(self, pin: int, high: bool) -> None:
        """Set a digital pin HIGH/LOW (e.g. ``set_pin(9, True)``)."""
        self._send(f"{'H' if high else 'L'}{pin}")

    def recording_started(self) -> None:
        """Pulse D8: one recording just began."""
        self.pulse(8)

    def recording_stopped(self) -> None:
        """Pulse D8: the recording just ended."""
        self.pulse(8)

    def set_exploring(self, active: bool) -> None:
        """Set D9 to the NOR-exploration level (HIGH exploring, LOW not)."""
        self.set_pin(9, active)

    # -- internals ----------------------------------------------------------

    def _find_port(self, serial) -> Optional[str]:
        """Return the first enumerated COM port, or ``None``."""
        try:
            from serial.tools import list_ports
            ports = [p.device for p in list_ports.comports()]
        except Exception:
            return None
        if ports:
            self.log.emit("Arduino: auto-selected " + ports[0])
            return ports[0]
        return None

    def _send(self, cmd: str) -> bool:
        """Write one ASCII command line (best-effort, thread-safe).

        A failed write usually means the cable was unplugged or the board
        reset; we log once, mark the interface disconnected and stop sending
        so the caller (recording loop) is never blocked.
        """
        with self._lock:
            if not self._connected or self._serial is None:
                return False
            try:
                self._serial.write(cmd.encode("ascii") + b"\n")
                self._serial.flush()
                return True
            except Exception as exc:
                if not self._logged_failure:
                    self._logged_failure = True
                    self.log.emit(
                        f"Arduino write failed ({exc}) — TTL paused. "
                        "Use Reconnect after fixing the connection.")
                    self.state_changed.emit(False, "write failed")
                self._close_locked()
                return False

    def _close_locked(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
        self._serial = None
        self._connected = False