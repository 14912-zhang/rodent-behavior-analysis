# -*- coding: utf-8 -*-
"""Application configuration: output dir, last-used settings, persisted as JSON.

Config lives in a ``config.json`` next to this file (inside the app folder) so
the app stays fully standalone and portable.
"""

import json
import os

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")

DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.expanduser("~"), "Documents", "BehaviorRecordings")

DEFAULTS = {
    "output_dir": DEFAULT_OUTPUT_DIR,
    "camera_index": 0,
    "resolution": "1280x720",   # '640x480' | '1280x720' | '1920x1080' | 'native'
    "fps": "30",                # '15' | '24' | '25' | '30' | '60' | 'native'
    "model_path": None,
    "export_dir": "",
    "ask_analyze_after_record": True,
    # Arduino TTL interface (D8 recording pulse, D9 NOR-exploration level).
    "arduino_enabled": False,
    "arduino_port": "",        # "" = auto-detect first available COM port
    "arduino_baud": 115200,
    "arduino_pulse_ms": 10,
    # RodentFlow integration (Microsoft Store app, imported run folders).
    "rodentflow_work_folder": "",       # "" = read the app's own settings
    "rodentflow_last_results_dir": "",  # remembered run folder in the RF tab
    # RodentFlow live recording (ONNX + ABI engine).
    "rodentflow_live_task": "open_field",
    "rodentflow_live_phase": "",
    "rodentflow_live_animals": 1,
    "rodentflow_live_coat": "dark",
    "rodentflow_live_provider": "DML",
    "rodentflow_live_stride": 1,
    "rodentflow_live_grayscale": True,
    "rodentflow_live_session_path": "",
}

RESOLUTIONS = ["640x480", "1280x720", "1920x1080", "Native"]
FPS_OPTIONS = ["15", "24", "25", "30", "60", "Native"]


class Config:
    """Thin JSON-backed settings store with attribute access."""

    def __init__(self, path: str = CONFIG_PATH) -> None:
        self._path = path
        self._data = dict(DEFAULTS)
        self._load()

    def _load(self) -> None:
        try:
            if os.path.isfile(self._path):
                with open(self._path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self._data.update({k: v for k, v in loaded.items()
                                       if k in DEFAULTS})
        except (OSError, ValueError):
            # Unreadable/corrupt config: fall back to defaults silently.
            pass

    def save(self) -> None:
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def get(self, key: str):
        return self._data.get(key)

    def set(self, key: str, value) -> None:
        if key in DEFAULTS:
            self._data[key] = value

    @property
    def output_dir(self) -> str:
        return self._data["output_dir"]

    @output_dir.setter
    def output_dir(self, value: str) -> None:
        self._data["output_dir"] = value

    def ensure_output_dir(self) -> str:
        d = self.output_dir
        os.makedirs(d, exist_ok=True)
        return d
