# -*- coding: utf-8 -*-
"""Main window: three tabs (Record / Library / Analyze) + status bar.

Cross-tab flow is a single method: ``push_videos_to_analyze(paths)`` switches
to the Analyze tab and seeds its video list. The Record tab calls it after
"Analyze this session now?", the Library tab after "Analyze Selected".
"""

from __future__ import annotations

from typing import List

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMainWindow, QTabWidget

from config import Config
from library.library_store import LibraryStore
from ui.analyze_tab import AnalyzeTab
from ui.library_tab import LibraryTab
from ui.record_tab import RecordTab


class MainWindow(QMainWindow):
    def __init__(self, config: Config, library: LibraryStore,
                 test_source: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._library = library

        self.setWindowTitle("Behavior Recorder & Analyzer")
        self.resize(1280, 800)

        self._tabs = QTabWidget()
        self._record_tab = RecordTab(config, library, test_source=test_source)
        self._library_tab = LibraryTab(library)
        self._analyze_tab = AnalyzeTab(config)

        self._tabs.addTab(self._record_tab, "Record")
        self._tabs.addTab(self._library_tab, "Library")
        self._tabs.addTab(self._analyze_tab, "Analyze")

        self._record_tab.analyze_requested.connect(self.push_videos_to_analyze)
        self._library_tab.analyze_requested.connect(self.push_videos_to_analyze)

        self.setCentralWidget(self._tabs)
        self.statusBar().showMessage("Ready")

    def push_videos_to_analyze(self, paths: List[str]) -> None:
        """Send videos to the Analyze tab and switch to it."""
        if not paths:
            return
        self._analyze_tab.set_videos(paths)
        self._tabs.setCurrentWidget(self._analyze_tab)
        self.statusBar().showMessage(
            f"Sent {len(paths)} video(s) to analysis.")

    def closeEvent(self, event) -> None:
        # Stop background threads so a recording / analysis never leaks across
        # a window close (the video writer must always be finalized).
        self._record_tab.shutdown()
        self._analyze_tab.shutdown()
        super().closeEvent(event)
