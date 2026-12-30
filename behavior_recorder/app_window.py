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
from ui.rodentflow_tab import RodentFlowTab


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
        self._rodentflow_tab = RodentFlowTab(config)

        self._tabs.addTab(self._record_tab, "Record")
        self._tabs.addTab(self._library_tab, "Library")
        self._tabs.addTab(self._analyze_tab, "Analyze")
        self._tabs.addTab(self._rodentflow_tab, "RodentFlow")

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
        # Never destroy a still-running recording QThread: closing out from
        # under it aborts the process or skips writer.release() (MP4 without
        # moov = unopenable).  RecordTab.shutdown pumps events so the file is
        # released and registered before this window is destroyed.
        if not self._record_tab.shutdown():
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "Recording still stopping",
                "The recording is still finalizing the video file. Please "
                "wait a few seconds and close the window again — do not "
                "force-quit the application.")
            event.ignore()
            return
        self._analyze_tab.shutdown()
        self._rodentflow_tab.shutdown()
        super().closeEvent(event)
