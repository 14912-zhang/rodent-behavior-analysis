# -*- coding: utf-8 -*-
"""Behavior Recorder & Analyzer — entry point.

Run from inside this folder (non-package relative imports):

    cd behavior_recorder
    python main.py

``--test-source`` swaps the camera for a synthetic moving-blob source so the
whole Record -> Library -> Analyze pipeline can be exercised without hardware.
"""

from __future__ import annotations

import sys


def _build_app(argv: list) -> None:
    from PyQt5.QtWidgets import QApplication

    from app_window import MainWindow
    from config import Config
    from library.library_store import LibraryStore
    from theme import STYLESHEET

    test_source = "--test-source" in argv

    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)

    config = Config()
    library = LibraryStore()
    library.resync()  # flag any recordings whose files have gone missing

    window = MainWindow(config, library, test_source=test_source)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    _build_app(sys.argv)
