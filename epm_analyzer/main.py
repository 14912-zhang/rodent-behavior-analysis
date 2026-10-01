#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EPM Analyzer - Main Entry Point
Elevated Plus Maze Analysis System v4.0
"""

import sys
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt

from main_window import EPMMainWindow


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Dark theme stylesheet
    app.setStyleSheet("""
        QMainWindow { background-color: #0f172a; }
        QWidget { background-color: #0f172a; color: #e2e8f0;
                 font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif; }
        QGroupBox { border: 2px solid #334155; border-radius: 8px; margin-top: 10px;
                   padding-top: 15px; font-weight: bold; background-color: #1e293b; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
        QPushButton { background-color: #334155; color: #e2e8f0; border: 1px solid #475569;
                     border-radius: 5px; padding: 8px 15px; font-weight: bold; }
        QPushButton:hover { background-color: #475569; border-color: #64748b; }
        QPushButton:pressed { background-color: #1e293b; }
        QPushButton:disabled { background-color: #1e293b; color: #64748b; border-color: #334155; }
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background-color: #1e293b;
            color: #e2e8f0; border: 1px solid #475569; border-radius: 4px; padding: 5px; }
        QProgressBar { border: 2px solid #475569; border-radius: 5px; text-align: center;
                      background-color: #1e293b; }
        QProgressBar::chunk { background-color: #38bdf8; border-radius: 3px; }
        QTableWidget { background-color: #1e293b; alternate-background-color: #0f172a;
                      color: #e2e8f0; gridline-color: #334155; border: 1px solid #334155; }
        QTableWidget::item:selected { background-color: #38bdf8; color: white; }
        QHeaderView::section { background-color: #334155; color: #e2e8f0;
                              padding: 8px; font-weight: bold; border: 1px solid #475569; }
        QTextEdit { background-color: #0f172a; color: #e2e8f0; border: 1px solid #334155;
                   border-radius: 5px; font-family: 'Consolas', monospace; font-size: 11px; }
        QLabel { color: #e2e8f0; }
        QRadioButton { color: #e2e8f0; spacing: 8px; }
        QCheckBox { color: #e2e8f0; spacing: 8px; }
        QDialog { background-color: #0f172a; }
        QSplitter::handle { background-color: #334155; }
        QMenuBar { background-color: #1e293b; color: #e2e8f0; border-bottom: 1px solid #334155; }
        QMenuBar::item:selected { background-color: #38bdf8; }
        QMenu { background-color: #1e293b; color: #e2e8f0; border: 1px solid #334155; }
        QMenu::item:selected { background-color: #38bdf8; }
        QStatusBar { background-color: #0f172a; color: #94a3b8; border-top: 1px solid #334155; }
        QToolBar { background-color: #1e293b; border: 1px solid #334155; spacing: 5px; padding: 5px; }
        QListWidget { background-color: #0f172a; color: #e2e8f0; border: 1px solid #334155;
                     border-radius: 4px; }
        QListWidget::item { padding: 4px; border-bottom: 1px solid #1e293b; }
        QListWidget::item:selected { background-color: #38bdf8; color: white; }
        QListWidget::item:hover { background-color: #334155; }
    """)

    window = EPMMainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
