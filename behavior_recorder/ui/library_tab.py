# -*- coding: utf-8 -*-
"""Library tab: browse, filter, tag, delete, and hand recordings to analysis.

Displays the contents of :class:`~library.library_store.LibraryStore` in a
table, with paradigm filtering, retagging, delete-with-confirmation, "open
folder", and a button to send the selected videos to the Analyze tab.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import List, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from library.library_store import LibraryStore
from library.session import (
    PARADIGM_LABELS,
    PARADIGMS,
    RecordingSession,
    format_duration,
    format_size,
    video_extensions,
)
from theme import COLORS

_FILTERS = [("All", None), ("Untagged", "_untagged_")] + \
           [(label, key) for key, label in PARADIGM_LABELS.items()]

_COLUMNS = ["Name", "Date", "Duration", "Size", "Paradigm", "Status"]


class LibraryTab(QWidget):
    """The Library page: a filterable table over the recording library."""

    analyze_requested = pyqtSignal(list)   # [video_path, ...]

    def __init__(self, library: LibraryStore, parent=None) -> None:
        super().__init__(parent)
        self._library = library

        self._build_ui()
        self.reload()

    # -- UI ----------------------------------------------------------------

    def _build_ui(self) -> None:
        v = QVBoxLayout(self)

        # Toolbar row.
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Filter:"))
        self._filter_combo = QComboBox()
        for label, _ in _FILTERS:
            self._filter_combo.addItem(label)
        self._filter_combo.currentIndexChanged.connect(
            lambda _i: self.reload())
        bar.addWidget(self._filter_combo)
        bar.addStretch(1)

        self._add_btn = QPushButton("Add Existing Video…")
        self._add_btn.clicked.connect(self._add_external)
        bar.addWidget(self._add_btn)

        self._tag_btn = QPushButton("Set Tag…")
        self._tag_btn.clicked.connect(self._retag_selected)
        bar.addWidget(self._tag_btn)

        self._open_btn = QPushButton("Open Folder")
        self._open_btn.clicked.connect(self._open_folder)
        bar.addWidget(self._open_btn)

        self._delete_btn = QPushButton("Delete")
        self._delete_btn.setStyleSheet(
            f"background-color: {COLORS['danger']}; color: white;")
        self._delete_btn.clicked.connect(self._delete_selected)
        bar.addWidget(self._delete_btn)

        self._analyze_btn = QPushButton("Analyze Selected")
        self._analyze_btn.setStyleSheet(
            f"background-color: {COLORS['accent']}; color: white;")
        self._analyze_btn.clicked.connect(self._analyze_selected)
        bar.addWidget(self._analyze_btn)

        v.addLayout(bar)

        # Table.
        self._table = QTableWidget(0, len(_COLUMNS))
        self._table.setHorizontalHeaderLabels(_COLUMNS)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QTableWidget.SelectRows)
        self._table.setSelectionMode(QTableWidget.ExtendedSelection)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, len(_COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self._table.setContextMenuPolicy(Qt.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._context_menu)
        self._table.doubleClicked.connect(
            lambda _i: self._analyze_selected())
        v.addWidget(self._table, 1)

        self._count_label = QLabel("")
        self._count_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        v.addWidget(self._count_label)

    # -- data ---------------------------------------------------------------

    def _current_filter(self) -> Optional[str]:
        return _FILTERS[self._filter_combo.currentIndex()][1]

    def _visible_records(self) -> List[RecordingSession]:
        """Records after the paradigm filter, newest first."""
        f = self._current_filter()
        if f == "_untagged_":
            records = [r for r in self._library.list_records(None)
                       if not r.paradigm]
        else:
            records = self._library.list_records(f)
        return sorted(records, key=lambda r: r.created_at, reverse=True)

    def reload(self) -> None:
        records = self._visible_records()
        self._table.setRowCount(len(records))
        for row, rec in enumerate(records):
            items = [
                rec.filename,
                rec.created_at.replace("T", " "),
                format_duration(rec.duration_sec),
                format_size(rec.size_bytes),
                rec.paradigm_label,
                rec.status,
            ]
            for col, text in enumerate(items):
                item = QTableWidgetItem(text)
                if col == 0:
                    item.setData(Qt.UserRole, rec)
                item.setToolTip(rec.path)
                self._table.setItem(row, col, item)
        self._count_label.setText(
            f"{len(records)} recording(s)" +
            (" — right-click a row for tag/delete/analyze" if records else ""))

    def _selected_records(self) -> List[RecordingSession]:
        rows = sorted({i.row() for i in self._table.selectedIndexes()})
        records = []
        for row in rows:
            item = self._table.item(row, 0)
            rec = item.data(Qt.UserRole) if item else None
            if rec is not None:
                records.append(rec)
        return records

    # -- actions ------------------------------------------------------------

    def _add_external(self) -> None:
        pattern = " ".join(f"*{e}" for e in video_extensions())
        files, _ = QFileDialog.getOpenFileNames(
            self, "Add existing videos", "", f"Video files ({pattern})")
        for path in files:
            self._library.register_external(path)
        self.reload()

    def _retag_selected(self) -> None:
        records = self._selected_records()
        if not records:
            return
        self._run_tag_menu(records)

    def _run_tag_menu(self, records: List[RecordingSession]) -> None:
        menu = QMenu(self)
        menu.addAction("(untagged)")
        for key, label in PARADIGM_LABELS.items():
            menu.addAction(label)
        chosen = menu.exec_(
            self._tag_btn.mapToGlobal(self._tag_btn.rect().bottomLeft()))
        if chosen is None:
            return
        text = chosen.text()
        paradigm = None if text == "(untagged)" else \
            {label: key for key, label in PARADIGM_LABELS.items()}[text]
        for rec in records:
            self._library.set_tag(rec.id, paradigm)
        self.reload()

    def _open_folder(self) -> None:
        records = self._selected_records()
        if not records:
            return
        folder = os.path.dirname(records[0].path)
        if not os.path.isdir(folder):
            QMessageBox.warning(self, "Folder missing",
                                f"The containing folder does not exist:\n{folder}")
            return
        if sys.platform == "win32":
            os.startfile(folder)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])

    def _delete_selected(self) -> None:
        records = self._selected_records()
        if not records:
            return
        n = len(records)
        resp = QMessageBox.question(
            self, "Delete recording(s)?",
            f"Delete {n} recording(s) from disk and from the library?\n\n"
            "This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if resp != QMessageBox.Yes:
            return
        for rec in records:
            try:
                if rec.exists:
                    os.remove(rec.path)
            except OSError as exc:
                QMessageBox.warning(self, "Delete failed",
                                    f"Could not remove file:\n{rec.path}\n{exc}")
            self._library.remove(rec.id)
        self.reload()

    def _analyze_selected(self) -> None:
        records = self._selected_records()
        if not records:
            return
        paths = [r.path for r in records if r.exists]
        if not paths:
            QMessageBox.information(self, "Nothing to analyze",
                                    "Selected files are missing from disk.")
            return
        self.analyze_requested.emit(paths)

    def _context_menu(self, pos) -> None:
        records = self._selected_records()
        if not records:
            return
        menu = QMenu(self)
        act_analyze = menu.addAction("Analyze Selected")
        act_open = menu.addAction("Open Folder")
        act_tag = menu.addAction("Set Tag…")
        menu.addSeparator()
        act_delete = menu.addAction("Delete")
        chosen = menu.exec_(self._table.viewport().mapToGlobal(pos))
        if chosen == act_analyze:
            self._analyze_selected()
        elif chosen == act_open:
            self._open_folder()
        elif chosen == act_tag:
            self._retag_selected()
        elif chosen == act_delete:
            self._delete_selected()
