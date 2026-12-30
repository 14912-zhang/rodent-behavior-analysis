# -*- coding: utf-8 -*-
"""Generic RodentFlow calibration editor for all 27 tasks.

The editor is driven entirely by the engine's setup ABI:

- ``rf_catalogue`` gives the task list, arena kinds, phases, markers and
  default arena sizes;
- ``rf_default_setup`` gives a task's default calibration and complete params;
- ``rf_setup_view`` returns the zones, draggable handles, tracked region and
  the engine-read calibration/params;
- ``rf_move_handle`` moves one handle to a normalized frame point and returns
  the new view.

Because the handle rules (corners, circle centre/edge, plus/Y/T maze points,
divider handles, marker points) live in the engine, this dialog needs no
per-task code. The camera frame is drawn fitted; zones are overlays and handles
are drag targets.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF,
)
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from external.rodentflow_forms import (
    CHOICE, NOTE_KIND, NUMBER, ONSETS_KIND, PERCENT, TOGGLE, FormContext, FormRow,
    ParamValues, common_rows, rows_for,
)
from external.rodentflow_l10n import english, translate_view_titles


ARENA_LABELS = {
    "rectangle": "Rectangle",
    "circle": "Circle",
    "plusMaze": "Plus maze",
    "yMaze": "Y maze",
    "tMaze": "T maze",
    "none": "No calibration (full frame)",
}

HANDLE_COLORS = {
    "arena": QColor("#ffd60a"),
    "open": QColor("#00c8e6"),
    "divider": QColor("#af52de"),
    "marker": QColor("#00c8e6"),
}

ZONE_COLORS = {
    "center": QColor("#5d65f1"),
    "periphery": QColor("#23a3b0"),
    "corner": QColor("#23a3b0"),
    "shelter": QColor("#23a3b0"),
    "social": QColor("#f26b61"),
    "interaction": QColor("#f26b61"),
    "novel": QColor("#f59e1b"),
    "choice": QColor("#f59e1b"),
    "cue": QColor("#f59e1b"),
    "familiar": QColor("#0072b2"),
    "open": QColor("#f2b31a"),
    "arm": QColor("#5d65f1"),
    "light": QColor("#fac72e"),
    "dark": QColor("#4d526b"),
    "target": QColor("#009e73"),
    "quadrant": QColor("#009e73"),
    "object": QColor("#8e8e93"),
    "cup": QColor("#8e8e93"),
    "hole": QColor("#8e8e93"),
    "arena": QColor("#8e8e93"),
    "chamber": QColor("#8e8e93"),
}


def _zone_color(role: str) -> QColor:
    return ZONE_COLORS.get(str(role or "").lower(), QColor("#8e8e93"))


class CalibrationCanvas(QWidget):
    """Frame + zone outlines + draggable setup handles and host objects.

    Interaction and drawing mirror the official Windows app
    (MainWindow.xaml.cs): the engine is called on every pointer move while
    dragging, the overlay is rebuilt from its reply, and the host only does
    the aspect-fit coordinate mapping.
    """

    handle_moved = pyqtSignal(str, float, float)   # id, normalized x/y
    extra_marker_moved = pyqtSignal(str, float, float)  # objC/objD, x/y

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(560, 420)
        self.setMouseTracking(True)
        self._pixmap: Optional[QPixmap] = None
        self._scaled_cache: Optional[QPixmap] = None
        self._cache_key: Optional[tuple] = None
        self._frame_size = (640, 480)
        self._zones: List[Dict[str, Any]] = []
        self._handles: List[Dict[str, Any]] = []
        self._extra_markers: List[Dict[str, Any]] = []
        self._calibration: Dict[str, Any] = {}
        self._region: Optional[Dict[str, Any]] = None
        self._selected: Optional[str] = None
        self._selected_extra = False
        self._drag_point: Optional[tuple] = None

    def set_frame(self, bgr_frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(image)
        self._frame_size = (width, height)
        self._scaled_cache = None
        self._cache_key = None
        self.update()

    def resizeEvent(self, event) -> None:
        self._scaled_cache = None
        self._cache_key = None
        super().resizeEvent(event)

    def set_view(self, view: Dict[str, Any]) -> None:
        self._zones = list(view.get("zones") or [])
        self._handles = list(view.get("handles") or [])
        self._calibration = dict(view.get("calibration") or {})
        self._region = view.get("region")
        self.update()

    def set_extra_markers(self, markers: List[Dict[str, Any]]) -> None:
        """C/D object markers that the engine does not expose as handles."""
        self._extra_markers = list(markers or [])
        self.update()

    def _scaled_pixmap(self) -> QPixmap:
        # Cache the fitted pixmap: _image_rect runs on every mouse move and
        # paint, so allocating a scaled copy each time would stall dragging.
        key = (self.width(), self.height())
        if self._scaled_cache is None or self._cache_key != key:
            self._scaled_cache = self._pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self._cache_key = key
        return self._scaled_cache

    def _image_rect(self):
        if self._pixmap is None:
            return 0.0, 0.0, 1.0
        scaled = self._scaled_pixmap()
        x = (self.width() - scaled.width()) / 2.0
        y = (self.height() - scaled.height()) / 2.0
        return x, y, scaled.width() / float(self._pixmap.width())

    def _to_normalized(self, pos):
        x, y, scale = self._image_rect()
        width, height = self._frame_size
        nx = (pos.x() - x) / max(scale * width, 1e-6)
        ny = (pos.y() - y) / max(scale * height, 1e-6)
        return min(1.0, max(0.0, nx)), min(1.0, max(0.0, ny))

    def _nearest(self, items, pos, id_key):
        x, y, scale = self._image_rect()
        width, height = self._frame_size
        best = None
        best_dist = 12.0
        for item in items:
            ix, iy = item.get("x"), item.get("y")
            if ix is None or iy is None:
                continue
            hx = x + float(ix) * width * scale
            hy = y + float(iy) * height * scale
            dist = ((pos.x() - hx) ** 2 + (pos.y() - hy) ** 2) ** 0.5
            if dist <= best_dist:
                best_dist = dist
                best = item
        return best

    def _handle_at(self, pos):
        return self._nearest(self._handles, pos, "id")

    def _extra_at(self, pos):
        return self._nearest(self._extra_markers, pos, "key")

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        handle = self._handle_at(event.pos())
        if handle:
            self._selected = str(handle.get("id"))
            self._selected_extra = False
        else:
            extra = self._extra_at(event.pos())
            if not extra:
                return
            self._selected = str(extra.get("key"))
            self._selected_extra = True
        self._drag_point = self._to_normalized(event.pos())
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._selected and self._drag_point is not None:
            nx, ny = self._to_normalized(event.pos())
            self._drag_point = (nx, ny)
            # Official app: rf_move_handle on every pointer move, not only on
            # release, so zones/region/scale follow the handle live.
            if self._selected_extra:
                self.extra_marker_moved.emit(self._selected, nx, ny)
            else:
                self.handle_moved.emit(self._selected, nx, ny)
            self.update()
            return
        self._update_hover_tooltip(event.pos())

    def _update_hover_tooltip(self, pos) -> None:
        item = self._handle_at(pos) or self._extra_at(pos)
        if item is None:
            if self.toolTip():
                self.setToolTip("")
            return
        label = str(item.get("label") or "")
        title = str(item.get("title") or "")
        if not title and item.get("role"):
            title = str(item.get("role"))
        text = "{} — {}".format(label, title) if title else label
        if self.toolTip() != text:
            self.setToolTip(text)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._selected:
            self._selected = None
            self._selected_extra = False
            self._drag_point = None
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f1f5f9"))
        if self._pixmap is None:
            painter.end()
            return
        x, y, scale = self._image_rect()
        scaled = self._scaled_pixmap()
        painter.drawPixmap(QRectF(x, y, scaled.width(), scaled.height()),
                           scaled, QRectF(scaled.rect()))
        width, height = self._frame_size
        default_font = painter.font()

        def normalized_point(point):
            return QPointF(x + float(point[0]) * width * scale,
                           y + float(point[1]) * height * scale)

        def draw_chip(text, anchor, color, centered):
            # Official AddLabel: black alpha-150 chip, corner radius 3,
            # padding (4, 1), 11 px text.
            font = QFont(default_font)
            font.setPixelSize(11)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            chip = QRectF(0, 0, metrics.horizontalAdvance(text) + 8,
                          metrics.height() + 2)
            if centered:
                chip.moveCenter(anchor)
            else:
                chip.moveTo(anchor.x() + 2, anchor.y() + 2)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 150))
            painter.drawRoundedRect(chip, 3, 3)
            painter.setPen(QPen(color))
            painter.drawText(chip, Qt.AlignCenter, text)

        # Draw order as in the official DrawOverlay: region, zones, arena
        # outline, handles (handles last so they stay on top).

        # Recognition region (dashed orange, hidden when it is the full frame).
        region = self._region
        if region and region.get("w") and region.get("h"):
            rx, ry = float(region["x"]), float(region["y"])
            rw, rh = float(region["w"]), float(region["h"])
            full_frame = (rx <= 1e-6 and ry <= 1e-6 and
                          rx + rw >= 1 - 1e-6 and ry + rh >= 1 - 1e-6)
            if not full_frame:
                pen = QPen(QColor("#ffa500"), 1.5)
                pen.setDashPattern([5, 4])
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                rect = QRectF(x + rx * width * scale, y + ry * height * scale,
                              rw * width * scale, rh * height * scale)
                painter.drawRect(rect)
                draw_chip("Recognition region", QPointF(rect.x(), rect.y()),
                          QColor("#ffa500"), centered=False)

        # Zones: role colour, translucent fill, dashed outline-only zones.
        for zone in self._zones:
            points = []
            for point in zone.get("outline") or []:
                if point and point[0] is not None and point[1] is not None:
                    points.append(normalized_point((point[0], point[1])))
            if len(points) < 3:
                continue
            color = _zone_color(str(zone.get("role") or ""))
            outline_only = bool(zone.get("outlineOnly"))
            is_hole = str(zone.get("role") or "").lower() == "hole"
            if outline_only:
                pen = QPen(color, 1)
                pen.setDashPattern([4, 3])
            else:
                pen = QPen(color, 1.5)
            painter.setPen(pen)
            if not outline_only and not is_hole:
                fill = QColor(color)
                fill.setAlpha(46)
                painter.setBrush(QBrush(fill))
            else:
                painter.setBrush(Qt.NoBrush)
            painter.drawPolygon(QPolygonF(points))
            center = zone.get("center")
            title = zone.get("title") or ""
            if (zone.get("showsLabel") and title and center
                    and center[0] is not None and center[1] is not None):
                draw_chip(title, normalized_point((center[0], center[1])),
                          QColor("white"), centered=True)

        # Arena outline (dashed yellow [7,5]), as in the Windows app.
        calibration = self._calibration or {}
        kind = str(calibration.get("kind") or "")
        arena_pen = QPen(QColor("#ffd60a"), 2)
        arena_pen.setDashPattern([7, 5])
        if kind == "rectangle":
            corners = calibration.get("corners") or []
            points = [normalized_point((c["x"], c["y"])) for c in corners
                      if isinstance(c, dict) and c.get("x") is not None]
            if len(points) >= 4:
                painter.setPen(arena_pen)
                painter.drawPolygon(QPolygonF(points))
        elif kind == "circle":
            center = calibration.get("circleCenter") or {}
            edge = calibration.get("circleEdge") or {}
            if center.get("x") is not None and edge.get("x") is not None:
                c = normalized_point((center["x"], center["y"]))
                e = normalized_point((edge["x"], edge["y"]))
                radius = ((e.x() - c.x()) ** 2 + (e.y() - c.y()) ** 2) ** 0.5
                painter.setPen(arena_pen)
                painter.drawEllipse(c, radius, radius)
                painter.setPen(QPen(QColor(255, 214, 10, 178), 1.5))
                painter.drawLine(c, e)
        elif kind in ("plusMaze", "yMaze", "tMaze"):
            maze = calibration.get("mazePoints") or []
            points = [normalized_point((p["x"], p["y"])) for p in maze
                      if isinstance(p, dict) and p.get("x") is not None]
            if points:
                painter.setPen(arena_pen)
                for point in points[1:]:
                    painter.drawLine(points[0], point)

        # Handles: 22 px dot, black alpha-220 stroke, bold label centred inside.
        handle_font = QFont(default_font)
        handle_font.setPixelSize(11)
        handle_font.setBold(True)
        for handle in self._handles:
            ix, iy = handle.get("x"), handle.get("y")
            if ix is None or iy is None:
                continue
            hx = x + float(ix) * width * scale
            hy = y + float(iy) * height * scale
            color = HANDLE_COLORS.get(str(handle.get("kind")), QColor("#ffd60a"))
            if self._selected == str(handle.get("id")) and self._drag_point:
                hx = x + self._drag_point[0] * width * scale
                hy = y + self._drag_point[1] * height * scale
            painter.setPen(QPen(QColor(0, 0, 0, 220), 1.5))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(hx, hy), 11, 11)
            painter.setFont(handle_font)
            painter.setPen(QPen(QColor("black")))
            painter.drawText(QRectF(hx - 11, hy - 11, 22, 22), Qt.AlignCenter,
                             str(handle.get("label") or ""))

        # Host-side NOR C/D markers (the engine only exposes A/B).
        painter.setFont(default_font)
        for extra in self._extra_markers:
            ix, iy = extra.get("x"), extra.get("y")
            if ix is None or iy is None:
                continue
            hx = x + float(ix) * width * scale
            hy = y + float(iy) * height * scale
            if (self._selected == str(extra.get("key")) and
                    self._selected_extra and self._drag_point):
                hx = x + self._drag_point[0] * width * scale
                hy = y + self._drag_point[1] * height * scale
            color = (QColor("#dc2626") if extra.get("role") == "novel"
                     else QColor("#0891b2"))
            painter.setPen(QPen(QColor("white"), 2))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(hx, hy), 11, 11)
            painter.setPen(QPen(QColor("#0f172a"), 1))
            label = "{} ({})".format(extra.get("label"), extra.get("role"))
            painter.drawText(QPointF(hx + 14, hy - 6), label)
        painter.end()


class RodentFlowCalibrationDialog(QDialog):
    """Task/arena/phase + handle editor for one live calibration."""

    def __init__(self, engine, frame_bgr: np.ndarray, task: str = "open_field",
                 phase: str = "", animals: int = 1, coat: str = "dark",
                 session: Optional[Dict[str, Any]] = None,
                 inference: Optional[Dict[str, Any]] = None,
                 parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("RodentFlow Calibration")
        self.resize(1040, 760)
        self._engine = engine
        self._frame = frame_bgr
        self._frame_height, self._frame_width = frame_bgr.shape[:2]
        self._catalogue = engine.catalogue()
        self._paradigms = self._catalogue.get("paradigms") or []
        self._calibration: Dict[str, Any] = {}
        self._params: Dict[str, Any] = {}
        self._view: Dict[str, Any] = {}
        self._animals = int(animals)
        self._coat = coat
        # Host-side NOR objects. The engine only knows objA/objB; C/D are
        # calibrated, drawn and tracked by the Record path.
        self._extra_markers: Dict[str, tuple] = {}
        self._object_count = 2
        self._novel_object = "B"
        self._object_radius = 2.5
        self._explore_margin = 2.0
        self._inference = dict(inference or {
            "stride": 1, "grayscale": True, "animalCount": self._animals,
            "startTime": 0, "endTime": 0, "region": "arena",
            "arenaMargin": 0.12, "coat": self._coat,
        })
        self._param_rows: List[Dict[str, Any]] = []
        self._param_groups: List[Any] = []
        self._param_update = False
        self._param_timer = QTimer(self)
        self._param_timer.setSingleShot(True)
        self._param_timer.timeout.connect(self._apply_param_change)
        self._setup_ui()
        self._populate_catalogue()
        if session:
            self._apply_session(session)
            self._refresh_view()
        else:
            self._select_task(task)
            self._set_phase(phase)

    # -- ui ---------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        left.setMinimumWidth(360)
        left.setMaximumWidth(560)
        left_layout = QVBoxLayout(left)

        form_box = QGroupBox("Task and arena")
        form = QFormLayout(form_box)
        self._form = form
        self.task_combo = QComboBox()
        self.task_combo.currentIndexChanged.connect(self._task_changed)
        form.addRow("Task:", self.task_combo)
        self.arena_combo = QComboBox()
        self.arena_combo.currentIndexChanged.connect(self._arena_changed)
        form.addRow("Arena:", self.arena_combo)
        self.phase_combo = QComboBox()
        self.phase_combo.currentIndexChanged.connect(self._phase_changed)
        form.addRow("Phase:", self.phase_combo)
        self.size_a = QDoubleSpinBox()
        self.size_b = QDoubleSpinBox()
        for spin in (self.size_a, self.size_b):
            spin.setRange(0.1, 1000.0)
            spin.setDecimals(2)
            spin.valueChanged.connect(self._size_changed)
        form.addRow("Width (1 → 2), cm:", self.size_a)
        form.addRow("Height (2 → 3), cm:", self.size_b)
        left_layout.addWidget(form_box)

        geometry_row = QHBoxLayout()
        self.button_fill = QPushButton("Fill frame")
        self.button_fill.clicked.connect(self._fill_frame)
        geometry_row.addWidget(self.button_fill)
        self.button_reset = QPushButton("Reset positions")
        self.button_reset.clicked.connect(self._reset_setup)
        geometry_row.addWidget(self.button_reset)
        geometry_row.addStretch(1)
        left_layout.addLayout(geometry_row)

        self.objects_box = QGroupBox("Objects (Novel Object Recognition)")
        object_form = QFormLayout(self.objects_box)
        self.object_count_spin = QSpinBox()
        self.object_count_spin.setRange(2, 4)
        self.object_count_spin.setValue(2)
        self.object_count_spin.valueChanged.connect(self._object_count_changed)
        object_form.addRow("Object count:", self.object_count_spin)
        self.novel_combo = QComboBox()
        for key in ("A", "B", "C", "D"):
            self.novel_combo.addItem(key, key)
        self.novel_combo.setCurrentText("B")
        self.novel_combo.currentIndexChanged.connect(self._novel_object_changed)
        object_form.addRow("Novel object:", self.novel_combo)
        self.object_radius_spin = QDoubleSpinBox()
        self.object_radius_spin.setRange(0.0, 100.0)
        self.object_radius_spin.setDecimals(2)
        self.object_radius_spin.setValue(2.5)
        self.object_radius_spin.valueChanged.connect(self._object_params_changed)
        object_form.addRow("Object radius (cm):", self.object_radius_spin)
        self.explore_margin_spin = QDoubleSpinBox()
        self.explore_margin_spin.setRange(0.0, 100.0)
        self.explore_margin_spin.setDecimals(2)
        self.explore_margin_spin.setValue(2.0)
        self.explore_margin_spin.valueChanged.connect(self._object_params_changed)
        object_form.addRow("Explore margin (cm):", self.explore_margin_spin)
        self.objects_box.setVisible(False)
        left_layout.addWidget(self.objects_box)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(240)
        scroll_host = QWidget()
        scroll_layout = QVBoxLayout(scroll_host)
        self.task_form_box = QGroupBox("Task settings")
        self.task_form_layout = QVBoxLayout(self.task_form_box)
        scroll_layout.addWidget(self.task_form_box)
        self.common_form_box = QGroupBox("Analysis window")
        self.common_form_layout = QVBoxLayout(self.common_form_box)
        scroll_layout.addWidget(self.common_form_box)
        scroll_layout.addStretch(1)
        scroll.setWidget(scroll_host)
        left_layout.addWidget(scroll, 1)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.canvas = CalibrationCanvas()
        self.canvas.handle_moved.connect(self._handle_moved)
        self.canvas.extra_marker_moved.connect(self._extra_marker_moved)
        right_layout.addWidget(self.canvas, 1)
        self.legend_label = QLabel("")
        self.legend_label.setWordWrap(True)
        right_layout.addWidget(self.legend_label)
        self.scale_label = QLabel("")
        right_layout.addWidget(self.scale_label)
        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        right_layout.addWidget(self.hint_label)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        right_layout.addWidget(self.status_label)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([440, 620])
        layout.addWidget(splitter, 1)

        buttons = QHBoxLayout()
        self.button_load = QPushButton("Load session.json...")
        self.button_load.clicked.connect(self._load_session)
        buttons.addWidget(self.button_load)
        self.button_save = QPushButton("Save session.json...")
        self.button_save.clicked.connect(self._save_session)
        buttons.addWidget(self.button_save)
        buttons.addStretch(1)
        self.button_ok = QPushButton("OK")
        self.button_ok.clicked.connect(self.accept)
        buttons.addWidget(self.button_ok)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)

    def _populate_catalogue(self) -> None:
        self.task_combo.blockSignals(True)
        for paradigm in self._paradigms:
            self.task_combo.addItem(
                "{} ({})".format(paradigm.get("englishName") or paradigm.get("title"),
                                 paradigm.get("id")), paradigm.get("id"))
        self.task_combo.blockSignals(False)
        self.canvas.set_frame(self._frame)

    # -- task parameter forms ---------------------------------------------

    @staticmethod
    def _clear_layout(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            else:
                child = item.layout()
                if child is not None:
                    RodentFlowCalibrationDialog._clear_layout(child)

    def _build_parameter_forms(self) -> None:
        self._clear_layout(self.task_form_layout)
        self._clear_layout(self.common_form_layout)
        self._param_rows = []
        self._param_groups = []
        task = str(self.task_combo.currentData() or "")
        for groups, target in ((rows_for(task), self.task_form_layout),
                               (common_rows(task), self.common_form_layout)):
            for group in groups:
                if group.title:
                    box = QGroupBox(group.title)
                    if group.folded:
                        box.setCheckable(True)
                        box.setChecked(True)
                else:
                    box = QWidget()
                layout = QVBoxLayout(box)
                for row in group.rows:
                    row_widget = self._make_param_row(row, layout)
                    if row_widget is not None:
                        entry = next(
                            (item for item in self._param_rows
                             if item.get("row") is row), None)
                        if entry is None:
                            entry = {"row": row, "widget": row_widget}
                            self._param_rows.append(entry)
                        entry["group"] = box
                self._param_groups.append(box)
                target.addWidget(box)
        self._update_param_visibility()

    def _make_param_row(self, row: FormRow, layout) -> Optional[QWidget]:
        if row.kind == NOTE_KIND:
            widget = QLabel(row.label)
            widget.setWordWrap(True)
            widget.setStyleSheet("color: #64748b; font-style: italic;")
            layout.addWidget(widget)
            return widget

        widget = QWidget()
        row_layout = QHBoxLayout(widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel(row.label)
        label.setWordWrap(True)
        row_layout.addWidget(label, 1)
        context = FormContext(self._phase(), self._params)

        if row.kind == NUMBER:
            if row.integer:
                control = QSpinBox()
                control.setRange(int(row.minimum), int(row.maximum))
                control.setSingleStep(int(row.step) if row.step else 1)
            else:
                control = QDoubleSpinBox()
                control.setRange(float(row.minimum), float(row.maximum))
                control.setDecimals(3)
                control.setSingleStep(
                    float(row.step) if row.step else
                    (1.0 if row.maximum - row.minimum > 5 else 0.1))
            control.valueChanged.connect(
                lambda value, r=row: self._param_edited(r, value))
            row_layout.addWidget(control, 0)
            self._attach_row_meta(widget, label, control, row, context)
            layout.addWidget(widget)
            return widget

        if row.kind == PERCENT:
            control = QSlider(Qt.Horizontal)
            control.setRange(0, 1000)
            control.setSingleStep(int(
                (row.step or 0.01) / max(row.maximum - row.minimum, 1e-9) * 1000))
            percent = QLabel("")
            percent.setMinimumWidth(42)
            control.valueChanged.connect(
                lambda value, r=row, p=percent: self._param_percent_edited(r, value, p))
            row_layout.addWidget(control, 1)
            row_layout.addWidget(percent, 0)
            self._attach_row_meta(widget, label, control, row, context, percent)
            layout.addWidget(widget)
            return widget

        if row.kind == CHOICE:
            control = QComboBox()
            for option in row.options:
                control.addItem(option.label, option.value)
            control.currentIndexChanged.connect(
                lambda _index, r=row, c=control: self._param_choice_edited(r, c))
            row_layout.addWidget(control, 0)
            self._attach_row_meta(widget, label, control, row, context)
            layout.addWidget(widget)
            return widget

        if row.kind == TOGGLE:
            control = QCheckBox()
            control.clicked.connect(
                lambda checked, r=row: self._param_toggle_edited(r, checked))
            row_layout.addWidget(control, 0)
            self._attach_row_meta(widget, label, control, row, context)
            layout.addWidget(widget)
            return widget

        if row.kind == ONSETS_KIND:
            control = QLineEdit()
            control.setPlaceholderText(row.help)
            control.editingFinished.connect(
                lambda r=row, c=control: self._param_onsets_edited(r, c))
            row_layout.addWidget(control, 1)
            self._attach_row_meta(widget, label, control, row, context)
            layout.addWidget(widget)
            return widget

        return None

    def _attach_row_meta(self, widget, label, control, row, context,
                         extra=None) -> None:
        if row.help:
            control.setToolTip(row.help)
        label.setText(row.title(context))
        stored = {
            "row": row, "widget": widget, "label": label,
            "control": control, "extra": extra,
        }
        widget.setProperty("param_meta", stored)
        # The dict in _param_rows is replaced with this richer one below.
        self._param_rows = [entry for entry in self._param_rows
                           if entry.get("control") is not control]
        self._param_rows.append(stored)
        widget.setVisible(row.visible(context))
        control.setVisible(row.visible(context))
        label.setVisible(row.visible(context))

    def _param_context(self) -> FormContext:
        return FormContext(self._phase(), self._params)

    def _param_entry(self, row: FormRow):
        for entry in self._param_rows:
            if entry.get("row") is row:
                return entry
        return None

    def _sync_param_controls(self) -> None:
        if not self._param_rows:
            return
        self._param_update = True
        context = self._param_context()
        try:
            for entry in self._param_rows:
                row = entry["row"]
                widget = entry.get("widget")
                if row.kind == NOTE_KIND:
                    widget.setVisible(row.visible(context))
                    continue
                label = entry.get("label")
                control = entry.get("control")
                label.setText(row.title(context))
                label.setVisible(True)
                control.setVisible(True)
                if row.kind == NUMBER:
                    value = ParamValues.number(self._params, row.key)
                    if value is None:
                        value = row.fallback if row.fallback is not None else row.minimum
                    control.blockSignals(True)
                    control.setValue(int(round(value)) if row.integer else float(value))
                    control.blockSignals(False)
                elif row.kind == PERCENT:
                    value = ParamValues.number(self._params, row.key)
                    if value is None:
                        value = row.fallback if row.fallback is not None else row.minimum
                    span = max(row.maximum - row.minimum, 1e-9)
                    control.blockSignals(True)
                    control.setValue(int(round((value - row.minimum) / span * 1000)))
                    control.blockSignals(False)
                    extra = entry.get("extra")
                    if extra is not None:
                        extra.setText("{:.0f}%".format(value * 100))
                elif row.kind == CHOICE:
                    value = self._params.get(row.key)
                    control.blockSignals(True)
                    index = next((i for i, option in enumerate(row.options)
                                  if ParamValues._same(option.value, value)), 0)
                    control.setCurrentIndex(index)
                    control.blockSignals(False)
                elif row.kind == TOGGLE:
                    enabled = (row.get_toggle(self._params)
                               if row.get_toggle is not None
                               else ParamValues.flag(self._params, row.key) is True)
                    control.blockSignals(True)
                    control.setChecked(bool(enabled))
                    control.blockSignals(False)
                elif row.kind == ONSETS_KIND:
                    values = ParamValues.onsets(self._params, row.key)
                    control.setText(", ".join(
                        "{:g}".format(value) for value in values))
                widget.setVisible(row.visible(context))
        finally:
            self._param_update = False

    def _update_param_visibility(self) -> None:
        if not self._param_rows:
            return
        context = self._param_context()
        for entry in self._param_rows:
            row = entry["row"]
            widget = entry.get("widget")
            visible = row.visible(context)
            widget.setVisible(visible)
        for group in self._param_groups:
            if not isinstance(group, QGroupBox):
                continue
            children = [entry for entry in self._param_rows
                        if entry.get("group") is group]
            group.setVisible(any(entry["row"].visible(context)
                                 for entry in children))

    def _schedule_param_change(self) -> None:
        self._param_timer.start(150)

    def _param_edited(self, row: FormRow, value) -> None:
        if self._param_update:
            return
        ParamValues.set_number(self._params, row.key, float(value),
                               integer=row.integer)
        self._update_param_visibility()
        self._schedule_param_change()

    def _param_percent_edited(self, row: FormRow, value: int,
                              label: QLabel) -> None:
        if self._param_update:
            return
        fraction = value / 1000.0
        real = row.minimum + fraction * (row.maximum - row.minimum)
        label.setText("{:.0f}%".format(real * 100))
        ParamValues.set_number(self._params, row.key, round(real, 4))
        self._update_param_visibility()
        self._schedule_param_change()

    def _param_choice_edited(self, row: FormRow, combo: QComboBox) -> None:
        if self._param_update:
            return
        value = combo.currentData()
        ParamValues.set_choice(self._params, row.key, value)
        if row.key == "novelObject" and self._is_nor():
            self._novel_object = str(value or "B")
            self._sync_object_controls()
            self._sync_canvas_objects()
        self._update_param_visibility()
        self._schedule_param_change()

    def _param_toggle_edited(self, row: FormRow, checked: bool) -> None:
        if self._param_update:
            return
        if row.set_toggle is not None:
            row.set_toggle(self._params, bool(checked))
        else:
            self._params[row.key] = bool(checked)
        self._update_param_visibility()
        self._schedule_param_change()

    def _param_onsets_edited(self, row: FormRow, edit: QLineEdit) -> None:
        if self._param_update:
            return
        values, bad = ParamValues.parse_onsets(edit.text())
        if bad is not None:
            self.status_label.setText(
                "'{}' is not a time in seconds. Nothing was changed.".format(bad))
            self._sync_param_controls()
            return
        ParamValues.set_onsets(self._params, row.key, values)
        self._update_param_visibility()
        self._schedule_param_change()

    def _apply_param_change(self) -> None:
        if not self._param_update:
            self._refresh_view()

    def _fill_frame(self) -> None:
        if str(self._calibration.get("kind") or "") != "rectangle":
            return
        self._calibration["corners"] = [
            {"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 0.0},
            {"x": 1.0, "y": 1.0}, {"x": 0.0, "y": 1.0},
        ]
        self._refresh_view()

    # -- catalogue helpers ------------------------------------------------

    def _entry(self) -> Dict[str, Any]:
        task = self.task_combo.currentData()
        return next((p for p in self._paradigms if p.get("id") == task), {})

    # -- NOR host objects -------------------------------------------------

    def _is_nor(self) -> bool:
        return str(self.task_combo.currentData() or "") == \
            "novel_object_recognition"

    def _update_objects_visibility(self) -> None:
        self.objects_box.setVisible(self._is_nor())

    def _object_role(self, key: str) -> str:
        label = key[-1:].upper() if key.lower().startswith("obj") else key.upper()
        return "novel" if label == self._novel_object.upper() else "familiar"

    def _marker_xy(self, value) -> Optional[tuple]:
        if isinstance(value, dict):
            if value.get("x") is None or value.get("y") is None:
                return None
            return float(value["x"]), float(value["y"])
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return float(value[0]), float(value[1])
        return None

    def _arena_point(self, u: float, v: float) -> tuple:
        """Map an arena-relative point to normalized frame coordinates."""
        calibration = self._calibration
        corners = calibration.get("corners") or []
        if str(calibration.get("kind") or "") == "rectangle" and len(corners) == 4:
            points = [self._marker_xy(corner) for corner in corners]
            if all(point is not None for point in points):
                tl, tr, br, bl = points
                x = (tl[0] * (1 - u) * (1 - v) + tr[0] * u * (1 - v) +
                     br[0] * u * v + bl[0] * (1 - u) * v)
                y = (tl[1] * (1 - u) * (1 - v) + tr[1] * u * (1 - v) +
                     br[1] * u * v + bl[1] * (1 - u) * v)
                return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))
        return min(1.0, max(0.0, u)), min(1.0, max(0.0, v))

    def _ensure_extra_markers(self) -> None:
        if not self._is_nor():
            return
        markers = self._calibration.setdefault("markers", {})
        defaults = {"objC": (0.3, 0.7), "objD": (0.7, 0.7)}
        wanted = ["objC", "objD"][:max(0, self._object_count - 2)]
        for key in wanted:
            if key not in self._extra_markers:
                stored = self._marker_xy(markers.get(key))
                if stored is None:
                    stored = self._arena_point(*defaults[key])
                self._extra_markers[key] = stored
            markers[key] = {"x": self._extra_markers[key][0],
                            "y": self._extra_markers[key][1]}
        for key in ("objC", "objD"):
            if key not in wanted:
                self._extra_markers.pop(key, None)
                markers.pop(key, None)

    def _merge_extra_markers(self) -> None:
        if not self._is_nor() or self._object_count < 3:
            return
        markers = self._calibration.setdefault("markers", {})
        for key, (x, y) in self._extra_markers.items():
            markers[key] = {"x": float(x), "y": float(y)}

    def _sync_canvas_objects(self) -> None:
        extras = []
        if self._is_nor() and self._object_count > 2:
            for key in ("objC", "objD")[:max(0, self._object_count - 2)]:
                point = self._extra_markers.get(key)
                if point is None:
                    continue
                extras.append({
                    "key": key, "label": key[-1].upper(),
                    "x": point[0], "y": point[1],
                    "role": self._object_role(key),
                })
        self.canvas.set_extra_markers(extras)

    def _sync_object_controls(self) -> None:
        self.object_count_spin.blockSignals(True)
        self.object_count_spin.setValue(int(self._object_count))
        self.object_count_spin.blockSignals(False)
        self.novel_combo.blockSignals(True)
        index = self.novel_combo.findData(self._novel_object)
        if index < 0:
            index = 0
        self.novel_combo.setCurrentIndex(index)
        self.novel_combo.blockSignals(False)
        self.object_radius_spin.blockSignals(True)
        self.object_radius_spin.setValue(float(self._object_radius))
        self.object_radius_spin.blockSignals(False)
        self.explore_margin_spin.blockSignals(True)
        self.explore_margin_spin.setValue(float(self._explore_margin))
        self.explore_margin_spin.blockSignals(False)

    def _sync_object_fields_from_params(self) -> None:
        params = self._params or {}
        self._novel_object = str(params.get("novelObject") or self._novel_object or "B")
        if self._novel_object.upper() not in ("A", "B"):
            self._novel_object = "B"
        self._object_radius = float(params.get("objectRadius") or self._object_radius)
        self._explore_margin = float(params.get("exploreMargin") or self._explore_margin)

    def _object_count_changed(self, value: int) -> None:
        self._object_count = max(2, min(4, int(value)))
        if self._novel_object.upper() not in tuple("ABCD"[:self._object_count]):
            self._novel_object = "B"
        self._ensure_extra_markers()
        self._sync_canvas_objects()
        self.canvas.update()
        self._sync_object_controls()

    def _novel_object_changed(self) -> None:
        self._novel_object = str(self.novel_combo.currentData() or "B")
        allowed = tuple("ABCD"[:self._object_count])
        if self._novel_object.upper() not in allowed:
            self._novel_object = "B"
            self.novel_combo.blockSignals(True)
            index = self.novel_combo.findData(self._novel_object)
            self.novel_combo.setCurrentIndex(index if index >= 0 else 0)
            self.novel_combo.blockSignals(False)
        if self._novel_object.upper() in ("A", "B"):
            self._params["novelObject"] = self._novel_object.upper()
        self._sync_canvas_objects()
        self.canvas.update()

    def _object_params_changed(self) -> None:
        self._object_radius = float(self.object_radius_spin.value())
        self._explore_margin = float(self.explore_margin_spin.value())
        self._params["objectRadius"] = self._object_radius
        self._params["exploreMargin"] = self._explore_margin
        # Refresh the engine's A/B object and exploration zones.
        self._refresh_view()

    def _extra_marker_moved(self, key: str, x: float, y: float) -> None:
        if not self._is_nor():
            return
        self._extra_markers[key] = (x, y)
        self._merge_extra_markers()
        self._sync_canvas_objects()
        self.canvas.update()

    def _task_changed(self) -> None:
        entry = self._entry()
        # A different task brings its own complete parameter set; never carry
        # the previous task's params into rf_default_setup.
        self._params = {}
        self._calibration = {}
        self._extra_markers = {}
        self._object_count = 2
        self._novel_object = "B"
        self._object_radius = 2.5
        self._explore_margin = 2.0
        self._update_objects_visibility()
        if not entry.get("isGroup"):
            self._animals = int(entry.get("animalCount") or 1)
        if self._animals == 2 and self._coat == "white":
            self._coat = "dark"
        elif self._animals == 1 and self._coat == "darkWhite":
            self._coat = "dark"
        self.arena_combo.blockSignals(True)
        self.arena_combo.clear()
        for kind in entry.get("arenaKinds") or []:
            self.arena_combo.addItem(ARENA_LABELS.get(kind, kind), kind)
        default = entry.get("defaultArena")
        index = self.arena_combo.findData(default)
        if index >= 0:
            self.arena_combo.setCurrentIndex(index)
        self.arena_combo.blockSignals(False)
        self.phase_combo.blockSignals(True)
        self.phase_combo.clear()
        for phase in entry.get("phases") or []:
            self.phase_combo.addItem(
                english(str(phase.get("title") or phase.get("key"))),
                phase.get("key"))
        self.phase_combo.blockSignals(False)
        index = self.phase_combo.findData(self._phase())
        if index >= 0:
            self.phase_combo.setCurrentIndex(index)
        self._reset_setup()
        self._build_parameter_forms()
        self._sync_param_controls()
        self._update_param_visibility()
        if self._is_nor():
            self._sync_object_fields_from_params()
            self._ensure_extra_markers()
            self._sync_object_controls()
            self._sync_canvas_objects()
            self._refresh_view()
        else:
            self._sync_canvas_objects()

    def _arena_changed(self) -> None:
        self._reset_setup()

    def _phase_changed(self) -> None:
        self._refresh_view()
        self._sync_param_controls()
        self._update_param_visibility()

    def _phase(self) -> str:
        key = self.phase_combo.currentData()
        return str(key) if key is not None else ""

    def _session(self) -> Dict[str, Any]:
        return {
            "paradigm": self.task_combo.currentData(),
            "phase": self._phase(),
            "calibration": self._calibration,
            "params": self._params,
            "object_count": self._object_count,
            "novel_object": self._novel_object,
            "object_radius": self._object_radius,
            "explore_margin": self._explore_margin,
            "inference": dict(self._inference),
        }

    def _reset_setup(self) -> None:
        try:
            setup = self._engine.default_setup(
                self.task_combo.currentData(), self._frame_width,
                self._frame_height, arena=self.arena_combo.currentData(),
                params=self._params or None)
        except Exception as exc:
            self.status_label.setText("rf_default_setup: {}".format(exc))
            return
        self._calibration = setup.get("calibration") or {}
        self._params = setup.get("params") or {}
        self._refresh_view()

    def _refresh_view(self) -> None:
        sent = copy.deepcopy(self._params)
        try:
            view = self._engine.setup_view(
                self._session(), self._frame_width, self._frame_height)
        except Exception as exc:
            # Official app surfaces engine errors in the status line, never a
            # modal box (a modal would freeze continuous handle dragging).
            self.status_label.setText("rf_setup_view: {}".format(exc))
            return
        self._adopt_view(view, sent=sent)

    def _adopt_view(self, view: Dict[str, Any],
                    sent: Optional[Dict[str, Any]] = None) -> None:
        """Adopt the engine read-back wholesale, as the official Adopt does."""
        # The engine cannot localize inside a Python host (Bundle.main has no
        # translation resources); reproduce its English titles host-side.
        translate_view_titles(view)
        self._view = view
        self._calibration = view.get("calibration") or self._calibration
        self._params = view.get("params") or self._params
        if self._is_nor():
            radius = ParamValues.number(self._params, "objectRadius")
            margin = ParamValues.number(self._params, "exploreMargin")
            if radius is not None:
                self._object_radius = radius
            if margin is not None:
                self._explore_margin = margin
        refused = (ParamValues.differences(sent, self._params)
                   if sent is not None else None)
        self.canvas.set_view(view)
        self._merge_extra_markers()
        self._sync_canvas_objects()
        self._update_size_fields()
        self._sync_param_controls()
        self._update_param_visibility()
        self._update_canvas_meta()
        ppc = view.get("pixelsPerCM")
        message = "{} | arena: {} | metric: {}{}".format(
            self._entry().get("englishName") or self._entry().get("title"),
            self._calibration.get("kind"),
            "yes" if view.get("isMetric") else "no",
            " | {:.2f} px/cm".format(ppc) if ppc else "")
        if refused:
            message += (" | The engine did not accept {}; the value it will "
                        "use is shown instead.".format(", ".join(sorted(refused))))
        self.status_label.setText(message)

    def _update_canvas_meta(self) -> None:
        # Legend/scale/hint texts mirror MainViewModel.cs (MarkerLegend,
        # ScaleLabel, ArenaHint). Marker titles come from the engine, which
        # runs in English mode (rf_set_language(0)).
        markers = [handle for handle in (self._view.get("handles") or [])
                   if str(handle.get("kind")) == "marker"]
        legend = "   ".join(
            "{} = {}".format(handle.get("label"),
                             handle.get("title") or handle.get("label"))
            for handle in markers)
        self.legend_label.setText(legend)
        ppc = self._view.get("pixelsPerCM")
        if ppc:
            self.scale_label.setText(
                "Scale ≈ {:.1f} pixels per cm ({:.2f} mm per pixel)".format(
                    ppc, 10.0 / ppc))
        elif not self._view.get("isMetric"):
            self.scale_label.setText(
                "Not calibrated: distances and speeds will be in pixels.")
        else:
            self.scale_label.setText("The handles do not describe an arena yet.")
        kind = str(self._calibration.get("kind") or "")
        task = str(self.task_combo.currentData() or "")
        if kind == "none":
            hint = ("Without calibration, coordinates, distance and speed are "
                    "measured in pixels.")
        elif kind == "rectangle" and task == "three_chamber":
            hint = ("Align yellow handles 1–4 to the arena corners. Drag purple "
                    "L/R handles to set the center-chamber dividers "
                    "independently; cyan L/R move the cups.")
        elif kind == "rectangle":
            hint = ("Drag yellow handles 1–4 to the arena's inside corners "
                    "(top-left, top-right, bottom-right, bottom-left).")
        elif kind == "circle":
            hint = ("Place C at the circle center (drag to move together) and "
                    "R on the arena's inner edge.")
        elif kind == "plusMaze":
            hint = ("Place C at the center and N / E / S / W at the arm tips; "
                    "cyan denotes open arms.")
        elif kind == "yMaze":
            hint = "Place J at the three-arm junction and A / B / C at the arm tips."
        elif kind == "tMaze":
            hint = ("Place J at the choice point, S at the start arm, and L / R "
                    "at left and right arm tips.")
        else:
            hint = ""
        self.hint_label.setText(hint)

    def _update_size_fields(self) -> None:
        kind = str(self._calibration.get("kind") or "")
        task = str(self.task_combo.currentData() or "")
        # Headers as in MainViewModel.Dimensions; Fill frame is rectangle-only.
        self.button_fill.setVisible(kind == "rectangle")
        if kind == "circle" and task == "elevated_zero_maze":
            fields = (("diameterCM", "Outer diameter, cm"),
                      ("ringWidthCM", "Track width, cm"))
        else:
            fields = {
                "rectangle": (("widthCM", "Width (1 → 2), cm"),
                              ("heightCM", "Height (2 → 3), cm")),
                "circle": (("diameterCM", "Diameter, cm"), None),
                "plusMaze": (("armLengthCM", "Arm length (excluding center), cm"),
                             ("armWidthCM", "Arm width, cm")),
                "yMaze": (("armLengthCM", "Arm length (excluding center), cm"),
                          ("armWidthCM", "Arm width, cm")),
                "tMaze": (("armLengthCM", "Arm length (excluding center), cm"),
                          ("armWidthCM", "Arm width, cm")),
            }.get(kind, (None, None))
        for index, spin in enumerate((self.size_a, self.size_b)):
            spec = fields[index]
            spin.blockSignals(True)
            spin.setEnabled(bool(spec))
            if spec:
                spin.setValue(float(self._calibration.get(spec[0]) or 0))
            label = self._form.labelForField(spin)
            if label is not None:
                label.setText(spec[1] + ":" if spec else "-")
            spin.blockSignals(False)

    def _size_changed(self) -> None:
        kind = str(self._calibration.get("kind") or "")
        task = str(self.task_combo.currentData() or "")
        if kind == "circle" and task == "elevated_zero_maze":
            keys = ("diameterCM", "ringWidthCM")
        else:
            keys = {
                "rectangle": ("widthCM", "heightCM"),
                "circle": ("diameterCM", None),
                "plusMaze": ("armLengthCM", "armWidthCM"),
                "yMaze": ("armLengthCM", "armWidthCM"),
                "tMaze": ("armLengthCM", "armWidthCM"),
            }.get(kind)
        if not keys:
            return
        if keys[0]:
            self._calibration[keys[0]] = float(self.size_a.value())
        if keys[1]:
            self._calibration[keys[1]] = float(self.size_b.value())
        self._refresh_view()

    def _handle_moved(self, handle_id: str, x: float, y: float) -> None:
        try:
            view = self._engine.move_handle(
                self._session(), self._frame_width, self._frame_height,
                handle_id, x, y)
        except Exception as exc:
            self.status_label.setText("rf_move_handle: {}".format(exc))
            return
        # No differences check on drags (official MoveHandle passes sent: null).
        self._adopt_view(view)

    # -- sessions ---------------------------------------------------------

    def _set_phase(self, phase: str) -> None:
        index = self.phase_combo.findData(phase)
        if index >= 0:
            self.phase_combo.setCurrentIndex(index)

    def _select_task(self, task: str) -> None:
        index = self.task_combo.findData(task)
        self.task_combo.blockSignals(True)
        if index >= 0:
            self.task_combo.setCurrentIndex(index)
        self.task_combo.blockSignals(False)
        # Exactly one reset, even when the task id is unknown (combo stays on
        # the first entry) — the signal is blocked above.
        self._task_changed()

    def _apply_session(self, session: Dict[str, Any]) -> None:
        # result_payload() writes "task"; older files may carry "paradigm".
        task = session.get("task") or session.get("paradigm") or "open_field"
        index = self.task_combo.findData(task)
        if index >= 0:
            self.task_combo.blockSignals(True)
            self.task_combo.setCurrentIndex(index)
            self.task_combo.blockSignals(False)
            self._task_changed()
        self._set_phase(session.get("phase") or "")
        self._calibration = session.get("calibration") or {}
        self._params = session.get("params") or {}
        inference = session.get("inference") or {}
        if inference:
            self._inference = dict(inference)
        self._animals = int(inference.get("animalCount") or self._animals)
        self._coat = str(inference.get("coat") or self._coat)

        markers = self._calibration.get("markers") or {}
        count = session.get("object_count")
        if count is None:
            count = 4 if "objD" in markers else (3 if "objC" in markers else 2)
        self._object_count = max(2, min(4, int(count)))
        self._novel_object = str(
            session.get("novel_object") or
            self._params.get("novelObject") or "B").upper()
        self._object_radius = float(
            session.get("object_radius") or
            self._params.get("objectRadius") or 2.5)
        self._explore_margin = float(
            session.get("explore_margin") or
            self._params.get("exploreMargin") or 2.0)
        self._extra_markers = {}
        for key in ("objC", "objD"):
            point = self._marker_xy(markers.get(key))
            if point is not None:
                self._extra_markers[key] = point
        self._update_objects_visibility()
        self._sync_object_controls()
        self._ensure_extra_markers()
        self._merge_extra_markers()
        self._sync_canvas_objects()

    def _load_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load RodentFlow session", os.path.expanduser("~"),
            "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as handle:
                session = json.load(handle)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot load session", str(exc))
            return
        self._apply_session(session)
        self._refresh_view()

    def _save_session(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save RodentFlow session", "rodentflow_session.json",
            "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(self._session(), handle, ensure_ascii=False, indent=2)
        except OSError as exc:
            QMessageBox.warning(self, "Cannot save session", str(exc))

    # -- result -----------------------------------------------------------

    def result_payload(self) -> Dict[str, Any]:
        self._merge_extra_markers()
        if self._is_nor():
            radius = ParamValues.number(self._params, "objectRadius")
            margin = ParamValues.number(self._params, "exploreMargin")
            if radius is not None:
                self._object_radius = radius
            if margin is not None:
                self._explore_margin = margin
        return {
            "task": self.task_combo.currentData(),
            "phase": self._phase(),
            "calibration": self._calibration,
            "params": self._params,
            "object_count": self._object_count,
            "novel_object": self._novel_object,
            "object_radius": self._object_radius,
            "explore_margin": self._explore_margin,
            "zones": self._view.get("zones") or [],
            "pixels_per_cm": self._view.get("pixelsPerCM"),
            "region": self._view.get("region"),
            "inference": self._session().get("inference") or {},
        }
