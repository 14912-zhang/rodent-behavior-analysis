# -*- coding: utf-8 -*-
"""Headless checks that the Record calibration editor matches the official app.

Verifies:
  - continuous drag: rf_move_handle is applied during the move, before release;
  - session round-trip keeps the task (payload "task" key) and Barnes holeCount;
  - divider drags edit centerChamberFraction/Offset; circle centre drags
    translate the edge; meta/visibility refresh after drags;
  - official size headers/range, Fill-frame visibility, scale/hint/legend texts;
  - engine errors land in the status line (no modal box);
  - paint smoke across arena kinds, including NOR with four host objects.

Run:  cd behavior_recorder && python _verify_rodentflow_calibration.py
"""

import sys

sys.path.insert(0, ".")

import numpy as np
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QApplication

from external.rodentflow_engine import RodentFlowEngine
from ui.rodentflow_calibration_dialog import RodentFlowCalibrationDialog

FRAME = np.full((960, 1280, 3), 120, dtype=np.uint8)

HINT_RECT = ("Drag yellow handles 1–4 to the arena's inside corners "
             "(top-left, top-right, bottom-right, bottom-left).")
HINT_CIRCLE = ("Place C at the circle center (drag to move together) and "
               "R on the arena's inner edge.")
HINT_PLUS = ("Place C at the center and N / E / S / W at the arm tips; "
             "cyan denotes open arms.")
HINT_Y = "Place J at the three-arm junction and A / B / C at the arm tips."
HINT_T = ("Place J at the choice point, S at the start arm, and L / R "
          "at left and right arm tips.")
HINT_NONE = ("Without calibration, coordinates, distance and speed are "
             "measured in pixels.")
HINT_THREE = ("Align yellow handles 1–4 to the arena corners. Drag purple "
              "L/R handles to set the center-chamber dividers "
              "independently; cyan L/R move the cups.")


def _open(engine, task, phase=""):
    dialog = RodentFlowCalibrationDialog(engine, FRAME, task=task, phase=phase)
    dialog.show()
    QApplication.processEvents()
    return dialog


def _handle(dialog, handle_id):
    return next(h for h in dialog._view.get("handles") or []
                if h.get("id") == handle_id)


def _widget_pos(dialog, nx, ny):
    x, y, scale = dialog.canvas._image_rect()
    width, height = dialog.canvas._frame_size
    return QPoint(int(x + nx * width * scale), int(y + ny * height * scale))


def _mouse(canvas, kind, pos, button, buttons):
    # Direct events: QTest.mouseMove is unreliable in headless sessions.
    event = QMouseEvent(kind, QPointF(pos), QPointF(canvas.mapToGlobal(pos)),
                        button, buttons, Qt.NoModifier)
    QApplication.sendEvent(canvas, event)


def _drag_to(dialog, handle_id, nx, ny, release=False):
    """Press the handle and move it; engine must update before release."""
    canvas = dialog.canvas
    handle = _handle(dialog, handle_id)
    start = _widget_pos(dialog, float(handle["x"]), float(handle["y"]))
    end = _widget_pos(dialog, nx, ny)
    _mouse(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton)
    QApplication.processEvents()
    if release:
        _mouse(canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton, Qt.NoButton)
        QApplication.processEvents()
    return end


def _holes(view):
    return [z for z in view.get("zones") or []
            if z.get("role") in ("hole", "target")]


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    engine = RodentFlowEngine()

    # -- 1. continuous drag (Barnes target marker) -------------------------
    barnes = _open(engine, "barnes_maze")
    assert barnes.task_combo.currentData() == "barnes_maze"
    assert len(_holes(barnes._view)) == 20
    target = _handle(barnes, "marker_target")
    end = _drag_to(barnes, "marker_target", 0.62, 0.38)  # no release yet
    expect_x, expect_y = barnes.canvas._to_normalized(end)
    moved = barnes._calibration["markers"]["target"]
    assert abs(moved["x"] - expect_x) < 1e-6, moved
    assert abs(moved["y"] - expect_y) < 1e-6, moved
    assert len(_holes(barnes._view)) == 20  # zones regenerated mid-drag
    assert barnes.scale_label.text().startswith("Scale ≈")
    _mouse(barnes.canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton, Qt.NoButton)
    QApplication.processEvents()
    assert barnes.canvas._selected is None
    still = barnes._calibration["markers"]["target"]
    assert abs(still["x"] - expect_x) < 1e-6  # release does not move it again
    print("continuous drag OK (engine updated before release)")

    # -- 2. circle centre drag translates the edge -------------------------
    center = _handle(barnes, "center")
    edge = _handle(barnes, "edge")
    dx = float(edge["x"]) - float(center["x"])
    dy = float(edge["y"]) - float(center["y"])
    _drag_to(barnes, "center", 0.45, 0.55, release=True)
    cal = barnes._calibration
    ndx = cal["circleEdge"]["x"] - cal["circleCenter"]["x"]
    ndy = cal["circleEdge"]["y"] - cal["circleCenter"]["y"]
    assert abs(ndx - dx) < 1e-9 and abs(ndy - dy) < 1e-9, (dx, dy, ndx, ndy)
    print("circle centre translation OK")

    # -- 3. session round-trip keeps task + holeCount ----------------------
    barnes._params["holeCount"] = 30
    barnes._refresh_view()
    assert len(_holes(barnes._view)) == 30
    payload = barnes.result_payload()
    assert payload["task"] == "barnes_maze"
    reopened = RodentFlowCalibrationDialog(engine, FRAME, session=payload)
    reopened.show()
    QApplication.processEvents()
    assert reopened.task_combo.currentData() == "barnes_maze", \
        reopened.task_combo.currentData()
    assert reopened._params.get("holeCount") == 30
    assert len(_holes(reopened._view)) == 30
    assert abs(reopened._calibration["markers"]["target"]["x"] -
               payload["calibration"]["markers"]["target"]["x"]) < 1e-9
    print("session round-trip OK (task key + 30 holes preserved)")
    reopened.close()
    barnes.close()

    # -- 4. three-chamber divider drag edits params ------------------------
    three = _open(engine, "three_chamber")
    assert three.hint_label.text() == HINT_THREE
    before = (three._params["centerChamberFraction"],
              three._params["centerChamberOffset"])
    divider = _handle(three, "dividerL")
    _drag_to(three, "dividerL", float(divider["x"]) - 0.06,
             float(divider["y"]), release=True)
    after = (three._params["centerChamberFraction"],
             three._params["centerChamberOffset"])
    assert after != before, (before, after)
    assert three.scale_label.text()  # meta refreshed after the drag
    assert any(h["id"] == "dividerR" for h in three._view["handles"])
    print("divider drag OK {} -> {}".format(before, after))
    three.close()

    # -- 5. official texts / controls --------------------------------------
    oft = _open(engine, "open_field")
    assert oft._form.labelForField(oft.size_a).text() == "Width (1 → 2), cm:"
    assert oft._form.labelForField(oft.size_b).text() == "Height (2 → 3), cm:"
    assert oft.size_a.maximum() == 1000.0 and oft.size_b.maximum() == 1000.0
    assert not oft.button_fill.isHidden()
    assert oft.hint_label.text() == HINT_RECT
    assert oft.scale_label.text().startswith("Scale ≈ ")
    assert "mm per pixel" in oft.scale_label.text()
    oft.close()

    barnes = _open(engine, "barnes_maze")
    assert barnes._form.labelForField(barnes.size_a).text() == "Diameter, cm:"
    assert not barnes.size_b.isEnabled()
    assert barnes.button_fill.isHidden()
    assert barnes.hint_label.text() == HINT_CIRCLE
    assert barnes.legend_label.text() == "T = Target hole"
    barnes.close()

    ezm = _open(engine, "elevated_zero_maze")
    assert ezm._form.labelForField(ezm.size_a).text() == "Outer diameter, cm:"
    assert ezm._form.labelForField(ezm.size_b).text() == "Track width, cm:"
    assert ezm.size_b.isEnabled()
    assert "O = Middle of an open segment" in ezm.legend_label.text()
    ezm.close()

    for task, hint, label_a in (
            ("elevated_plus_maze", HINT_PLUS, "Arm length (excluding center), cm:"),
            ("y_maze", HINT_Y, "Arm length (excluding center), cm:"),
            ("t_maze_vte", HINT_T, "Arm length (excluding center), cm:")):
        dialog = _open(engine, task)
        assert dialog.hint_label.text() == hint, task
        assert dialog._form.labelForField(dialog.size_a).text() == label_a
        assert dialog._form.labelForField(dialog.size_b).text() == "Arm width, cm:"
        assert dialog.button_fill.isHidden()
        dialog.close()

    pose = _open(engine, "pose_only")
    assert pose.hint_label.text() == HINT_NONE
    assert pose.scale_label.text() == \
        "Not calibrated: distances and speeds will be in pixels."
    assert pose._view.get("region") is None
    assert pose.button_fill.isHidden()
    pose.close()
    print("official size/scale/hint/legend texts OK")

    # -- 6. engine errors go to the status line, not a modal ---------------
    oft = _open(engine, "open_field")
    oft._handle_moved("no_such_handle", 0.5, 0.5)
    assert oft.status_label.text().startswith("rf_move_handle:"), \
        oft.status_label.text()
    oft._refresh_view()  # recovers
    assert not oft.status_label.text().startswith("rf_move_handle:")
    print("engine error status-line handling OK")

    # -- 7. paint smoke across arenas + NOR four objects -------------------
    cases = [
        ("open_field", ""), ("barnes_maze", ""), ("morris_water_maze", ""),
        ("elevated_plus_maze", ""), ("elevated_zero_maze", ""),
        ("y_maze", ""), ("t_maze_vte", ""), ("three_chamber", ""),
        ("novel_object_recognition", "Test"), ("pose_only", ""),
    ]
    for task, phase in cases:
        dialog = _open(engine, task, phase)
        if task == "open_field":
            index = dialog.arena_combo.findData("circle")
            dialog.arena_combo.setCurrentIndex(index)
            QApplication.processEvents()
        if task == "novel_object_recognition":
            dialog.object_count_spin.setValue(4)
            QApplication.processEvents()
            assert len(dialog.canvas._extra_markers) == 2
        pixmap = dialog.canvas.grab()
        assert not pixmap.isNull() and pixmap.width() > 100
        dialog.close()
    # Full-frame region branch must not draw a box (exercise the path).
    dialog = _open(engine, "open_field")
    view = dict(dialog._view)
    view["region"] = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
    dialog.canvas.set_view(view)
    assert not dialog.canvas.grab().isNull()
    dialog.close()
    print("paint smoke OK ({} arenas + NOR4 + full-frame region)".format(len(cases)))

    # -- 8. engine titles come out in official English ---------------------
    from external.rodentflow_l10n import english
    assert english("目标洞") == "Target hole"
    assert english("开放段中点") == "Middle of an open segment"
    assert english("开放臂 N") == "Open arm N"  # dynamic pattern + nesting
    barnes = _open(engine, "barnes_maze")
    target_zone = next(z for z in barnes._view["zones"] if z["id"] == "hole_target")
    assert target_zone["title"] == "Target", target_zone["title"]
    barnes.close()
    epm = _open(engine, "elevated_plus_maze")
    arm_titles = [z["title"] for z in epm._view["zones"] if z["role"] == "open"]
    assert all(t.startswith("Open arm") for t in arm_titles), arm_titles
    epm.close()
    print("host-side English titles OK (static + dynamic patterns)")

    print("\nAll RodentFlow calibration checks OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())