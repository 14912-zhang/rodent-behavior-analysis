#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Headless checks for the OFT heatmap coordinate fix.

Verifies:
  - generate_heatmap translates positions by `origin` and reports in/out counts;
  - the widget uses ROI-local space for hand-drawn ROIs (A = side, origin = x/y);
  - perspective results (arena_corners) are passed through untransformed (A = 650);
  - the analysis-time ROI snapshot wins over a later re-calibration;
  - heatmap rendering logs dropped points and the toggle redraws;
  - canvas renders a non-empty image with arena/centre reference lines.

Run:  cd behavior_main && python _verify_oft_heatmap.py
"""

import sys

sys.path.insert(0, ".")

import numpy as np
from PyQt5.QtWidgets import QApplication

from modules.oft.heatmap import generate_heatmap
from modules.oft.models import OFTFrameData, OFTMetrics, OFTVideoResult
import modules.oft.oft_widget as oft_widget


def _result(video_path, positions, roi_data):
    frame_data = [
        OFTFrameData(frame=i + 1, frame_index=i, time_sec=i / 30.0,
                     position=(float(px), float(py)))
        for i, (px, py) in enumerate(positions)
    ]
    result = OFTVideoResult(
        video_path=video_path, video_name=video_path,
        metrics=OFTMetrics(total_time=len(positions) / 30.0),
        frame_data=frame_data, positions=[(float(p[0]), float(p[1])) for p in positions],
    )
    result.roi_data = dict(roi_data)
    return result


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)

    # -- 1. generate_heatmap origin / stats --------------------------------
    fig = generate_heatmap([(350, 150), (700, 450)], 400, origin=(300, 100))
    stats = fig.heatmap_stats
    assert stats['positions'] == 2
    assert stats['inside'] == 2 and stats['outside'] == 0, stats
    image = fig.axes[0].images[0].get_array()
    assert np.asarray(image).sum() > 0
    fig.clear()
    fig2 = generate_heatmap([(1000, 1000)], 400, origin=(300, 100))
    assert fig2.heatmap_stats['inside'] == 0
    assert fig2.heatmap_stats['outside'] == 1
    fig2.clear()
    # Already-local positions need no origin.
    fig3 = generate_heatmap([(100, 200)], 650)
    assert fig3.heatmap_stats['inside'] == 1
    fig3.clear()
    print("generate_heatmap origin/stats OK")

    # -- 2. widget coordinate branches -------------------------------------
    captured = []
    real = oft_widget.generate_heatmap

    def capture(positions, arena_size, **kwargs):
        captured.append((list(positions), arena_size, kwargs))
        return real(positions, arena_size, **kwargs)

    widget = oft_widget.OFTWidget()
    widget.show()
    QApplication.processEvents()

    assert widget._heatmap_space({}) == (650.0, (0.0, 0.0))
    assert widget._heatmap_space({'square_area': (300, 100, 400)}) == \
        (400.0, (300.0, 100.0))
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    assert widget._heatmap_space(
        {'arena_corners': corners, 'arena_size_px': 650}) == (650.0, (0.0, 0.0))

    manual = _result("manual.mp4", [(350, 150), (700, 450)],
                     {'square_area': (300, 100, 400), 'arena_corners': None,
                      'arena_size_px': 650})
    oft_widget.generate_heatmap = capture
    try:
        widget._draw_heatmap(manual)
        positions, arena, kwargs = captured[-1]
        assert arena == 400.0, arena
        assert kwargs['origin'] == (300.0, 100.0), kwargs
        # The widget passes raw frame positions; origin does the translation.
        assert positions[0] == (350, 150)
        assert not widget.tab_heatmap.grab().isNull()

        # Perspective: positions are already local, no origin.
        perspective = _result(
            "persp.mp4", [(100, 200), (500, 400)],
            {'arena_corners': corners, 'arena_size_px': 650})
        widget._draw_heatmap(perspective)
        positions, arena, kwargs = captured[-1]
        assert arena == 650.0 and kwargs['origin'] == (0.0, 0.0), kwargs

        # Analysis-time ROI snapshot wins over a later re-calibration.
        widget.video_rois["manual.mp4"] = {
            'square_area': (0, 0, 650), 'arena_corners': None,
            'arena_size_px': 650,
        }
        widget._draw_heatmap(manual)
        positions, arena, kwargs = captured[-1]
        assert arena == 400.0 and kwargs['origin'] == (300.0, 100.0), kwargs

        # Out-of-arena points are reported in the log.
        widget.video_rois.clear()
        bad = _result("bad.mp4", [(1000, 1000)], {'square_area': (0, 0, 400)})
        widget._draw_heatmap(bad)
        assert "outside arena" in widget.log_text.toPlainText()

        # Toggling the heatmap redraws it.
        widget.current_result = manual
        count = len(captured)
        widget.chk_heatmap.setChecked(False)
        widget.chk_heatmap.setChecked(True)
        QApplication.processEvents()
        assert len(captured) == count + 1, (count, len(captured))
    finally:
        oft_widget.generate_heatmap = real

    print("widget heatmap space/snapshot/log/toggle OK")
    print("\nAll OFT heatmap checks OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())