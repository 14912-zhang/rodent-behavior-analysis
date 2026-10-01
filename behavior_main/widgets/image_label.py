# -*- coding: utf-8 -*-
"""A QLabel that always fits its image inside the widget, re-scaling on resize.

Plain QLabels scale a pixmap to ``label.size()`` only at render time, so when
the label later resizes (window resize, or a layout squeezing it), the stale
pixmap is drawn at its old size and overflows the label/GUI. ``ScaledImageLabel``
stores the full-resolution pixmap and re-scales it with ``Qt.KeepAspectRatio``
on every ``resizeEvent``, so the image never exceeds the widget.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QLabel


class ScaledImageLabel(QLabel):
    """QLabel showing a frame scaled to fit, re-scaled on every resize."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._source_pixmap: QPixmap | None = None

    def set_frame(self, bgr_frame: np.ndarray) -> None:
        """Store a BGR OpenCV frame (full resolution) and display it fitted."""
        self._source_pixmap = self._frame_to_pixmap(bgr_frame)
        self._rescale()

    def clear_frame(self) -> None:
        self._source_pixmap = None
        self.setPixmap(QPixmap())

    def _rescale(self) -> None:
        if self._source_pixmap is None:
            return
        size = self.size()
        if size.width() <= 1 or size.height() <= 1:
            return
        scaled = self._source_pixmap.scaled(
            size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        super().setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    @staticmethod
    def _frame_to_pixmap(bgr_frame: np.ndarray) -> QPixmap:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        return QPixmap.fromImage(qt_img)


def show_frame_on_label(label: QLabel, bgr_frame: np.ndarray) -> None:
    """Show ``bgr_frame`` on ``label``, fitted.

    ``ScaledImageLabel`` keeps re-scaling on resize; a plain QLabel falls back
    to scaling once to its current size (the old behavior).
    """
    if isinstance(label, ScaledImageLabel):
        label.set_frame(bgr_frame)
        return
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
    pixmap = QPixmap.fromImage(qt_img)
    label_size = label.size()
    scaled = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    label.setPixmap(scaled)
