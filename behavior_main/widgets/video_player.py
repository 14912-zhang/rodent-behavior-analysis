import cv2
import numpy as np
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QSizePolicy
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap


class VideoPlayer(QWidget):
    """Video preview widget with frame display and scaling."""

    frame_clicked = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self._cap = None
        self._current_frame = None

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._label = QLabel("No video loaded")
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._label.setMinimumSize(320, 240)
        self._label.setStyleSheet("background-color: #f1f5f9; border-radius: 4px;")
        layout.addWidget(self._label)

    def open(self, video_path):
        self.release()
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            self._label.setText("Failed to open video")
            return False
        ret, frame = self._cap.read()
        if ret:
            self.display_frame(frame)
        return ret

    def display_frame(self, frame):
        if frame is None:
            return
        self._current_frame = frame.copy()
        h, w = frame.shape[:2]
        label_w = self._label.width()
        label_h = self._label.height()
        if label_w > 0 and label_h > 0:
            scale = min(label_w / w, label_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
        self._label.setPixmap(QPixmap.fromImage(qimg))

    def display_frame_with_overlay(self, frame):
        self.display_frame(frame)

    def get_frame_size(self):
        if self._cap is not None:
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return w, h
        return 640, 480

    def get_fps(self):
        if self._cap is not None:
            return self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        return 30.0

    def get_total_frames(self):
        if self._cap is not None:
            return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return 0

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._current_frame = None

    def mousePressEvent(self, event):
        if self._current_frame is not None and event.button() == Qt.LeftButton:
            h, w = self._current_frame.shape[:2]
            label_w = self._label.width()
            label_h = self._label.height()
            scale = min(label_w / w, label_h / h) if w > 0 and h > 0 else 1
            offset_x = (label_w - int(w * scale)) // 2
            offset_y = (label_h - int(h * scale)) // 2
            x = int((event.x() - offset_x) / scale)
            y = int((event.y() - offset_y) / scale)
            if 0 <= x < w and 0 <= y < h:
                self.frame_clicked.emit(x, y)
        super().mousePressEvent(event)
