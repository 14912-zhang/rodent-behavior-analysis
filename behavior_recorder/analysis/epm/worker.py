import os
import cv2
import numpy as np
from typing import Optional, Tuple
from PyQt5.QtCore import QThread, pyqtSignal

from .roi_manager import ROIManager
from .analyzer import TrackingAnalyzer
from .models import VideoResult

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class AnalysisThread(QThread):
    progress = pyqtSignal(int, str)
    video_finished = pyqtSignal(object, str)
    all_finished = pyqtSignal()
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    preview_frame = pyqtSignal(np.ndarray, str, int)

    def __init__(self, video_paths: list, model_path: str,
                 roi_manager: ROIManager, confidence: float = 0.5,
                 time_range: Optional[Tuple[float, float]] = None,
                 preview_interval: int = 30,
                 auto_scale_roi: bool = True,
                 per_video_adjustments: dict = None,
                 per_video_roi_managers: dict = None,
                 max_lost_frames: int = 30,
                 parent=None):
        super().__init__(parent)
        self.video_paths = video_paths
        self.model_path = model_path
        self.base_roi = roi_manager
        self.confidence = confidence
        self.time_range = time_range
        self.preview_interval = preview_interval
        self.auto_scale_roi = auto_scale_roi
        self.per_video_adjustments = per_video_adjustments or {}
        self.per_video_roi_managers = per_video_roi_managers or {}
        self.max_lost_frames = max_lost_frames
        self._is_running = True
        self.results: dict = {}

    def _get_roi_for_video(self, frame_shape: Tuple[int, int], video_index: int) -> ROIManager:
        # per-video seg-fit takes precedence (each video has its own fitted ROI);
        # otherwise fall back to the shared base ROI. Adjustments (scale/rotate/
        # offset) are applied on top of whichever source is used, for every
        # video, so manual fine-tuning after Auto Fit carries into analysis.
        per_video = self.per_video_roi_managers.get(video_index)
        if per_video and per_video.is_calibrated:
            roi = per_video.get_roi_for_frame(frame_shape, auto_scale=self.auto_scale_roi)
        else:
            roi = self.base_roi.get_roi_for_frame(frame_shape, auto_scale=self.auto_scale_roi)
        adjustments = self.per_video_adjustments.get(video_index, {})
        if adjustments:
            roi = roi.transform(
                scale_factor=adjustments.get('scale', 1.0),
                rotation_angle=adjustments.get('rotate', 0.0),
                offset_x=adjustments.get('offset_x', 0.0),
                offset_y=adjustments.get('offset_y', 0.0)
            )
        return roi

    def run(self):
        try:
            if not YOLO_AVAILABLE:
                self.log.emit("Error: YOLO not installed. pip install ultralytics")
                return
            self.log.emit("Loading model: " + self.model_path)
            model = YOLO(self.model_path)

            total_videos = len(self.video_paths)
            for vid_idx, video_path in enumerate(self.video_paths):
                if not self._is_running:
                    break
                video_name = os.path.basename(video_path)
                self.log.emit(f"[{vid_idx + 1}/{total_videos}] Processing: {video_name}")

                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    self.log.emit(f"Error: Cannot open video {video_path}")
                    continue

                frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                roi = self._get_roi_for_video((frame_h, frame_w), vid_idx)
                analyzer = TrackingAnalyzer(roi)

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0:
                    self.log.emit(f"Error: Invalid FPS ({fps}) for {video_name}")
                    cap.release()
                    continue

                start_frame = 0
                end_frame = total_frames
                if self.time_range and len(self.time_range) == 2:
                    start_sec, end_sec = self.time_range
                    start_frame = int(start_sec * fps)
                    end_frame = min(int(end_sec * fps), total_frames)
                    if start_frame > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                    self.log.emit(f"  Time range: {start_sec}s - {end_sec}s")

                last_valid_track = None
                lost_frame_count = 0
                frame_id = start_frame
                preview_counter = 0

                while self._is_running and frame_id < end_frame:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    track_added = False
                    current_cx, current_cy, current_conf = None, None, None
                    is_fallback = False

                    # Plain detection (predict) instead of track(): the EPM path only
                    # needs the best-confidence box whose center lies in a zone, plus the
                    # last_valid_track fallback below for brief tracking loss. It never uses
                    # tracker IDs, so .track()/persist would only add overhead and a hard
                    # dependency on the `lap` package (which may be missing).
                    results = model(frame, conf=self.confidence, verbose=False)
                    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        confs = results[0].boxes.conf.cpu().numpy()
                        if len(confs) > 0:
                            valid_indices = []
                            for i, box in enumerate(boxes):
                                x1, y1, x2, y2 = box
                                cx = (x1 + x2) / 2
                                cy = (y1 + y2) / 2
                                if roi.get_zone_at(cx, cy) is not None:
                                    valid_indices.append(i)
                            if len(valid_indices) > 0:
                                valid_boxes = boxes[valid_indices]
                                valid_confs = confs[valid_indices]
                                best_idx = np.argmax(valid_confs)
                                x1, y1, x2, y2 = valid_boxes[best_idx]
                                current_cx = (x1 + x2) / 2
                                current_cy = (y1 + y2) / 2
                                current_conf = float(valid_confs[best_idx])
                                timestamp = frame_id / fps
                                analyzer.add_frame(frame_id, timestamp, current_cx, current_cy, current_conf)
                                track_added = True
                                lost_frame_count = 0
                                last_valid_track = (current_cx, current_cy, current_conf, frame_id)

                    if not track_added and last_valid_track is not None and lost_frame_count < self.max_lost_frames:
                        current_cx, current_cy, current_conf, _ = last_valid_track
                        timestamp = frame_id / fps
                        fallback_conf = current_conf * (1.0 - lost_frame_count / self.max_lost_frames)
                        analyzer.add_frame(frame_id, timestamp, current_cx, current_cy, fallback_conf)
                        lost_frame_count += 1
                        is_fallback = True
                    elif not track_added:
                        lost_frame_count = 0
                        last_valid_track = None

                    if self.preview_interval > 0 and preview_counter % self.preview_interval == 0:
                        display_frame = roi.draw_on_image(frame.copy(), alpha=0.2)
                        if track_added and current_cx is not None:
                            cv2.circle(display_frame, (int(current_cx), int(current_cy)), 5, (0, 255, 0), -1)
                            if len(analyzer.tracks) > 1:
                                points = [(int(t.x), int(t.y)) for t in analyzer.tracks[-50:]]
                                for i in range(1, len(points)):
                                    cv2.line(display_frame, points[i - 1], points[i], (0, 0, 255), 2)
                        elif is_fallback and current_cx is not None:
                            cv2.circle(display_frame, (int(current_cx), int(current_cy)), 5, (0, 165, 255), -1)
                            cv2.circle(display_frame, (int(current_cx), int(current_cy)), 15, (0, 0, 255), 2)
                            if len(analyzer.tracks) > 1:
                                points = [(int(t.x), int(t.y)) for t in analyzer.tracks[-50:]]
                                for i in range(1, len(points)):
                                    cv2.line(display_frame, points[i - 1], points[i], (128, 128, 128), 1)
                        self.preview_frame.emit(display_frame, video_name, frame_id)

                    preview_counter += 1
                    processed = frame_id - start_frame
                    total_to_process = end_frame - start_frame
                    video_progress = processed / max(total_to_process, 1)
                    overall_progress = int(((vid_idx + video_progress) / total_videos) * 100)
                    self.progress.emit(overall_progress, video_name)
                    frame_id += 1

                cap.release()
                metrics = analyzer.calculate_metrics()
                self.results[video_path] = VideoResult(
                    video_path=video_path, video_name=video_name,
                    metrics=metrics, analyzer=analyzer, status="completed"
                )
                self.video_finished.emit(metrics, video_path)
                self.log.emit(f"Completed: {video_name} (OE={metrics.open_arm_entries}, OT={metrics.open_arm_time:.1f}s)")

            self.all_finished.emit()
            self.log.emit(f"All videos completed! Total: {len(self.results)}")

        except Exception as e:
            self.log.emit(f"Error: {str(e)}")
            import traceback
            self.log.emit(traceback.format_exc())
            self.error.emit(str(e))

    def stop(self):
        self._is_running = False


# =====================================================================
# Uniform API for the standalone Recorder's generic AnalyzeTab.
#
# The roi_payload produced by calibrate_roi() is a triple
#   (base_roi: ROIManager, adjustments: dict[int->dict],
#    per_video_roi: dict[int->ROIManager])
# matching the EPM AnalysisThread constructor contract. It is made
# JSON-serializable by roi_payload_to_dict / roi_payload_from_dict so a
# calibration can be persisted per video (<video>.roi.json) and reused
# without re-running the dialog.
# =====================================================================


def calibrate_roi(video_paths, parent=None):
    """Open the EPM ROI calibration dialog; return the payload, or None if
    the user cancels."""
    from PyQt5.QtWidgets import QDialog
    from .dialogs import ROICalibrationDialog
    dlg = ROICalibrationDialog(video_paths, parent=parent)
    if dlg.exec_() != QDialog.Accepted:
        return None
    return (dlg.get_roi_manager(),
            dlg.get_per_video_adjustments(),
            dlg.get_per_video_roi_managers())


def build_worker(video_paths, model_path, roi_payload, confidence=0.5,
                 time_range=None, preview_interval=30, parent=None):
    base_roi, adjustments, per_video_roi = roi_payload
    return AnalysisThread(
        video_paths, model_path, base_roi, confidence=confidence,
        time_range=time_range, preview_interval=preview_interval,
        auto_scale_roi=True, per_video_adjustments=adjustments,
        per_video_roi_managers=per_video_roi, parent=parent)


def _mgr_to_dict(mgr):
    return {
        'zones': [{'name': z.name, 'type': z.zone_type, 'x1': z.x1,
                   'y1': z.y1, 'x2': z.x2, 'y2': z.y2, 'color': z.color,
                   'polygon': z.polygon} for z in mgr.zones],
        'scale': {'x': mgr.scale_x, 'y': mgr.scale_y},
        'origin': {'x': mgr.origin_x, 'y': mgr.origin_y},
        'calibration_shape': mgr._calibration_frame_shape,
    }


def _mgr_from_dict(data):
    from .models import Zone
    from .roi_manager import ROIManager
    mgr = ROIManager()
    mgr.zones = []
    for z in data.get('zones', []):
        polygon = z.get('polygon')
        if polygon:
            polygon = [(float(px), float(py)) for px, py in polygon]
        mgr.zones.append(Zone(z['name'], z['type'], z['x1'], z['y1'],
                              z['x2'], z['y2'],
                              z.get('color', '#FFFFFF'), polygon))
    mgr.scale_x = data['scale']['x']
    mgr.scale_y = data['scale']['y']
    mgr.origin_x = data['origin']['x']
    mgr.origin_y = data['origin']['y']
    mgr._calibration_frame_shape = data.get('calibration_shape')
    mgr.is_calibrated = True
    return mgr


def roi_payload_to_dict(roi_payload):
    base_roi, adjustments, per_video_roi = roi_payload
    return {
        'base_roi': _mgr_to_dict(base_roi),
        'adjustments': adjustments or {},
        'per_video_roi': {str(k): _mgr_to_dict(m)
                          for k, m in (per_video_roi or {}).items()},
    }


def roi_payload_from_dict(data):
    # JSON keys are strings; both maps are indexed by int video index at
    # runtime, so the adjustments keys must be converted too.
    return (_mgr_from_dict(data['base_roi']),
            {int(k): v for k, v in (data.get('adjustments') or {}).items()},
            {int(k): _mgr_from_dict(m)
             for k, m in data.get('per_video_roi', {}).items()})


def display_zones(roi_payload, video_path, video_paths, frame_shape):
    """Zone dicts for matplotlib overlays on ``video_path``'s frames."""
    base_roi, adjustments, per_video_roi = roi_payload
    idx = video_paths.index(video_path) if video_path in video_paths else 0
    per_video = (per_video_roi or {}).get(idx)
    if per_video is not None and per_video.is_calibrated:
        roi = per_video.get_roi_for_frame(frame_shape, auto_scale=True)
    else:
        roi = base_roi.get_roi_for_frame(frame_shape, auto_scale=True)
    adj = (adjustments or {}).get(idx, {})
    if adj:
        roi = roi.transform(scale_factor=adj.get('scale', 1.0),
                            rotation_angle=adj.get('rotate', 0.0),
                            offset_x=adj.get('offset_x', 0.0),
                            offset_y=adj.get('offset_y', 0.0))
    zones = []
    for z in roi.zones:
        d = {'x1': z.x1, 'y1': z.y1, 'x2': z.x2, 'y2': z.y2, 'color': z.color}
        if z.polygon:
            d['polygon'] = z.polygon
        zones.append(d)
    return zones


def positions_of(result):
    return result.analyzer.get_positions()


def speeds_of(result):
    return result.analyzer.get_speeds()


def summary_row(result):
    row = {'Video': result.video_name, 'Status': result.status}
    row.update(result.metrics.to_dict())
    return row


def trajectory_df(result):
    return result.analyzer.get_zone_timeline()


# =====================================================================
# Live-analysis glue for the Record tab's LiveAnalysisThread.
#
# Mirrors AnalysisThread.run()'s per-frame code (detection :130-162,
# preview overlay :167-182, result build :192-199) so live mode analyzes
# camera frames identically to how offline mode analyzes video files.
# =====================================================================


def build_live_roi(roi_payload, video_path, frame_shape):
    """Single-video ROI for a live session (mirror of _get_roi_for_video)."""
    base_roi, adjustments, per_video_roi = roi_payload
    per_video = (per_video_roi or {}).get(0)
    if per_video is not None and per_video.is_calibrated:
        roi = per_video.get_roi_for_frame(frame_shape, auto_scale=True)
    else:
        roi = base_roi.get_roi_for_frame(frame_shape, auto_scale=True)
    adj = (adjustments or {}).get(0, {})
    if adj:
        roi = roi.transform(scale_factor=adj.get('scale', 1.0),
                            rotation_angle=adj.get('rotate', 0.0),
                            offset_x=adj.get('offset_x', 0.0),
                            offset_y=adj.get('offset_y', 0.0))
    return roi if roi.is_calibrated else None


def make_analyzer(roi, fps):
    return TrackingAnalyzer(roi)


def detect(model, frame, roi, confidence, state=None):
    """Best-confidence box whose center lies in a zone; tracking-loss fallback.

    ``state`` carries ``last_valid`` / ``lost`` across calls so a brief
    detection drop keeps reporting the last position (mirror :156-162).
    """
    if state is None:
        state = {}
    results = model(frame, conf=confidence, verbose=False)
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        valid = []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            if roi.get_zone_at(cx, cy) is not None:
                valid.append(i)
        if valid:
            vb = boxes[valid]
            vc = confs[valid]
            best = int(np.argmax(vc))
            x1, y1, x2, y2 = vb[best]
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            conf = float(vc[best])
            state["last_valid"] = (cx, cy, conf)
            state["lost"] = 0
            return {"x": cx, "y": cy, "conf": conf, "fallback": False}
    last = state.get("last_valid")
    lost = state.get("lost", 0)
    if last is not None and lost < 30:
        cx, cy, conf = last
        state["lost"] = lost + 1
        return {"x": cx, "y": cy,
                "conf": conf * (1.0 - lost / 30.0), "fallback": True}
    state["last_valid"] = None
    return None


def ingest(analyzer, frame_id, timestamp, x, y, conf):
    analyzer.add_frame(frame_id, timestamp, x, y, conf)


def draw_overlay(frame, roi, analyzer):
    """Zones + current position + recent trail (mirror :168-181)."""
    display = roi.draw_on_image(frame, alpha=0.2)
    if analyzer.tracks:
        last = analyzer.tracks[-1]
        cv2.circle(display, (int(last.x), int(last.y)), 5, (0, 255, 0), -1)
        if len(analyzer.tracks) > 1:
            points = [(int(t.x), int(t.y)) for t in analyzer.tracks[-50:]]
            for i in range(1, len(points)):
                cv2.line(display, points[i - 1], points[i], (0, 0, 255), 2)
    return display


def build_result(video_path, video_name, analyzer, status="completed"):
    from .models import VideoResult
    return VideoResult(video_path=video_path, video_name=video_name,
                       metrics=analyzer.calculate_metrics(),
                       analyzer=analyzer, status=status)
