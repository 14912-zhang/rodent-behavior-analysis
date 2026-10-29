import json
import math
import numpy as np
from typing import List, Tuple, Optional

from .models import Zone


class ROIManager:
    DEFAULT_CONFIG = {
        'center_size': 60,
        'arm_length': 200,
        'arm_width': 60,
        'wall_height': 15
    }

    def __init__(self):
        self.zones: List[Zone] = []
        self.scale_x: float = 1.0
        self.scale_y: float = 1.0
        self.origin_x: float = 0.0
        self.origin_y: float = 0.0
        self.is_calibrated: bool = False
        self._calibration_frame_shape: Optional[Tuple[int, int]] = None

    def create_default_zones(self, center_x: float, center_y: float,
                              scale: float = 1.0, roi_scale: float = 1.0):
        c = self.DEFAULT_CONFIG
        self.scale_x = scale
        self.scale_y = scale
        self.origin_x = center_x
        self.origin_y = center_y
        cs = c['center_size'] / 2 * roi_scale
        al = c['arm_length'] * roi_scale
        aw = c['arm_width'] / 2 * roi_scale
        self.zones = [
            Zone("center", "center", center_x - cs, center_y - cs, center_x + cs, center_y + cs, "#fbbf24"),
            Zone("open_north", "open_arm", center_x - aw, center_y + cs, center_x + aw, center_y + cs + al, "#34d399"),
            Zone("open_south", "open_arm", center_x - aw, center_y - cs - al, center_x + aw, center_y - cs, "#34d399"),
            Zone("closed_west", "closed_arm", center_x - cs - al, center_y - aw, center_x - cs, center_y + aw, "#f87171"),
            Zone("closed_east", "closed_arm", center_x + cs, center_y - aw, center_x + cs + al, center_y + aw, "#f87171"),
        ]
        self.is_calibrated = True

    def rotate_zones(self, cx: float, cy: float, angle_deg: float):
        if not self.zones:
            return
        angle_rad = math.radians(angle_deg)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        def rotate_pt(x, y):
            dx = x - cx
            dy = y - cy
            return (cx + dx * cos_a - dy * sin_a,
                    cy + dx * sin_a + dy * cos_a)

        rotated_zones = []
        for zone in self.zones:
            # Rotate the existing polygon when present (preserves precise
            # seg-fit geometry); otherwise rotate the axis-aligned bbox
            # corners and treat the result as a polygon.
            if zone.polygon and len(zone.polygon) >= 3:
                rot_corners = [rotate_pt(x, y) for x, y in zone.polygon]
            else:
                rot_corners = [
                    rotate_pt(zone.x1, zone.y1), rotate_pt(zone.x2, zone.y1),
                    rotate_pt(zone.x2, zone.y2), rotate_pt(zone.x1, zone.y2),
                ]
            xs = [p[0] for p in rot_corners]
            ys = [p[1] for p in rot_corners]
            new_zone = Zone(
                zone.name, zone.zone_type,
                min(xs), min(ys), max(xs), max(ys),
                zone.color, polygon=rot_corners
            )
            rotated_zones.append(new_zone)
        self.zones = rotated_zones

    def get_zone_at(self, x: float, y: float) -> Optional[Zone]:
        for zone in self.zones:
            if zone.contains(x, y):
                return zone
        return None

    def get_zone_name(self, x: float, y: float) -> str:
        zone = self.get_zone_at(x, y)
        return zone.zone_type if zone else "unknown"

    def pixel_to_mm(self, px: float, py: float) -> Tuple[float, float]:
        return ((px - self.origin_x) * self.scale_x, (py - self.origin_y) * self.scale_y)

    def mm_to_pixel(self, mx: float, my: float) -> Tuple[float, float]:
        return (mx / self.scale_x + self.origin_x, my / self.scale_y + self.origin_y)

    def draw_on_image(self, image: np.ndarray, alpha: float = 0.3) -> np.ndarray:
        import cv2
        overlay = image.copy()
        for zone in self.zones:
            color = self._hex_to_bgr(zone.color)
            if zone.polygon and len(zone.polygon) >= 3:
                pts = np.array(zone.polygon, dtype=np.int32)
                cv2.fillPoly(overlay, [pts], color)
            else:
                x1, y1, x2, y2 = int(zone.x1), int(zone.y1), int(zone.x2), int(zone.y2)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
        for zone in self.zones:
            color = self._hex_to_bgr(zone.color)
            if zone.polygon and len(zone.polygon) >= 3:
                pts = np.array(zone.polygon, dtype=np.int32)
                cv2.polylines(image, [pts], True, color, 2)
            else:
                x1, y1, x2, y2 = int(zone.x1), int(zone.y1), int(zone.x2), int(zone.y2)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = zone.name.replace("_", " ").title()
            cx, cy = zone.center()
            cv2.putText(image, label, (int(cx) - 40, int(cy)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        return image

    def _hex_to_bgr(self, hex_color: str) -> Tuple[int, int, int]:
        hex_color = hex_color.lstrip('#')
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return (b, g, r)

    def save_config(self, path: str):
        config = {
            'zones': [{'name': z.name, 'type': z.zone_type, 'x1': z.x1, 'y1': z.y1,
                      'x2': z.x2, 'y2': z.y2, 'color': z.color,
                      'polygon': z.polygon} for z in self.zones],
            'scale': {'x': self.scale_x, 'y': self.scale_y},
            'origin': {'x': self.origin_x, 'y': self.origin_y},
            'calibration_shape': self._calibration_frame_shape
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def load_config(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        self.zones = []
        for z in config['zones']:
            polygon = z.get('polygon')
            if polygon:
                polygon = [(float(px), float(py)) for px, py in polygon]
            self.zones.append(
                Zone(z['name'], z['type'], z['x1'], z['y1'], z['x2'], z['y2'],
                     z.get('color', '#FFFFFF'), polygon)
            )
        self.scale_x = config['scale']['x']
        self.scale_y = config['scale']['y']
        self.origin_x = config['origin']['x']
        self.origin_y = config['origin']['y']
        self._calibration_frame_shape = config.get('calibration_shape')
        self.is_calibrated = True

    def clone(self) -> 'ROIManager':
        new_manager = ROIManager()
        new_manager.scale_x = self.scale_x
        new_manager.scale_y = self.scale_y
        new_manager.origin_x = self.origin_x
        new_manager.origin_y = self.origin_y
        new_manager.is_calibrated = self.is_calibrated
        new_manager._calibration_frame_shape = self._calibration_frame_shape
        new_manager.zones = []
        for zone in self.zones:
            polygon = None
            if zone.polygon:
                polygon = [(float(px), float(py)) for px, py in zone.polygon]
            new_manager.zones.append(
                Zone(zone.name, zone.zone_type, zone.x1, zone.y1, zone.x2, zone.y2,
                     zone.color, polygon)
            )
        return new_manager

    def get_roi_for_frame(self, frame_shape: Tuple[int, int], auto_scale: bool = True) -> 'ROIManager':
        if auto_scale:
            return self.scale_to_frame(frame_shape)
        return self.clone()

    def scale_to_frame(self, frame_shape: Tuple[int, int]) -> 'ROIManager':
        if not self.is_calibrated or self._calibration_frame_shape is None:
            return self.clone()
        cal_h, cal_w = self._calibration_frame_shape
        new_h, new_w = frame_shape
        scale_x = new_w / cal_w if cal_w else 1.0
        scale_y = new_h / cal_h if cal_h else 1.0
        new_manager = ROIManager()
        # mm/px is millimetres per pixel of THIS frame, so it follows the
        # frame-size ratio inversely; the zone geometry scales with it.
        new_manager.scale_x = self.scale_x / scale_x if scale_x else self.scale_x
        new_manager.scale_y = self.scale_y / scale_y if scale_y else self.scale_y
        new_manager.is_calibrated = True
        new_manager._calibration_frame_shape = frame_shape
        new_manager.zones = []
        for zone in self.zones:
            scaled_polygon = None
            if zone.polygon:
                scaled_polygon = [(px * scale_x, py * scale_y) for px, py in zone.polygon]
            new_zone = Zone(
                zone.name, zone.zone_type,
                zone.x1 * scale_x, zone.y1 * scale_y,
                zone.x2 * scale_x, zone.y2 * scale_y,
                zone.color, polygon=scaled_polygon
            )
            new_manager.zones.append(new_zone)
        new_manager.origin_x = self.origin_x * scale_x
        new_manager.origin_y = self.origin_y * scale_y
        return new_manager

    def transform(self, scale_factor: float = 1.0, rotation_angle: float = 0.0,
                  offset_x: float = 0.0, offset_y: float = 0.0) -> 'ROIManager':
        new_manager = self.clone()
        new_manager.origin_x += offset_x
        new_manager.origin_y += offset_y
        if abs(scale_factor - 1.0) > 1e-6:
            orig_cx = self.origin_x
            orig_cy = self.origin_y
            new_cx = new_manager.origin_x
            new_cy = new_manager.origin_y
            for zone in new_manager.zones:
                zone.x1 = new_cx + (zone.x1 - orig_cx) * scale_factor
                zone.y1 = new_cy + (zone.y1 - orig_cy) * scale_factor
                zone.x2 = new_cx + (zone.x2 - orig_cx) * scale_factor
                zone.y2 = new_cy + (zone.y2 - orig_cy) * scale_factor
                if zone.polygon:
                    zone.polygon = [
                        (new_cx + (px - orig_cx) * scale_factor,
                         new_cy + (py - orig_cy) * scale_factor)
                        for px, py in zone.polygon
                    ]
        elif offset_x or offset_y:
            # Pure translation (scale==1, rotate==0): the scale branch above is
            # skipped, so translate zones explicitly - otherwise Move alone has
            # no effect on the ROI geometry (only origin would move).
            for zone in new_manager.zones:
                zone.x1 += offset_x
                zone.y1 += offset_y
                zone.x2 += offset_x
                zone.y2 += offset_y
                if zone.polygon:
                    zone.polygon = [(px + offset_x, py + offset_y) for px, py in zone.polygon]
        if abs(rotation_angle) > 0.01:
            new_manager.rotate_zones(new_manager.origin_x, new_manager.origin_y, rotation_angle)
        return new_manager
