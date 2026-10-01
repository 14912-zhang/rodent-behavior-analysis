#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NOR Module - Multi-Object Zone Manager (Circle + Rectangle)"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


ZONE_COLORS = [
    (0, 255, 0),      # green
    (255, 165, 0),    # orange
    (0, 191, 255),    # deep sky blue
    (255, 99, 71),    # tomato
    (186, 85, 211),   # medium orchid
    (255, 215, 0),    # gold
    (0, 206, 209),    # dark turquoise
    (255, 105, 180),  # hot pink
]

ZONE_HEX = ['#00ff00', '#ffa500', '#00bfff', '#ff6347',
            '#ba55d3', '#ffd700', '#00ced1', '#ff69b4']


@dataclass
class NORZone:
    zone_id: int
    name: str
    obj_type: str  # "novel" or "familiar"
    shape: str  # "circle" or "rect"
    cx: int
    cy: int
    radius: int = 0
    # rect fields (x1, y1, x2, y2 stored as cx=x1, cy=y1, radius unused; w/h below)
    width: int = 0
    height: int = 0
    color_bgr: Tuple[int, int, int] = (0, 255, 0)
    color_hex: str = '#00ff00'

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) for rect shape."""
        return (self.cx, self.cy, self.cx + self.width, self.cy + self.height)

    @property
    def center(self) -> Tuple[int, int]:
        if self.shape == "rect":
            return (self.cx + self.width // 2, self.cy + self.height // 2)
        return (self.cx, self.cy)

    def contains(self, x: float, y: float) -> bool:
        if self.shape == "rect":
            x1, y1, x2, y2 = self.rect
            return x1 <= x <= x2 and y1 <= y <= y2
        else:
            return np.sqrt((x - self.cx)**2 + (y - self.cy)**2) <= self.radius


class NORZoneManager:
    """Manages N object zones for NOR test, each labeled novel or familiar."""

    def __init__(self):
        self.zones: List[NORZone] = []
        self.is_calibrated: bool = False

    def add_circle(self, name: str, obj_type: str, cx: int, cy: int, radius: int) -> NORZone:
        idx = len(self.zones)
        zone = NORZone(
            zone_id=idx, name=name, obj_type=obj_type, shape="circle",
            cx=cx, cy=cy, radius=radius,
            color_bgr=ZONE_COLORS[idx % len(ZONE_COLORS)],
            color_hex=ZONE_HEX[idx % len(ZONE_HEX)],
        )
        self.zones.append(zone)
        self.is_calibrated = True
        return zone

    def add_rect(self, name: str, obj_type: str, x1: int, y1: int, w: int, h: int) -> NORZone:
        idx = len(self.zones)
        zone = NORZone(
            zone_id=idx, name=name, obj_type=obj_type, shape="rect",
            cx=x1, cy=y1, width=w, height=h,
            color_bgr=ZONE_COLORS[idx % len(ZONE_COLORS)],
            color_hex=ZONE_HEX[idx % len(ZONE_HEX)],
        )
        self.zones.append(zone)
        self.is_calibrated = True
        return zone

    def add_zone(self, name: str, obj_type: str, cx: int, cy: int, radius: int) -> NORZone:
        """Backward-compatible: adds a circle zone."""
        return self.add_circle(name, obj_type, cx, cy, radius)

    def remove_zone(self, zone_id: int):
        self.zones = [z for z in self.zones if z.zone_id != zone_id]
        for i, z in enumerate(self.zones):
            z.color_bgr = ZONE_COLORS[i % len(ZONE_COLORS)]
            z.color_hex = ZONE_HEX[i % len(ZONE_HEX)]

    def get_zone_at(self, x: float, y: float) -> str:
        for zone in self.zones:
            if zone.contains(x, y):
                return zone.name
        return "none"

    def get_zone_obj(self, x: float, y: float) -> Optional[NORZone]:
        for zone in self.zones:
            if zone.contains(x, y):
                return zone
        return None

    def draw_on_frame(self, frame: np.ndarray) -> np.ndarray:
        img = frame.copy()
        for zone in self.zones:
            if zone.shape == "rect":
                x1, y1, x2, y2 = zone.rect
                cv2.rectangle(img, (x1, y1), (x2, y2), zone.color_bgr, 2)
                label = f"{zone.name} ({zone.obj_type[0].upper()})"
                cv2.putText(img, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, zone.color_bgr, 2)
            else:
                cv2.circle(img, (zone.cx, zone.cy), zone.radius, zone.color_bgr, 2)
                label = f"{zone.name} ({zone.obj_type[0].upper()})"
                cv2.putText(img, label, (zone.cx - 30, zone.cy - zone.radius - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, zone.color_bgr, 2)
        return img

    def to_dict(self) -> dict:
        zones_list = []
        for z in self.zones:
            d = {'zone_id': z.zone_id, 'name': z.name, 'obj_type': z.obj_type,
                 'shape': z.shape, 'cx': z.cx, 'cy': z.cy}
            if z.shape == "rect":
                d['width'] = z.width
                d['height'] = z.height
            else:
                d['radius'] = z.radius
            zones_list.append(d)
        return {'zones': zones_list}

    @classmethod
    def from_dict(cls, data: dict) -> 'NORZoneManager':
        mgr = cls()
        zones_data = data.get('zones', [])
        if zones_data:
            for zd in zones_data:
                shape = zd.get('shape', 'circle')
                if shape == "rect":
                    mgr.add_rect(zd['name'], zd['obj_type'],
                                 int(zd['cx']), int(zd['cy']),
                                 int(zd['width']), int(zd['height']))
                else:
                    mgr.add_circle(zd['name'], zd['obj_type'],
                                   int(zd['cx']), int(zd['cy']), int(zd['radius']))
        else:
            novel = data.get('novel_zone')
            familiar = data.get('familiar_zone')
            if novel:
                mgr.add_circle("Object_Novel", "novel", int(novel[0]), int(novel[1]), int(novel[2]))
            if familiar:
                mgr.add_circle("Object_Familiar", "familiar", int(familiar[0]), int(familiar[1]), int(familiar[2]))
        return mgr
