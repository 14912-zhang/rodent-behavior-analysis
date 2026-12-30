# -*- coding: utf-8 -*-
"""Library data model: the ``RecordingSession`` entry persisted in library.json.

A session is one recorded (or externally imported) video file with the metadata
the library needs to list, filter, tag, and analyze it.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import List, Optional

# Valid paradigm tags. ``None`` means untagged.
PARADIGMS = ("epm", "oft", "barnes", "nor", "rodentflow")
PARADIGM_LABELS = {
    "epm": "EPM",
    "oft": "OFT",
    "barnes": "Barnes",
    "nor": "NOR",
    "rodentflow": "RF",
}

# Valid statuses.
STATUS_OK = "ok"
STATUS_PARTIAL = "partial"   # recording interrupted (unplugged / disk full)
STATUS_MISSING = "missing"   # file no longer on disk


@dataclass
class RecordingSession:
    """One video in the library index."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    path: str = ""
    filename: str = ""
    created_at: str = ""          # ISO-8601 local, e.g. 2026-08-11T15:30:45
    duration_sec: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    size_bytes: int = 0
    paradigm: Optional[str] = None   # None | 'epm' | 'oft' | 'barnes' | 'nor'
    status: str = STATUS_OK

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> "RecordingSession":
        known = {f.name for f in RecordingSession.__dataclass_fields__.values()}
        return RecordingSession(**{k: v for k, v in data.items() if k in known})

    # -- helpers ------------------------------------------------------------

    @property
    def paradigm_label(self) -> str:
        if not self.paradigm:
            return "-"
        return PARADIGM_LABELS.get(self.paradigm, self.paradigm)

    @property
    def exists(self) -> bool:
        return os.path.isfile(self.path)

    @classmethod
    def for_new_recording(cls, path: str, *, paradigm: Optional[str] = None,
                          duration_sec: float = 0.0, fps: float = 0.0,
                          width: int = 0, height: int = 0,
                          size_bytes: int = 0,
                          status: str = STATUS_OK) -> "RecordingSession":
        """Build a fresh entry for a just-recorded video."""
        return cls(
            path=path,
            filename=os.path.basename(path),
            created_at=datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            duration_sec=duration_sec,
            fps=fps,
            width=width,
            height=height,
            size_bytes=size_bytes,
            paradigm=paradigm,
            status=status,
        )


def default_library_path() -> str:
    """Absolute path of the library index next to this package."""
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "library.json")


def format_duration(seconds: float) -> str:
    """``mm:ss`` (or ``hh:mm:ss`` for long sessions) for table display."""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_size(size_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024 or unit == "GB":
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} GB"


def video_extensions() -> List[str]:
    return [".mp4", ".avi", ".mkv", ".mov"]
