# -*- coding: utf-8 -*-
"""JSON-backed library index (``library.json``).

The store owns the list of :class:`RecordingSession` entries, persists them to
a single JSON file next to this package, and offers the operations the Library
tab needs: add, remove, update, filter, retag, register external files (probing
their properties), and resync against the filesystem.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import cv2

from .session import (
    STATUS_MISSING,
    STATUS_OK,
    STATUS_PARTIAL,
    RecordingSession,
    default_library_path,
    video_extensions,
)


class LibraryStore:
    """Persist and query the recording library."""

    def __init__(self, path: str = None) -> None:
        self._path = path or default_library_path()
        self._records: List[RecordingSession] = []
        self._load()

    # -- persistence --------------------------------------------------------

    def _load(self) -> None:
        try:
            if os.path.isfile(self._path):
                with open(self._path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, list):
                    self._records = [RecordingSession.from_dict(d)
                                     for d in raw if isinstance(d, dict)]
        except (OSError, ValueError):
            # Unreadable/corrupt index: start empty rather than crash.
            self._records = []

    def save(self) -> None:
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump([r.to_dict() for r in self._records],
                          f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    # -- queries ------------------------------------------------------------

    def list_records(self, paradigm: Optional[str] = None) -> List[RecordingSession]:
        """All records, optionally filtered by paradigm (None = any)."""
        if paradigm is None:
            return list(self._records)
        return [r for r in self._records if r.paradigm == paradigm]

    def get(self, record_id: str) -> Optional[RecordingSession]:
        for r in self._records:
            if r.id == record_id:
                return r
        return None

    def find_by_path(self, path: str) -> Optional[RecordingSession]:
        norm = os.path.normcase(os.path.abspath(path))
        for r in self._records:
            if os.path.normcase(os.path.abspath(r.path)) == norm:
                return r
        return None

    def by_id(self, record_id: str) -> RecordingSession:
        r = self.get(record_id)
        if r is None:
            raise KeyError(f"no library record with id {record_id}")
        return r

    # -- mutations ----------------------------------------------------------

    def add(self, session: RecordingSession) -> RecordingSession:
        self._records.append(session)
        self.save()
        return session

    def remove(self, record_id: str) -> Optional[RecordingSession]:
        r = self.get(record_id)
        if r is not None:
            self._records.remove(r)
            self.save()
        return r

    def update(self, session: RecordingSession) -> RecordingSession:
        """Replace an existing entry in place (matched by id)."""
        for i, r in enumerate(self._records):
            if r.id == session.id:
                self._records[i] = session
                self.save()
                return session
        return self.add(session)

    def set_tag(self, record_id: str, paradigm: Optional[str]) -> RecordingSession:
        r = self.by_id(record_id)
        r.paradigm = paradigm
        self.save()
        return r

    def refresh_status(self, record_id: str) -> RecordingSession:
        """Re-check whether the record's file exists; update ``status``."""
        r = self.by_id(record_id)
        if r.exists:
            if r.status != STATUS_PARTIAL:
                r.status = STATUS_OK
        else:
            r.status = STATUS_MISSING
        self.save()
        return r

    # -- bulk ---------------------------------------------------------------

    def resync(self) -> int:
        """Mark all records whose file is missing; returns count missing."""
        missing = 0
        for r in self._records:
            if r.exists:
                if r.status == STATUS_MISSING:
                    r.status = STATUS_OK
            else:
                r.status = STATUS_MISSING
                missing += 1
        self.save()
        return missing

    # -- external registration ---------------------------------------------

    @staticmethod
    def _probe_video(path: str) -> dict:
        """Read duration/fps/size from a video file (best effort)."""
        info = {"duration_sec": 0.0, "fps": 0.0, "width": 0, "height": 0,
                "size_bytes": int(os.path.getsize(path)) if os.path.isfile(path) else 0}
        cap = cv2.VideoCapture(path)
        try:
            if cap.isOpened():
                info["fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = info["fps"]
                if total > 0 and fps > 0:
                    info["duration_sec"] = total / fps
        finally:
            cap.release()
        return info

    def register_external(self, path: str,
                          paradigm: Optional[str] = None) -> RecordingSession:
        """Add a video file that already exists on disk to the library.

        If the path is already registered, returns the existing record unchanged
        (no duplicates).
        """
        path = os.path.abspath(path)
        existing = self.find_by_path(path)
        if existing is not None:
            return existing
        info = self._probe_video(path)
        session = RecordingSession.for_new_recording(
            path, paradigm=paradigm, **info,
            status=STATUS_OK if os.path.isfile(path) else STATUS_MISSING)
        return self.add(session)

    def register_recording(self, path: str, *, paradigm: Optional[str] = None,
                           duration_sec: float = 0.0, fps: float = 0.0,
                           width: int = 0, height: int = 0,
                           size_bytes: int = 0,
                           status: str = STATUS_OK) -> RecordingSession:
        """Add a just-recorded video (metadata supplied by the Record tab)."""
        path = os.path.abspath(path)
        existing = self.find_by_path(path)
        if existing is not None:
            return existing
        session = RecordingSession.for_new_recording(
            path, paradigm=paradigm, duration_sec=duration_sec, fps=fps,
            width=width, height=height, size_bytes=size_bytes, status=status)
        return self.add(session)
