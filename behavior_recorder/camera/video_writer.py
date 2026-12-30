# -*- coding: utf-8 -*-
"""VideoWriter creation with H.264 preference and playable-file probing.

``mp4v`` (MPEG-4 Part 2) MP4s are frequently rejected by the built-in Windows
Media Player even when the file is intact.  On Windows we prefer H.264 via
Media Foundation (``cv2.CAP_MSMF``), falling back to default-backend ``avc1``
and finally ``mp4v`` so a recording is never lost to an encoder failure.

Also provides :func:`probe_video` so callers verify that a finalized file
actually opens before registering it in the library.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2


def _even_positive(value: int, fallback: int = 640) -> int:
    v = int(value or 0)
    if v <= 0:
        v = int(fallback)
    if v <= 0:
        v = 2
    return v if v % 2 == 0 else v - 1


def _fourcc_str(code: int) -> str:
    try:
        return "".join(chr((int(code) >> (8 * i)) & 0xFF) for i in range(4))
    except Exception:
        return ""


def candidate_writers(fourcc: str = "auto", allow_fallback: bool = True) -> List[Tuple[str, int]]:
    """Return ordered ``(fourcc, backend_api)`` candidates to try."""
    f = (fourcc or "auto").lower()
    h264: List[Tuple[str, int]] = []
    msmf = getattr(cv2, "CAP_MSMF", None)
    if msmf is not None:
        h264.append(("avc1", msmf))
    h264.append(("avc1", cv2.CAP_ANY))

    if f in ("auto", ""):
        if allow_fallback:
            return h264 + [("mp4v", cv2.CAP_ANY)]
        return h264
    if f in ("h264", "avc1"):
        if allow_fallback:
            return h264 + [("mp4v", cv2.CAP_ANY)]
        return h264
    return [(f, cv2.CAP_ANY)]


def create_video_writer(output_path: str, fps: float, width: int, height: int,
                        fourcc: str = "auto", allow_fallback: bool = True
                        ) -> Tuple[Optional[cv2.VideoWriter], str]:
    """Open a ``VideoWriter`` with codec fallback.

    Returns ``(writer, codec_fourcc)`` on success (e.g. ``("avc1")`` or
    ``("mp4v")``), or ``(None, "")`` when every candidate failed.  Failed
    attempts never leave a new 0-byte file behind, and any writer returned has
    already passed ``isOpened()``.
    """
    w = _even_positive(width, 640)
    h = _even_positive(height, 480)
    rate = float(fps) if fps and float(fps) > 0 else 30.0

    out_dir = os.path.dirname(os.path.abspath(output_path))
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass

    preexisting_size = None
    if os.path.isfile(output_path):
        try:
            preexisting_size = os.path.getsize(output_path)
        except OSError:
            preexisting_size = 0

    for codec, api in candidate_writers(fourcc, allow_fallback=allow_fallback):
        writer = None
        opened = False
        try:
            writer = cv2.VideoWriter(
                output_path, api, cv2.VideoWriter_fourcc(*codec), rate, (w, h))
            opened = bool(writer.isOpened())
        except Exception:
            opened = False
        if opened and writer is not None:
            return writer, codec
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass

    # Clean up only empty files we ourselves just created (never a user's file).
    try:
        if os.path.isfile(output_path) and os.path.getsize(output_path) == 0:
            if preexisting_size is None:
                os.remove(output_path)
    except OSError:
        pass
    return None, ""


def probe_video(path: str) -> dict:
    """Best-effort read of a finalized video's playable properties."""
    info = {
        "opened": False,
        "fps": 0.0,
        "width": 0,
        "height": 0,
        "frame_count": 0,
        "duration_sec": 0.0,
        "fourcc": "",
        "size_bytes": os.path.getsize(path) if os.path.isfile(path) else 0,
    }
    if not os.path.isfile(path):
        return info
    cap = None
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return info
        info["opened"] = True
        info["fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        info["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        info["fourcc"] = _fourcc_str(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        if info["frame_count"] > 0 and info["fps"] > 0:
            info["duration_sec"] = info["frame_count"] / info["fps"]
    except Exception:
        pass
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    return info
