# -*- coding: utf-8 -*-
"""Batch transcode mp4v (or other non-H.264) videos to Windows-playable H.264.

Useful for older ``behavior_recorder`` MP4s and for videos recorded by external
software (such as Intan RHX) that use ``mp4v`` fourcc, which the built-in
Windows Media Player frequently refuses to open.

Run from inside ``behavior_recorder/``:

    D:\\anaconda\\envs\\yolo\\python.exe transcode_h264.py <file_or_folder> [...] ^
        [--out-dir DIR] [--recursive]

Safety & limits:
- Source files are NEVER modified, moved, or deleted.
- Already-H.264 files (``avc1``/``h264``) and ``*_h264.mp4`` outputs are skipped.
- Every output is written as H.264 (no silent mp4v fallback) and verified with
  ``cv2.VideoCapture`` before being reported as converted; failed partial
  outputs are removed.
- This fixes *codec playback compatibility* only. It cannot restore real time
  in an old video that was already time-compressed (e.g. 10 fps frames stamped
  as 30 fps), nor open an MP4 whose ``moov`` index was never written because the
  recorder crashed or was force-killed.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from camera.video_writer import create_video_writer, probe_video  # noqa: E402

VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov")
H264_FOURCCS = ("avc1", "h264")


def _unique_path(directory: str, stem: str, ext: str = ".mp4") -> str:
    candidate = os.path.join(directory, stem + ext)
    n = 1
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{stem}_{n}{ext}")
        n += 1
    return candidate


def collect_inputs(paths: List[str], recursive: bool = False) -> List[str]:
    found: List[str] = []
    seen = set()
    for p in paths:
        p = os.path.abspath(p)
        candidates: List[str] = []
        if os.path.isfile(p):
            if p.lower().endswith(VIDEO_EXTS):
                candidates = [p]
        elif os.path.isdir(p):
            if recursive:
                for root, _dirs, files in os.walk(p):
                    for name in sorted(files):
                        if name.lower().endswith(VIDEO_EXTS):
                            candidates.append(os.path.join(root, name))
            else:
                for name in sorted(os.listdir(p)):
                    full = os.path.join(p, name)
                    if os.path.isfile(full) and name.lower().endswith(VIDEO_EXTS):
                        candidates.append(full)
        for c in candidates:
            key = os.path.normcase(c)
            if key not in seen:
                seen.add(key)
                found.append(c)
    return found


def transcode_file(src: str, out_dir: Optional[str] = None) -> dict:
    """Convert one video to ``<stem>_h264.mp4``. Returns a result dict."""
    src = os.path.abspath(src)
    stem, _ext = os.path.splitext(os.path.basename(src))
    result = {"src": src, "dst": "", "status": "failed", "reason": ""}

    if stem.lower().endswith("_h264"):
        result.update(status="skipped", reason="already a _h264 transcode")
        return result

    info = probe_video(src)
    if not info["opened"]:
        result["reason"] = (
            "source cannot be opened (missing/corrupt MP4 index or unsupported "
            "codec); transcode cannot recover it")
        return result
    if info["fourcc"].lower() in H264_FOURCCS:
        result.update(status="skipped", reason="already H.264 (avc1/h264)")
        return result

    dst_dir = os.path.abspath(out_dir) if out_dir else os.path.dirname(src)
    try:
        os.makedirs(dst_dir, exist_ok=True)
    except OSError as exc:
        result["reason"] = f"cannot create output folder: {exc}"
        return result
    dst = _unique_path(dst_dir, stem + "_h264")
    result["dst"] = dst

    cap = None
    writer = None
    frames_written = 0
    try:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            result["reason"] = "source VideoCapture failed to open"
            return result
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 240:
            fps = 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w <= 0 or h <= 0:
            result["reason"] = "source reported invalid frame size"
            return result
        w_even = max(2, w - (w % 2))
        h_even = max(2, h - (h % 2))

        writer, codec = create_video_writer(
            dst, fps, w_even, h_even, fourcc="h264", allow_fallback=False)
        if writer is None:
            result["reason"] = (
                "no H.264 encoder is available on this machine "
                "(Media Foundation / OpenH264 failed)")
            return result

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame.shape[1] != w_even or frame.shape[0] != h_even:
                frame = cv2.resize(frame, (w_even, h_even))
            writer.write(frame)
            frames_written += 1
    except Exception as exc:
        result["reason"] = f"transcode error: {exc}"
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass

    out_info = probe_video(dst) if os.path.isfile(dst) else {"opened": False, "frame_count": 0}
    ok = (result["reason"] == "" and frames_written > 0 and out_info["opened"]
          and out_info["frame_count"] > 0
          and abs(out_info["frame_count"] - frames_written) <= max(2, frames_written // 50)
          and out_info.get("fourcc", "").lower() in H264_FOURCCS)
    if ok:
        result.update(status="converted",
                      reason=f"{frames_written} frames @ {fps:.2f} fps -> {dst}")
        return result

    result["reason"] = result["reason"] or (
        f"verification failed (wrote {frames_written} frames, read back "
        f"{out_info.get('frame_count', 0)}, opened={out_info['opened']})")
    try:
        if os.path.isfile(dst):
            os.remove(dst)
    except OSError:
        pass
    result["dst"] = ""
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Transcode mp4v videos to H.264 MP4 (non-destructive).")
    parser.add_argument("inputs", nargs="+",
                        help="Video files and/or folders to convert.")
    parser.add_argument("--out-dir", default="",
                        help="Output directory (default: alongside each source).")
    parser.add_argument("--recursive", action="store_true",
                        help="Recurse into subfolders of input directories.")
    args = parser.parse_args(argv)

    files = collect_inputs(args.inputs, recursive=args.recursive)
    if not files:
        print("No matching video files found.")
        return 1

    counts = {"converted": 0, "skipped": 0, "failed": 0}
    for i, src in enumerate(files, 1):
        r = transcode_file(src, out_dir=args.out_dir or None)
        counts[r["status"]] += 1
        tag = r["status"].upper()
        if r["status"] == "converted":
            print(f"[{i}/{len(files)}] {tag}: {os.path.basename(src)} -> "
                  f"{os.path.basename(r['dst'])} ({r['reason']})")
        else:
            print(f"[{i}/{len(files)}] {tag}: {src} — {r['reason']}")

    print(f"\nDone: {counts['converted']} converted, "
          f"{counts['skipped']} skipped, {counts['failed']} failed.")
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
