# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Open Field Test (OFT) analyzer — a Tkinter GUI app that tracks mouse (rodent) movement in open-field videos using YOLO object detection (ultralytics). Outputs trajectory, distance, center/periphery time, and exports results to Excel.

## Setup

- Python 3.11+, Windows + CUDA 12.1 required
- Install PyTorch from the CUDA-specific index first: `pip install -r requirements-cuda.txt`
- `requirements-cuda.txt` is missing `scipy` (needed by `auto_roi.py`); install it separately: `pip install scipy`
- `psutil` is an optional dependency for memory usage display in the status bar
- YOLO weights path is hardcoded in `main-gui.py:25` as an absolute path (`D:\code\oft\oft_version1\oft-main\MODEL\best.pt`). Users must update this or select a model via the GUI.
- No test suite, no linting setup, no CI/CD

## Running

- GUI mode: `python main-gui.py`
- CLI arena detection: `python main-gui.py --detect-square <video_path> [--save <output.jpg>]`
  - Uses projection-based detection only (`auto_roi.detect_open_field`), not Hough
  - Saves preview to `output/preview.jpg` by default

## Architecture

### Class hierarchy — multiple inheritance

`OFTAnalyzer` in `main-gui.py` inherits from three mixin classes in MRO order:
`GUIFunctions` → `ROIFunctions` → `AnalysisFunctions`

All mixins access shared state (`self.root`, `self.model`, `self.video_path`, `self.square_area`, etc.) defined in `OFTAnalyzer.__init__`. **New state variables must be initialized in `__init__`, never in the mixin class bodies.** The mixin files import their own dependencies independently (tkinter, cv2, numpy, etc.) rather than relying on main-gui.py.

### Module responsibilities

- **`main-gui.py`** — Entry point. Defines `OFTAnalyzer.__init__` (all state initialization), `main()` (CLI dispatch and GUI launch), and the MRO class definition.
- **`oft_gui_functions.py`** — `GUIFunctions` mixin. UI construction (`setup_ui`), video file selection (batch with dedup), model loading, video navigation (prev/next), manual ROI drawing (mouse drag → forced square), progress/status updates, frame display with scaling/centering, and Excel export of individual results.
- **`oft_roi_functions.py`** — `ROIFunctions` mixin. Arena auto-detection via projection method with a live preview popup for parameter tuning (edge_ratio, margin, sigma). Grid creation (4×4 with perspective support), center-area classification, Kalman filter initialization.
- **`oft_analysis_functions.py`** — `AnalysisFunctions` mixin. Batch video processing pipeline: loads per-video ROI, parses time-range inputs, runs YOLO detection (every 5th frame), applies Kalman smoothing, computes distances with perspective correction, generates trajectory PDFs, speed histograms, and multi-sheet Excel output (summary + trajectory). Supports interval analysis (fixed-duration segments) and Event CSV-based segmentation with camera timestamp alignment.
- **`oft_auto_detect.py`** — `ArenaHoughCalibrator` class. Canny edge + Hough line transform to detect arena boundaries and compute perspective transformation matrix. Supports point transformation, zone lookup, grid overlay drawing.
- **`auto_roi.py`** — Standalone gradient-projection-based arena detection (`detect_open_field`). Uses Sobel gradients + 1D projection + Gaussian smoothing to find arena borders. Requires `scipy`. Used both by the GUI auto-detect button and the CLI `--detect-square` mode.
- **`main-gui copy.py`** — Duplicate of `main-gui.py`. Do not edit; exists as a backup only.

### Arena detection methods

1. **Projection** (default, used by GUI auto-detect and CLI) — Sobel gradient magnitude → sum along X/Y axes → Gaussian smooth → find peaks in edge regions. Implemented in `auto_roi.py` (`detect_open_field`).
2. **Hough** (`ArenaHoughCalibrator` in `oft_auto_detect.py`) — Canny edges → HoughLinesP → classify horizontal/vertical → intersect lines → perspective warp. Not invoked by the GUI auto-detect button; only used when restoring a previously-saved ROI that includes Hough calibration corners.

### Data flow

1. User selects video(s) → sets ROI (auto-detect or manual draw) → ROI stored in `self.video_rois[path]` as a dict: `{'square_area': (x, y, side), 'arena_corners': np.array or None, 'arena_size': int}`. Legacy tuple format `(x, y, side)` is still supported on read.
2. "Batch analyze" → `AnalysisFunctions.process_video()` loops over all videos
3. Per video: loads ROI from `video_rois` dict → runs YOLO every 5th frame → Kalman filter smoothing → perspective correction → accumulates distance/center metrics → exports Excel + trajectory PDF
4. Output directory chosen by user at start of batch; per-video intermediate files cleaned up, only batch summary + last trajectory kept

### Perspective correction mode

When Hough calibration succeeds, `self.arena_calibrator` is set (has `M` and `M_inv` matrices). This enables:
- `get_corrected_position()` transforms raw pixel coords to corrected arena space
- `is_in_center_area()` / `is_in_square_area()` work in both corrected and raw modes
- Trajectory PDF renders in the corrected 650×650 pixel space

### Event segmentation

Optional feature: aligns frame data with external event CSV files (columns: `start_time`, `end_time`, `event_type`) paired with camera timestamp CSVs (columns: `frame_index`, `timestamp`). Files can be auto-matched by naming convention (`<prefix>_events_<timestamp>.csv`).

## Code Style

- **Non-standard indentation**: method bodies inside mixin classes (`oft_gui_functions.py`, `oft_roi_functions.py`, `oft_analysis_functions.py`) use **12-space indent** instead of the standard 8 (Python's 4-space style). The class definitions and top-level functions use standard indentation. Match this — do not "fix" it.
- Files use CRLF line endings
- All UI text and user-facing messages are in **Chinese (简体中文)**. Keep this consistent.
- Variable naming uses snake_case with descriptive prefixes (e.g., `self.square_area`, `self.arena_hough_params`)
- Tkinter `ttk` widgets preferred over base `tk` widgets for themed appearance
