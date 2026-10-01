# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout — read this first

This repo holds **multiple generations of the same rodent behavioral-analysis software**. Knowing which one to edit is the most important thing to get right:

- **[behavior_main/](behavior_main/)** — the current **unified PyQt5 platform**. This is the app being actively developed. A launcher window lets the user pick one of six paradigms (EPM, OFT, Barnes, NOR, TST, FST), each implemented as a module. **Most work belongs here.**
- **[oft/](oft/)** — legacy **standalone Tkinter** OFT app. Has its own [oft/CLAUDE.md](oft/CLAUDE.md); note its **12-space indentation quirk** (do not "fix" it) and Chinese UI. Keep as-is unless asked.
- **[epm_analyzer/](epm_analyzer/)** — legacy **standalone PyQt5** EPM app (same `models`/`roi_manager`/`analyzer`/`worker`/`dialogs` shape as the unified modules — it is the predecessor of [behavior_main/modules/epm/](behavior_main/modules/epm/)). Its `model/` directory is **still referenced by the unified app** ([behavior_main/modules/epm/epm_widget.py](behavior_main/modules/epm/epm_widget.py) hardcodes `DEFAULT_MOUSE_MODEL` → `epm_analyzer/model/mouse.pt`), so do not delete it.
- **[NOR/](NOR/)** and **[barnes_maze/](barnes_maze/)** — legacy single-file standalone apps.
- **[fit.py](fit.py)** (repo root) — standalone CLI utility that fits a strict orthogonal geometric cross ROI from a YOLO segmentation mask for EPM. Chinese comments.
- **[behavior_recorder/](behavior_recorder/)** — a **new standalone "Behavior Recorder & Analyzer"** app (English UI, PRD at [behavior_recorder/PRD.md](behavior_recorder/PRD.md)). Three tabs (Record / Library / Analyze) in [behavior_recorder/app_window.py](behavior_recorder/app_window.py). Records sessions from a single USB/webcam, manages a JSON library, and runs offline analysis for **four paradigms (EPM/OFT/Barnes/NOR; TST/FST are deliberately out of scope)**. The Record tab also does **live analysis while recording** when a paradigm + model + ROI are set (live overlay preview, real-time metrics, results ready when recording stops — no re-analysis). It is **fully standalone** — analysis engines are copied from `behavior_main/modules/` into its own `analysis/` packages; it must never import from other folders. Run `cd behavior_recorder && python main.py` (`--test-source` swaps in a synthetic moving-blob camera so the whole Record → Library → Analyze flow runs without hardware); verify with `_verify_imports.py`, `smoke_test.py`, `integration_test.py`.

## Running

The unified app uses non-package relative imports (`from theme import …`, `from launcher import …` in [behavior_main/main.py](behavior_main/main.py)), and module widgets insert their parent dir onto `sys.path` to import `widgets`/`export`. **It must be run from inside [behavior_main/](behavior_main/):**

```bash
cd behavior_main
python main.py
```

Import smoke test (verifies the EPM, TST, and FST module chains plus shared `widgets/` imports, no GUI needed):

```bash
cd behavior_main
python _verify_imports.py
```

Documentation generators (capture module screenshots → PDF; build a tech PDF):

```bash
cd behavior_main
python generate_docs.py        # needs reportlab
python generate_tech_pdf.py
```

Package the unified app as a standalone Windows exe with PyInstaller (takes 5-15 min, needs ~8-12 GB free; full output in `build_log.txt`):

```bash
cd behavior_main
build_exe.bat    # or: python -m PyInstaller --noconfirm --clean BehaviorPlatform.spec
```

Result: `dist/BehaviorPlatform/BehaviorPlatform.exe`. [BehaviorPlatform.spec](behavior_main/BehaviorPlatform.spec) is **onedir, not onefile** (torch+CUDA DLLs are GBs; onefile would re-extract them on every launch), bundles the two EPM `.pt` models (the EPM module resolves them from `sys._MEIPASS` when frozen), and excludes `tensorrt` (engines are machine-specific; `model_utils` falls back to the `.pt`), `tkinter`, `PyQt6`/`PySide6`/`PySide2` (the yolo env has PyQt5 *and* PyQt6 installed; matplotlib's backend scan pulls PyQt6 in and PyInstaller aborts on multiple Qt bindings), and `IPython` (dead weight pulled in via pandas/matplotlib). `build_exe.bat` runs PyInstaller with the `yolo` conda env explicitly.

Legacy apps, run from their own directories: `python main-gui.py` (oft), `python main.py` (epm_analyzer), `python fit.py` (root, CLI with `--help`).

**No test suite. No linter. No CI. No requirements.txt for the unified app** — only [oft/requirements-cuda.txt](oft/requirements-cuda.txt) for the legacy Tkinter app.

## Dependencies (unified app, install manually)

`PyQt5`, `opencv-python`, `numpy`, `pandas`, `scipy`, `matplotlib`, `openpyxl`, `ultralytics` (YOLO). Optional: `reportlab` (doc generation), `psutil`, `tensorrt` (only for the one-click TensorRT engine export; see [behavior_main/widgets/model_utils.py](behavior_main/widgets/model_utils.py)). For CUDA, install PyTorch from the cu121 index first (see [oft/requirements-cuda.txt](oft/requirements-cuda.txt)).

## Unified app architecture

### Entry → launcher → lazy module load

[behavior_main/main.py](behavior_main/main.py) builds a `QApplication`, applies the `STYLESHEET` from [theme.py](behavior_main/theme.py) (currently a light palette - see Code style), and shows `LauncherWindow` ([launcher.py](behavior_main/launcher.py)). `LauncherWindow` renders one card per entry in `MODULE_REGISTRY` (epm/oft/barnes/nor/tst/fst). On click, `_create_module_widget` does a **lazy import** of `modules.<id>.<id>_widget` and **catches `ImportError`** to show a placeholder — so a half-implemented module never breaks the launcher. This is the intended pattern for adding a new paradigm.

### Module structure (the pattern to follow)

Every paradigm under [behavior_main/modules/](behavior_main/modules/) is a package with the same shape. To add or modify a module, mirror this:

| File | Responsibility |
|------|----------------|
| `models.py` | dataclasses: `Zone`, `TrackingFrame`, `BehaviorMetrics`, `VideoResult` |
| `roi_manager.py` | `ROIManager`: zone definitions + `scale_x`/`scale_y` (mm/pixel), `origin`, calibration state, resolution auto-scaling, per-video transforms (scale/rotate/offset) |
| `analyzer.py` | `TrackingAnalyzer`: per-frame zone classification, entry detection, metric calculation |
| `worker.py` | `AnalysisThread(QThread)`: background YOLO tracking with tracking-loss fallback |
| `dialogs.py` | `ROICalibrationDialog`: interactive mouse-driven ROI calibration |
| `<name>_widget.py` | `QWidget`: the UI shown inside the launcher's `QStackedWidget` |

EPM extras: `cross_fit.py`. OFT extras: `arena_calibrator.py`, `auto_roi.py`, `heatmap.py`. TST extras: `tst_legacy.py` / `tst_lis.py` (frozen legacy + LIS trackers), `gpu_backend.py` (OpenCV CUDA dispatch with CPU fallback — FST's `vision.py` reuses it), `segmentation.py` (background-subtraction mouse segmentation ported from MouseScope — no YOLO dependency). **FST has no YOLO model** — no `model_path`, no `prefer_engine`/TensorRT export; its worker takes per-video ROI data plus a params dict. FST is a port of MouseScope's forced-swim pipeline: `vision.py` (MouseScope vision primitives: `BackgroundSubtractor` [threshold/static/MOG2/KNN], `MorphologyProcessor`, `MouseDetector`, `OpticalFlowAnalyzer`, per-frame background cache, wired together by the `build_standard_processors` factory), `forced_swim.py` (`ForcedSwimTracker` — one per chamber ROI; active/immobile/uncertain/outside states, auto/manual immobility thresholds, smoothing, min-duration + gap-merge episode logic; also the result-drawing / ethogram / activity-curve renderers), `file_utils.py` (Windows/OpenCV Unicode-safe file writing), and `analyzer.py`'s `FSTAnalyzer` driving one tracker per chamber. `edge_detect.py` (SwimStruggleTracker `detect_edge` port) is **no longer used by the analysis pipeline** — only `_verify_imports.py` imports it. The TST minimum-duration filter uses the shared `modules/runs.py` (`split_runs`); FST implements its episode logic inside `ForcedSwimTracker`.

### Shared infrastructure (reuse, don't reinvent)

- [behavior_main/widgets/plot_canvas.py](behavior_main/widgets/plot_canvas.py) — `PlotCanvas` (matplotlib-in-Qt) plus module-agnostic drawers: `draw_trajectory`, `draw_heatmap`, `draw_zone_timeline`.
- [behavior_main/widgets/image_label.py](behavior_main/widgets/image_label.py) — `ScaledImageLabel` (QLabel that keeps an image fitted and re-scales on resize, so previews never overflow the GUI) + `show_frame_on_label`; used by the TST/FST preview labels.
- [behavior_main/modules/runs.py](behavior_main/modules/runs.py) — `split_runs` run-length helper behind the TST minimum-duration filter (FST does not use it; its episode logic lives in `ForcedSwimTracker`).
- [behavior_main/widgets/video_player.py](behavior_main/widgets/video_player.py) — `VideoPlayer` frame-display widget.
- [behavior_main/export/excel_export.py](behavior_main/export/excel_export.py) — `export_excel`, `export_batch_excel`, `default_filename`.
- [behavior_main/export/chart_export.py](behavior_main/export/chart_export.py) — `export_charts`.
- [behavior_main/theme.py](behavior_main/theme.py) — `COLORS` dict and `STYLESHEET`; module widgets pull colors directly from `COLORS`.
- [behavior_main/widgets/model_utils.py](behavior_main/widgets/model_utils.py) + [behavior_main/widgets/engine_export.py](behavior_main/widgets/engine_export.py) - **TensorRT engine acceleration, shared across the four YOLO modules (EPM/OFT/Barnes/NOR; TST/FST have no model).** `prefer_engine(model_path)` transparently swaps a `.pt` for its sibling `.engine` at analysis start (only when the `tensorrt` runtime is importable); `add_export_button(widget, layout, ...)` wires a one-click "Export to TensorRT" button + `EngineExportThread` onto any module widget. The widget contract it requires: a `model_path` attribute, a `model_path_label` (EPM) or `model_label` (OFT/NOR/Barnes) `QLabel`, a `_log(str)` method, and a `_check_ready()` method. Every module widget calls `prefer_engine(self.model_path)` immediately before building its `AnalysisThread`, and `add_export_button(self, model_layout, ...)` inside its model UI. Engines are GPU/CUDA-specific - build on the machine that runs inference; don't ship them between machines.

### Runtime data flow (per module)

`<name>_widget` builds a left control panel (model → videos → ROI calibrate → time range → batch analysis → export → log) and a right `QTabWidget` (preview / trajectory / heatmap / data table / timeline / batch summary). Batch analysis constructs an `AnalysisThread(video_paths, model_path, base_roi_manager, confidence, time_range, preview_interval, auto_scale_roi, per_video_adjustments, per_video_roi_managers)` and connects its signals: `progress`, `video_finished`, `all_finished`, `log`, `error`, `preview_frame`. The thread loops videos, loads YOLO once, runs detection per frame, feeds positions into a `TrackingAnalyzer`, and accumulates `VideoResult`s in `self.results`. The widget reads those results back to populate tables/charts and to export. **TST and FST diverge from this YOLO contract**: their workers are background-subtraction based (no model, no tracking-loss fallback) and take per-video ROI data plus a params dict instead of a model path.

`_check_ready()` gates the Start button on `model_path`, non-empty video list, and `roi_manager.is_calibrated` all being true.

### Key cross-cutting gotchas

- **Units**: distances/speeds are stored in **mm internally**; `BehaviorMetrics.to_dict()` divides by 10 for cm/s and by 1000 for m. UI table code repeats these conversions (see `_update_batch_table`). Match this when adding metrics.
- **ROI hit-testing**: `Zone.contains()` uses point-in-polygon when `polygon` is set (rotated ROI), else axis-aligned bounding box.
- **Entry detection**: a zone entry is counted only after 2+ consecutive frames in that zone (`zone_history` deque, maxlen 5).
- **Resolution independence**: `ROIManager.get_roi_for_frame()` auto-scales zones to the current video's frame shape using `_calibration_frame_shape`; toggle with the "Auto-adapt ROI" checkbox. Per-video `scale`/`rotate`/`offset` adjustments come from the calibration dialog and apply on top of whichever ROI source is used. A per-video fully-fitted ROI (passed in `per_video_roi_managers`, e.g. from EPM seg-fit / Auto Fit) takes precedence over the auto-scaled base ROI when present.
- **Tracking-loss fallback**: the worker holds the last detected position for up to `max_lost_frames` (default 30) frames.
- **Default model path**: EPM hardcodes a relative path back into the legacy `epm_analyzer/model/`. OFT/Barnes/NOR load models via the GUI.

## behavior_recorder architecture

- **Spec-driven analysis**: [behavior_recorder/analysis/registry.py](behavior_recorder/analysis/registry.py) defines `ParadigmSpec` + `PARADIGM_REGISTRY` — one spec per paradigm holding every paradigm-specific callable: offline (build the worker, calibrate/persist the ROI, extract summary rows / trajectory frames for display + export) and live (build ROI/analyzer, per-frame `detect` → `ingest`, `draw_overlay`, `build_result`). The callables are appended to the ported worker modules, which all expose the uniform 6-signal worker contract (`progress` / `video_finished` / `all_finished` / `log` / `error` / `preview_frame`). TST/FST are intentionally absent from the registry.
- **Generic UI**: [behavior_recorder/ui/analyze_tab.py](behavior_recorder/ui/analyze_tab.py) serves all four paradigms with zero per-paradigm code — it only wires the uniform worker contract to progress bar, preview, log, charts, and table. [behavior_recorder/analysis/runner.py](behavior_recorder/analysis/runner.py) `ParadigmRunner` owns one analysis run (worker + results keyed by video path) and produces the table/Excel artifacts. Cross-tab handoff is `MainWindow.push_videos_to_analyze(paths)`.
- **Live analysis while recording**: [behavior_recorder/analysis/live_thread.py](behavior_recorder/analysis/live_thread.py) `LiveAnalysisThread` subclasses `camera/recording_thread.py`'s `RecordingThread` (which owns the frame-source injection for `--test-source`, pause/resume/stop, disk-space checks) and adds every-Nth-frame `detect` → `ingest`, the spec's overlay as the throttled preview, periodic `metrics_ready` snapshots, and a `session_finished` `*VideoResult` at stop. [behavior_recorder/analysis/model_cache.py](behavior_recorder/analysis/model_cache.py) caches the YOLO model process-wide so it loads once on the GUI thread before recording starts.
- **Arduino TTL interface**: [behavior_recorder/hardware/arduino_io.py](behavior_recorder/hardware/arduino_io.py) `ArduinoIO(QObject)` wraps pyserial on newline-terminated ASCII (`P8` = pulse D8, `H9`/`L9` = D9 level). Firmware sketch: [behavior_recorder/firmware/ttl_pulse.ino](behavior_recorder/firmware/ttl_pulse.ino). **D8** pulses at recording start & stop — fired from `RecordingThread._ttl_start/_ttl_stop` (inherited by `LiveAnalysisThread`); **D9** is the **NOR-exploration level** — HIGH while the mouse's nose is inside any object zone, driven transitionally (only on changes) in the live thread via the per-spec `is_exploring(roi, x, y)` hook ([ParadigmSpec](behavior_recorder/analysis/registry.py), defined for NOR only). A missing/unplugged board degrades to a status/log and never blocks or crashes recording; use the "Reconnect" button after fixing the cable. Config keys `arduino_enabled/port/baud/pulse_ms`; the Record tab has an "Arduino TTL Interface" group with the wire-up. A standalone diagnostic GUI — [behavior_recorder/arduino_test_gui.py](behavior_recorder/arduino_test_gui.py) (run `python arduino_test_gui.py`) — drives every firmware command (`P8/P9/H8/L8/H9/L9`) off-line, plus one-click "Recording cycle" / "NOR exploration" simulations.
- **Supporting dirs**: `camera/` (`camera_manager`, `preview_thread`, `recording_thread`, `synthetic_source`), `library/` (`library_store` + `session`, JSON on disk), `export/` (Excel + charts), `widgets/` (local copies of the shared `image_label` / `plot_canvas`, used by the Record and Analyze tabs), and bundled YOLO weights in `models/` found via `registry.bundled_model()`. **One model per paradigm, mirroring `behavior_main`**: `mouse.pt`→EPM, `oft.pt` (pose), `barnes.pt` (detect), `nor.pt` (pose — the nose-keypoint model NOR needs; copied byte-identical from `oft/model/best.pt`, `barnes_maze/model/best.pt`, `NOR/model/best.pt`), plus `field.pt` — the EPM auto-ROI segment model. Note the bundled `mouse.pt` is actually a **`field`-class detect model**, not a mouse detector (EPM tracks best-box centers, so it still works). Model paths are stored/displayed **app-relative** (`models\mouse.pt`) by `bundled_model()` and made absolute via `registry.resolve_model_path()` at the point of use, so the folder is CWD-independent and portable; `config.json` persists relative too (`portable_model_path()` trims a browsed bundled path back to relative).

## Code style

- Unified app: standard 4-space indent, CRLF line endings, **English** UI text.
- Legacy [oft/](oft/) app: **12-space** indent inside mixin method bodies and **Chinese (简体中文)** UI — see [oft/CLAUDE.md](oft/CLAUDE.md). Do not normalize these.
- Light (white) theme is the current default for new UI (the previous dark palette is kept as a comment in [behavior_main/theme.py](behavior_main/theme.py) for revert); source colors from `theme.COLORS` rather than hardcoding hex where practical (existing widgets mix both).
