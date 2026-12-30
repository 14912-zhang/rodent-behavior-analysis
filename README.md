# Rodent Behavior Analysis Platform

Video-based behavioral analysis software for rats/mice built on **PyQt5 + YOLO**,
covering six paradigms: **EPM** (Elevated Plus Maze), **OFT** (Open Field Test),
**Barnes maze**, **NOR** (Novel Object Recognition), **TST** (Tail Suspension
Test), and **FST** (Forced Swim Test).

Provides automatic tracking, zone classification, behavior metric computation,
trajectory/heatmap visualization, and Excel/chart export.

The current version also integrates **RodentFlow (Windows)** — a seventh card in
`behavior_main/` and a fourth tab in `behavior_recorder/` for launching the
official app, importing its `run1` results (metrics, segments, trajectory,
summary) and exporting them to Excel/heatmaps.

## Repository layout

| Directory | Description |
|---|---|
| `behavior_main/` | **Unified platform (main app)**: launcher with six paradigm modules + the **RodentFlow** card |
| `behavior_recorder/` | **Behavior Recorder & Analyzer (standalone, English UI)**: Record / Library / Analyze / RodentFlow tabs, live analysis while recording, wall-clock paced H.264 recording, Arduino TTL triggering; EPM/OFT/Barnes/NOR + RodentFlow |
| `epm_analyzer/` | Legacy standalone EPM app; its `model/` dir also supplies the EPM weights for the unified platform — **do not delete** |
| `oft/`, `NOR/`, `barnes_maze/` | Legacy single-file apps (oft is Tkinter with a Chinese UI); their model dirs are also referenced by the unified platform |
| `fit.py` | Standalone CLI: fits an EPM cross ROI from a YOLO segmentation mask (`python fit.py --help`) |
| `MANUAL_ROI_REVIEW_REPORT.md` | Review notes for the manual ROI calibration feature |

> `behavior_recorder/` is fully standalone and must never import code from other
> directories; `behavior_main/` only loads model weights from the legacy dirs, never code.

## Requirements

- Windows + Python 3.11+
- Dependencies (install manually, no requirements.txt):

```bash
pip install PyQt5 opencv-python numpy pandas scipy matplotlib openpyxl ultralytics
# Optional: reportlab (doc generation), psutil, tensorrt (one-click TensorRT engine export)
```

- GPU acceleration: install PyTorch from the cu121 index first (see
  `oft/requirements-cuda.txt`).
- RodentFlow integration: **RodentFlow 2.1** must be installed from the
  Microsoft Store (`ZiqingShi.RodentFlow`). The app supplies the ONNX models
  and runtime; the behavior apps discover it via the installed package.

## Quick start

### Unified platform (`behavior_main`)

Must run from inside `behavior_main/` (non-package relative imports):

```bash
cd behavior_main
python main.py
```

### Behavior Recorder (`behavior_recorder`)

```bash
cd behavior_recorder
python main.py                  # normal launch
python main.py --test-source    # synthetic moving-blob camera, full flow without hardware
```

A missing/unplugged Arduino degrades to a status hint and never blocks recording.
The Record tab writes H.264 (`avc1` via `CAP_MSMF`) with an `mp4v` fallback; old
`mp4v` files can be converted non-destructively with
`python transcode_h264.py <files_or_folders...> [--out-dir DIR] [--recursive]`.

## RodentFlow integration

- **behavior_main** — start page card **RodentFlow (Windows)**:
  **Launch RodentFlow** activates the installed Store app; **Import Results**
  accepts a `run1` folder (or its `results` folder / a session folder and picks
  the latest run) and shows **Metrics**, **Segments**, **Trajectory** and
  **Summary**; **Export Excel** writes Summary + Trajectory sheets.
- **behavior_recorder** — tab **RodentFlow**: same import views plus a
  **Recent runs** dropdown, a **Heatmap** tab generated from the trajectory,
  Excel export (Summary / Statistics / per-video sheets) and a calibration
  editor for the RodentFlow forms.
- The integration code lives in `behavior_recorder/external/rodentflow*.py`,
  `analysis/rodentflow_live_thread.py`, `ui/rodentflow_tab.py` and
  `ui/rodentflow_calibration_dialog.py`, plus
  `behavior_main/modules/rodentflow/`.
- Two upstream reference repositories are **not** included in this repo (they
  are third-party downloads, ~390 MB together):
  `RodentFlow-Windows` (Swift engine + C# CLI/GUI source, ONNX runtime models —
  no prebuilt exe) and `RodentStudio-CoreML-Models` (Core ML `.mlpackage`
  weights, unusable on Windows). They are only reference/download sources; the
  behavior apps use the installed Microsoft Store app. If needed, clone the
  upstream repositories under those folder names beside the apps.

## Verification & tests

```bash
cd behavior_main      && python _verify_imports.py          # import-chain smoke test (no GUI)
cd behavior_main      && python _verify_oft_events.py       # OFT event/CamTS loaders + widget wiring
cd behavior_main      && python _verify_oft_heatmap.py      # OFT heatmap coordinate spaces
cd behavior_recorder  && python _verify_imports.py          # import-chain smoke test (no GUI)
cd behavior_recorder  && python _verify_rodentflow.py       # Store-app discovery, model readiness, results parsing
cd behavior_recorder  && python _verify_rodentflow_live.py  # synthetic live path through ABI + ONNX
cd behavior_recorder  && python _verify_rodentflow_gpu.py   # DirectML vs CPU provider + latency
cd behavior_recorder  && python _verify_rodentflow_forms.py # form keys vs engine params
cd behavior_recorder  && python _verify_rodentflow_calibration.py
cd behavior_recorder  && python _verify_rodentflow_nor4.py  # NOR with four host-tracked objects
cd behavior_recorder  && python smoke_test.py               # headless end-to-end: record → library → analyze → export
cd behavior_recorder  && python integration_test.py         # full GUI integration test (needs a display)
cd behavior_recorder  && python _verify_recording_reliability.py  # fps drops, stop races, H.264 transcode
cd behavior_recorder  && python arduino_test_gui.py         # offline Arduino TTL diagnostics
```

The RodentFlow verification scripts skip the parts that need a sample run or an
installed Store app when those are unavailable.

## Packaging a Windows exe

```bash
cd behavior_main
build_exe.bat    # PyInstaller (onedir), needs the yolo conda env, takes 5–15 min
```

Output: `dist/BehaviorPlatform/BehaviorPlatform.exe` (onedir, not onefile:
torch + CUDA DLLs are GBs). Build artifacts (`build/`, `dist/`, `build_log.txt`)
are gitignored and can be rebuilt at any time. Check the interpreter path inside
`build_exe.bat` points to your local `yolo` environment before building.

## Model weights

| App | Weights | Location |
|---|---|---|
| behavior_main | `mouse.pt` + `field.pt` (EPM) | `epm_analyzer/model/` (hardcoded, do not move) |
| behavior_main | OFT / Barnes / NOR | `oft/MODEL/best.pt`, `barnes_maze/model/best.pt`, `NOR/model/best.pt` |
| behavior_recorder | self-contained | `behavior_recorder/models/` (app-relative paths; the folder is portable) |

- TensorRT `.engine` / `.onnx` files are machine-specific artifacts exported at
  runtime from the `.pt`; they are gitignored and inference falls back to the
  `.pt` when missing.
- Engines must be built on the machine that runs inference — never copy them
  between machines.
- RodentFlow's ONNX models come from the installed Microsoft Store app and are
  not stored in this repository.

## Legacy apps

Run from their own directories: `oft/` → `python main-gui.py`;
`epm_analyzer/` → `python main.py`. `NOR/` and `barnes_maze/` are single-file
scripts. The legacy dirs are kept mainly as model storage and historical
reference — new development belongs in `behavior_main/` or `behavior_recorder/`.

## Docs

- [`MANUAL_ROI_REVIEW_REPORT.md`](MANUAL_ROI_REVIEW_REPORT.md) — manual ROI calibration review notes
- [`behavior_recorder/PRD.md`](behavior_recorder/PRD.md) — product spec for the recorder app
