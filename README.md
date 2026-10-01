# Rodent Behavior Analysis Platform

Video-based behavioral analysis software for rats/mice built on **PyQt5 + YOLO**,
covering six paradigms: **EPM** (Elevated Plus Maze), **OFT** (Open Field Test),
**Barnes maze**, **NOR** (Novel Object Recognition), **TST** (Tail Suspension
Test), and **FST** (Forced Swim Test).

Provides automatic tracking, zone classification, behavior metric computation,
trajectory/heatmap visualization, and Excel/chart export.

## Repository layout

| Directory | Description |
|---|---|
| `behavior_main/` | **Unified platform (main app)**: launcher with six paradigm modules |
| `behavior_recorder/` | **Behavior Recorder & Analyzer (standalone, English UI)**: Record / Library / Analyze tabs, live analysis while recording, Arduino TTL triggering; EPM/OFT/Barnes/NOR only |
| `epm_analyzer/` | Legacy standalone EPM app; its `model/` dir also supplies the EPM weights for the unified platform — **do not delete** |
| `oft/`, `NOR/`, `barnes_maze/` | Legacy single-file apps (oft is Tkinter with a Chinese UI); their model dirs are also referenced by the unified platform |
| `fit.py` | Standalone CLI: fits an EPM cross ROI from a YOLO segmentation mask (`python fit.py --help`) |

> `behavior_recorder/` is fully standalone and must never import code from other
> directories; `behavior_main/` only loads model weights from the legacy dirs, never code.

## Requirements

- Windows + Python 3.x
- Dependencies (install manually, no requirements.txt):

```bash
pip install PyQt5 opencv-python numpy pandas scipy matplotlib openpyxl ultralytics
# Optional: reportlab (doc generation), psutil, tensorrt (one-click TensorRT engine export)
```

- GPU acceleration: install PyTorch from the cu121 index first (see
  `oft/requirements-cuda.txt`).

## Quick start

### Unified platform (behavior_main)

Must run from inside `behavior_main/` (non-package relative imports):

```bash
cd behavior_main
python main.py
```

### Behavior Recorder (behavior_recorder)

```bash
cd behavior_recorder
python main.py                  # normal launch
python main.py --test-source    # synthetic moving-blob camera, full flow without hardware
```

A missing/unplugged Arduino degrades to a status hint and never blocks recording.

## Verification & tests

```bash
cd behavior_main      && python _verify_imports.py          # import-chain smoke test (no GUI)
cd behavior_recorder  && python _verify_imports.py          # same
cd behavior_recorder  && python smoke_test.py               # headless end-to-end: record → library → analyze → export
cd behavior_recorder  && python integration_test.py         # full GUI integration test (needs a display)
cd behavior_recorder  && python arduino_test_gui.py         # offline Arduino TTL diagnostics
```

## Packaging a Windows exe

```bash
cd behavior_main
build_exe.bat    # PyInstaller (onedir), needs the yolo conda env, takes 5–15 min
```

Output: `dist/BehaviorPlatform/BehaviorPlatform.exe` (onedir, not onefile:
torch + CUDA DLLs are GBs). Build artifacts (`build/`, `dist/`, `build_log.txt`)
are gitignored and can be rebuilt at any time.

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

## Legacy apps

Run from their own directories: `oft/` → `python main-gui.py`;
`epm_analyzer/` → `python main.py`. `NOR/` and `barnes_maze/` are single-file
scripts. The legacy dirs are kept mainly as model storage and historical
reference — new development belongs in `behavior_main/` or `behavior_recorder/`.

## Docs

- [CLAUDE.md](CLAUDE.md) — in-depth architecture notes (module structure, data flow, gotchas)
- [AGENTS.md](AGENTS.md) — concise working guide for AI agents
- [behavior_recorder/PRD.md](behavior_recorder/PRD.md) — product spec for the recorder app
- [oft/CLAUDE.md](oft/CLAUDE.md) — legacy OFT app notes
