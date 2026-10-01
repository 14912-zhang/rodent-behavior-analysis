# AGENTS.md

Guidance for AI agents working in this repository. A fuller deep-dive lives in
[CLAUDE.md](CLAUDE.md) — read it before changing sensitive areas (analysis
pipelines, ROI/units, packaging). [oft/CLAUDE.md](oft/CLAUDE.md) covers the
legacy OFT app; [behavior_recorder/PRD.md](behavior_recorder/PRD.md) is the
recorder's product spec.

## What this repo is

Rodent behavioral-analysis desktop software (PyQt5 + YOLO video tracking) for
six paradigms: EPM, OFT, Barnes maze, NOR, TST, FST. The repo holds **multiple
generations of the same software** — knowing which folder to edit is the most
important decision:

| Directory | What it is |
|---|---|
| `behavior_main/` | **Current unified PyQt5 platform** (launcher + 6 paradigm modules). Most work belongs here. |
| `behavior_recorder/` | New standalone "Behavior Recorder & Analyzer" (English UI): Record / Library / Analyze tabs, live analysis while recording, Arduino TTL. Covers EPM/OFT/Barnes/NOR only (TST/FST deliberately out of scope). |
| `epm_analyzer/` | Legacy standalone EPM app. Its `model/` dir is **still referenced by behavior_main** (`modules/epm` hardcodes `DEFAULT_MOUSE_MODEL` → `epm_analyzer/model/mouse.pt`) — never delete. |
| `oft/`, `NOR/`, `barnes_maze/` | Legacy standalone apps. Keep as-is unless asked. |
| `fit.py` (root) | Standalone CLI: fits an EPM cross ROI from a YOLO mask. |

## Running & verification

No test suite, linter, CI, or requirements.txt for the main apps. Deps
(install manually): `PyQt5`, `opencv-python`, `numpy`, `pandas`, `scipy`,
`matplotlib`, `openpyxl`, `ultralytics`; optional `reportlab`, `tensorrt`.
For CUDA, install PyTorch from the cu121 index first
(`oft/requirements-cuda.txt`).

```bash
# Unified app — MUST run from inside behavior_main/ (non-package relative imports)
cd behavior_main && python main.py
cd behavior_main && python _verify_imports.py     # import smoke test, no GUI

# Behavior recorder — fully standalone
cd behavior_recorder && python main.py            # --test-source = synthetic camera
cd behavior_recorder && python _verify_imports.py # then smoke_test.py, integration_test.py

# Windows exe packaging (PyInstaller, yolo conda env, 5–15 min)
cd behavior_main && build_exe.bat
```

Legacy apps run from their own dirs (`python main-gui.py` in oft/,
`python main.py` in epm_analyzer/, `python fit.py` at root).

## Architecture boundaries

- **Unified module pattern** (`behavior_main/modules/<id>/`): every paradigm is
  a package with `models.py` (dataclasses), `roi_manager.py`, `analyzer.py`,
  `worker.py` (QThread doing YOLO tracking), `dialogs.py`, `<id>_widget.py`.
  The launcher lazy-imports `modules.<id>.<id>_widget` and catches
  `ImportError` — a broken module never breaks the launcher.
- **TST/FST diverge from the YOLO contract**: background-subtraction based, no
  model path, workers take per-video ROI data + params dict. FST has no
  `model_path`/TensorRT export at all.
- **Shared infrastructure — reuse, don't reinvent**: `widgets/plot_canvas.py`,
  `widgets/image_label.py`, `widgets/video_player.py`, `modules/runs.py`
  (`split_runs`), `export/excel_export.py`, `export/chart_export.py`,
  `theme.py` (`COLORS`/`STYLESHEET`). TensorRT helpers in
  `widgets/model_utils.py` + `widgets/engine_export.py` are shared by the four
  YOLO modules (EPM/OFT/Barnes/NOR).
- **behavior_recorder is fully standalone**: its `analysis/` engines are
  copies of `behavior_main/modules/`; it must **never import from other
  folders**. It is spec-driven: `analysis/registry.py` `ParadigmSpec` +
  `PARADIGM_REGISTRY` hold every per-paradigm callable; `ui/analyze_tab.py`
  has zero per-paradigm code. Workers expose the uniform 6-signal contract
  (`progress`/`video_finished`/`all_finished`/`log`/`error`/`preview_frame`).
  Bundled models in `models/` are stored/displayed app-relative and resolved
  via `registry.resolve_model_path()` (CWD-independent, portable).

## Gotchas

- **Git**: build artifacts (`build/`, `dist/`, `*.engine`, `*.onnx`, `__pycache__`) are gitignored;
  so are `behavior_recorder/config.json` and `behavior_recorder/library/library.json`
  (user-specific runtime state — they exist on disk but must not be committed). Model weights
  (`.pt`) ARE committed.

- **Units**: distances/speeds are **mm internally**; `BehaviorMetrics.to_dict()`
  divides by 10 for cm/s and 1000 for m. Table/export code repeats these
  conversions — match it when adding metrics.
- **Entry detection** counts a zone entry only after 2+ consecutive frames
  (`zone_history` deque). **Tracking-loss fallback** holds last position for
  up to 30 frames.
- **ROI**: `Zone.contains()` uses point-in-polygon for rotated ROIs, else
  bbox. `ROIManager.get_roi_for_frame()` auto-scales zones to the frame
  resolution; a per-video fitted ROI takes precedence over the auto-scaled
  base ROI.
- **TensorRT engines** are GPU/machine-specific — build where they run; never
  ship `.engine` files between machines.
- **PyInstaller** (`BehaviorPlatform.spec`) is onedir (not onefile), bundles
  the two EPM `.pt` models, excludes `tensorrt`/`tkinter`/other Qt bindings
  (the yolo env has PyQt5 *and* PyQt6; PyInstaller aborts on multiple Qt
  bindings) and `IPython`.

## Code style

- behavior_main & behavior_recorder: 4-space indent, CRLF, **English** UI.
- Legacy `oft/`: **12-space indent inside mixin bodies** and **Chinese UI** —
  do not normalize or "fix".
- Light theme is the default for new UI; source colors from `theme.COLORS`
  rather than hardcoding hex where practical.
