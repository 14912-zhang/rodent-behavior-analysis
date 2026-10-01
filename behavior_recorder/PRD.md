# Behavior Recorder & Analyzer — Product Requirements Document (PRD)

| Field | Value |
|---|---|
| Document | PRD |
| Product | Behavior Recorder & Analyzer |
| Version | 1.0 (Draft) |
| Status | Draft |
| Date | 2026-08-11 |
| Language | English |

---

## 1. Product Overview

**One-sentence summary:** A standalone Windows desktop application for rodent behavioral-research labs that records experimental sessions from a single USB/webcam with live preview **and runs the behavioral analysis live while recording** (EPM, OFT, Barnes, NOR) — a live overlay and real-time metrics on screen, with results ready the moment recording stops — that also manages the recordings in a local library and can analyze pre-existing videos offline, exporting results to Excel and chart files.

### 1.1 Goals

1. **Reliable recording** — provide a single, dependable video-capture tool so experiments can be recorded without a third-party camera application.
2. **Real-time analysis** — analyze each captured frame as it is recorded (YOLO tracking → zone classification → metrics), so the researcher sees the tracking overlay and live metrics during the session and has the results immediately when it ends — no post-hoc re-analysis.
3. **Organized library** — keep recorded sessions organized with automatic timestamped naming, paradigm tagging, and searchable/filterable listings.
4. **Record → Analyze in one workflow** — run the lab's proven analysis engines inside the same tool, so a recorded session can be analyzed immediately with no file copying between applications.
5. **Fully standalone** — the application is self-contained in its own folder and has no code dependency on any other folder in the repository.

### 1.2 Non-goals

- Not a video editor.
- Not a live-streaming or multi-camera tool.
- Not a YOLO model trainer.

---

## 2. Background & Problem Statement

The lab currently records behavioral experiments with external camera software and analyzes the videos in a separate desktop application (`behavior_main`, which covers six paradigms). This split requires:

- a third-party recording app (installation, configuration, inconsistent file naming),
- manual organization of recordings, and
- copying files between the recording and analysis tools.

Recording capability does not exist anywhere in the current codebase — every video-handling path opens an existing file; none can capture from a camera. This product closes that gap by adding recording and library management, and by re-hosting the analysis engines for the four YOLO-based paradigms (EPM, OFT, Barnes, NOR) inside the same application. It is deliberately **standalone**: proven analysis code is copied into this product rather than imported from another folder, so the product can be maintained, moved, or versioned independently.

---

## 3. Target Users & Use Cases

**Target users:** Lab technicians running rodent behavioral experiments; researchers; graduate students. They are experts in lab protocols but not in software.

### Use cases

| ID | Use case | Description |
|---|---|---|
| UC-1 | Record a behavioral session | User records a session from the lab webcam with live preview; the video is saved to disk with a timestamped name and registered in the library. |
| UC-2 | Analyze a just-recorded session | Immediately after recording, the user sends the new video to the Analyze tab, picks a paradigm, calibrates the ROI, runs analysis, and views/export results. |
| UC-3 | Analyze pre-existing videos | User imports existing `.mp4/.avi/.mkv/.mov` files from disk and analyzes them under any supported paradigm. |
| UC-4 | Curate the library | User filters recordings by paradigm, tags/retags them, deletes them (with confirmation), and opens the containing folder. |

---

## 4. Scope

### 4.1 In scope — V1.0 (MVP)

- Recording from a **single USB/webcam** with live preview.
- Recording configuration: resolution, FPS, output folder, timestamped auto-naming.
- **Real-time (live) analysis while recording**: the selected paradigm (EPM/OFT/Barnes/NOR) runs on each captured frame — live overlay (zones + trail + current position) on the preview, real-time metrics readout, and the session's full results (trajectory / heatmap / data table + export) ready the moment recording stops, without re-analysis.
- Video library with paradigm tagging, filtering, deletion, and import of external videos.
- Behavioral analysis for **four paradigms: EPM, OFT, Barnes, NOR** (all YOLO-based) — both live (during recording) and offline (on recorded/pre-existing videos).
- ROI calibration per paradigm; per-session ROI persistence.
- Results display (progress, log, preview, trajectory, heatmap, data table).
- Excel export and chart (PDF/PNG) export.

### 4.2 In scope — V1.1 (future)

- PDF report generation.
- Session notes / CSV export.
- Per-video paradigm-specific extra parameters surfaced in the UI.

### 4.3 Out of scope

- **TST and FST paradigms are out of scope for this product.** They will not be shown as selectable options.
- Multi-camera recording, IP/RTSP cameras, screen capture.
- Live streaming / network sharing.
- Cloud sync.
- Video editing (trim/crop/annotate).
- YOLO model training.
- Batch CLI mode.
- Mobile/tablet versions.

---

## 5. User Workflows

### WF-1 Record a session with live analysis

1. Open the **Record** tab.
2. Select a camera from the enumerated device list (or click **Refresh**).
3. Select resolution and FPS (presets or **Native**).
4. Choose the output folder (remembered between sessions).
5. Choose the paradigm (**EPM / OFT / Barnes / NOR**, or **None (record only)**) — this also becomes the filename/library tag.
6. With a paradigm chosen: pick the YOLO model, set confidence / detection stride, and click **Calibrate ROI…** (drawn on a live camera frame; saved per session).
7. Click **Start Recording** → the model loads, then recording begins; the preview shows the **live analysis overlay** (zones, trail, current position) and a **live metrics readout** updates in real time.
8. Optionally click **Pause** / **Resume** (analysis pauses too).
9. Click **Stop** → the video is saved as `TAG_YYYYMMDD_HHMMSS.mp4`, registered in the library, and the session's results (Trajectory / Heatmap / Data + Export Excel / Charts) are immediately available in the same tab.
10. With **None (record only)** selected, recording proceeds without analysis and afterwards the user is asked **"Analyze this session now?"** → Yes jumps to the Analyze tab with the video pre-loaded.

### WF-2 Analyze recorded videos

1. Open the **Library** tab (or the Analyze tab directly).
2. Select one or more videos (optionally filter by paradigm).
3. Click **Analyze Selected** (or use **Add Videos…** in the Analyze tab).
4. In the **Analyze** tab, choose the paradigm.
5. Click **Calibrate ROI…** and draw/position the zones on the first video frame.
6. Set analysis parameters (confidence, time range if needed).
7. Click **Start Analysis** → progress bar, live preview, log.
8. When finished, view the **Trajectory**, **Heatmap**, and **Data** tabs.
9. Click **Export Excel** / **Export Charts** to save results.

### WF-3 Analyze pre-existing videos

1. Open the **Analyze** tab.
2. Click **Add Videos…** / **Add Folder…** and select files.
3. Continue from step 4 of WF-2.

### WF-4 Library maintenance

1. Open the **Library** tab.
2. Filter by paradigm, sort/read the table.
3. **Add Existing Video…** to register an external video.
4. Select a row → **Delete** (confirmation dialog; file + index entry removed) or **Open Folder**.
5. Select row(s) → **Analyze Selected**.

---

## 6. Functional Requirements

Each requirement carries a version flag: **V1.0** (MVP) or **V1.1** (future).

### 6.1 Recording

| ID | Requirement | Version | Acceptance criteria |
|---|---|---|---|
| FR-1 | **Camera enumeration.** List available cameras by probing device indices; provide a Refresh action. | V1.0 | On startup and after Refresh, the camera dropdown lists detected devices (or shows "No camera found"). Unplug/replug is reflected after Refresh. |
| FR-2 | **Live preview.** Show the camera feed in a fitted preview area in real time. | V1.0 | Preview updates while the camera is open; the preview does not freeze the UI. |
| FR-3 | **Recording configuration.** Choose device, resolution (640×480 / 1280×720 / 1920×1080 / Native), FPS (15/24/25/30/60 / Native), and output folder. | V1.0 | Selections are applied to the opened capture; output folder is persisted. |
| FR-4 | **Record / Stop / Pause / Resume.** Start writes frames to an MP4 file; Stop finalizes it; Pause/Resume suspends/resumes writing without closing the camera. | V1.0 | A complete MP4 is produced on Stop and plays back at the chosen resolution/FPS. |
| FR-5 | **Automatic filename.** `TAG_YYYYMMDD_HHMMSS.mp4` where TAG is the paradigm tag (default `REC`) uppercased. | V1.0 | Each recording gets a unique timestamped filename; collisions resolved. |
| FR-6 | **Output folder.** Default `%USERPROFILE%\Documents\BehaviorRecordings`; configurable; remembered. | V1.0 | Folder persists across launches in `config.json`. |
| FR-7 | **Disk-space warning & limits.** Warn when free space drops below 500 MB; stop cleanly if the disk fills mid-recording. | V1.0 | A one-time warning appears; on disk-full the recording stops, a partial file is preserved and marked `partial` in the library. |
| FR-7h | **Pre-recording live preview.** Show the camera feed before recording starts (framing / ROI alignment), without writing; recording takes over the camera when it begins. | V1.0 | Preview button streams the camera (or synthetic source) to the preview label before Start; preview stops cleanly when recording starts or is toggled off. |
| FR-7i | **Timed auto-stop.** Optionally stop the recording automatically after a set duration (mm:ss). | V1.0 | With auto-stop enabled, the recording finalizes on its own at the set time (status bar shows a countdown); manual Stop / errors cancel the timer. |

### 6.1b Real-time analysis during recording

| ID | Requirement | Version | Acceptance criteria |
|---|---|---|---|
| FR-7a | **Live analysis per frame.** While recording, run the selected paradigm's YOLO detection + zone classification on captured frames (detection stride configurable). | V1.0 | Frames are written to the video AND fed to the analyzer; a `session_finished` result is produced at stop. |
| FR-7b | **Live overlay preview.** The preview shows the analysis overlay (ROI zones, current position, recent trail), not just the raw camera feed. | V1.0 | During recording the preview updates with the overlay at ≥ the preview throttle rate. |
| FR-7c | **Real-time metrics readout.** A live panel shows the paradigm's metrics snapshot, refreshed periodically during recording. | V1.0 | Metrics label updates while recording (e.g. entries, time-in-zone, distance, speed). |
| FR-7d | **Results ready at stop.** When recording stops, trajectory / heatmap / data table are populated from the live session and Excel/chart export is available — no re-analysis. | V1.0 | After Stop, results tabs render and export produces a Summary sheet. |
| FR-7e | **Model pre-load & cache.** The YOLO model loads before recording starts and is cached across consecutive recordings. | V1.0 | First Start shows a brief "Loading model…"; subsequent Starts reuse the loaded model. |
| FR-7f | **Record-only mode.** With paradigm **None**, recording runs without analysis and afterwards offers the offline Analyze tab. | V1.0 | Record-only sessions register in the library and trigger the "Analyze this session now?" prompt. |
| FR-7g | **Partial live session.** Camera unplugged or recording stopped early still yields a partial result from the frames analyzed so far. | V1.0 | Stop mid-session (or on error) produces a result with `status="partial"` and a trajectory of the analyzed frames. |

### 6.2 Library

| ID | Requirement | Version | Acceptance criteria |
|---|---|---|---|
| FR-8 | **Library listing.** List recordings with name, date, duration, size, paradigm tag, status. | V1.0 | Table populates from `library.json`; new recordings appear immediately. |
| FR-9 | **Filter by paradigm.** Filter the table by tag (All / EPM / OFT / Barnes / NOR / Untagged). | V1.0 | Filtering shows only matching rows. |
| FR-10 | **Tag / retag.** Set or change the paradigm tag of a recording. | V1.0 | Tag change persists to the index and is reflected in the table. |
| FR-11 | **Delete.** Remove a recording (confirmation required); delete the file and the index entry. | V1.0 | File removed from disk; row disappears after confirm. |
| FR-12 | **Add external video.** Register an existing video file, probing its properties. | V1.0 | File appears in the library with metadata. |
| FR-13 | **Missing-file detection.** Mark library entries whose file no longer exists as `missing`. | V1.0 | On library open/resync, entries with absent files are flagged. |

### 6.3 Analysis (EPM / OFT / Barnes / NOR)

| ID | Requirement | Version | Acceptance criteria |
|---|---|---|---|
| FR-14 | **Paradigm selection.** Choose the analysis paradigm from EPM / OFT / Barnes / NOR. | V1.0 | Only the four supported paradigms are selectable. |
| FR-15 | **Video selection.** Seed videos from Library/Record, or add files/folders directly. | V1.0 | Video list accepts multiple paths; duplicates avoided. |
| FR-16 | **Model selection.** Choose a YOLO model file; a default model is auto-filled when present. | V1.0 | Model path shown; analysis blocked without a valid model. |
| FR-17 | **ROI calibration.** Per-paradigm calibration dialog on a frame from the first video; save/load per session. | V1.0 | Calibration produces a calibrated ROI; a saved `<video>.roi.json` is reused on re-analysis. |
| FR-18 | **Parameters.** Confidence and optional time range (start/end seconds), preview interval. | V1.0 | Values passed to the analysis engine; time range applied correctly. |
| FR-19 | **Analysis execution.** Background (non-blocking) analysis with progress, log, and live preview; pause/stop supported. | V1.0 | UI remains responsive; progress reaches 100%; results are populated. |
| FR-20 | **Results display.** Per-video results: trajectory, heatmap, data table; batch summary. | V1.0 | Tabs render data for each analyzed video; batch table aggregates all. |
| FR-21 | **Excel export.** Summary sheet (one row per video) + statistics + per-video trajectory sheets. | V1.0 | `.xlsx` opens with the expected sheets. |
| FR-22 | **Chart export.** Trajectory/heatmap charts saved as PDF or PNG. | V1.0 | Files saved to the chosen output folder. |
| FR-23 | **PDF report.** Combined per-video report. | V1.1 | — |

### 6.4 Error handling

| ID | Condition | Behavior |
|---|---|---|
| EH-1 | Camera in use by another app | Enumeration skips it or preview shows an error message with guidance. |
| EH-2 | Camera unplugged mid-recording | Recording stops cleanly; partial file preserved and marked `partial`. |
| EH-3 | Disk full mid-recording | Recording stops cleanly; partial file preserved and marked `partial`; error shown. |
| EH-4 | Video file missing before analysis | File skipped with a log line; analysis continues with remaining videos. |
| EH-5 | Model file missing | Analysis blocked; clear message. |
| EH-6 | Low disk space during recording | One-time warning; recording continues until the hard limit. |

---

## 7. Non-Functional Requirements

| ID | Requirement |
|---|---|
| NFR-1 | **Performance.** Live preview ≥ 15 fps; recording writes every captured frame without drops; GUI stays responsive throughout (capture + write run on a background thread). |
| NFR-2 | **Reliability.** The video writer is always finalized (released) on stop, error, or window close; partial files are never left un-flushed. |
| NFR-3 | **Usability.** Single-window with three tabs (Record / Library / Analyze); status bar; English UI; consistent with the light theme of the existing analysis platform. |
| NFR-4 | **Compatibility.** Windows 11; DirectShow/MSMF webcams; 64-bit Python 3.10+; OpenCV `mp4v` codec (no extra codec installs). |
| NFR-5 | **Maintainability.** Fully standalone folder; no cross-folder imports; a headless import smoke test ships with the product. |

---

## 8. Tech Stack & Dependencies

| Component | Choice |
|---|---|
| GUI | PyQt5 |
| Capture / video I/O | OpenCV (`opencv-python`) |
| Data | numpy, pandas |
| Charts | matplotlib |
| Excel export | openpyxl (via pandas) |
| Object detection (analysis) | ultralytics (YOLO) |
| Model format | `.pt` (PyTorch), optionally `.engine` (TensorRT) |

Installation (manual, matching the existing platform):

```
pip install PyQt5 opencv-python numpy pandas scipy matplotlib openpyxl ultralytics
```

No build step, no test suite, no linting — consistent with the rest of the repository.

---

## 9. Data Model

### 9.1 Library index — `library.json`

A JSON array of recording entries:

```json
[
  {
    "id": "<uuid4 hex>",
    "path": "C:/Users/<name>/Documents/BehaviorRecordings/EPM_20260811_153045.mp4",
    "filename": "EPM_20260811_153045.mp4",
    "created_at": "2026-08-11T15:30:45",
    "duration_sec": 600.0,
    "fps": 30.0,
    "width": 1280,
    "height": 720,
    "size_bytes": 125829120,
    "paradigm": "epm",
    "status": "ok"
  }
]
```

`paradigm`: `null` (untagged) or `epm | oft | barnes | nor`. `status`: `ok | partial | missing`.

### 9.2 Config — `config.json`

Persisted user preferences: output directory, last-used camera index, last-used resolution/FPS, last-used model path.

### 9.3 Per-session ROI

Persisted next to the video as `<video>.roi.json` (paradigm-specific zone/calibration data) so re-analysis does not require recalibration.

### 9.4 Result artifacts

Exported on demand: `<prefix>_YYYYMMDD_HHMMSS.xlsx` and chart files (PDF/PNG) in the user-chosen export folder.

---

## 10. Error Handling & Edge Cases

See §6.4 table. Additional edge cases: empty video list (Start disabled), no camera present (Record tab shows guidance and offers test mode), analysis interrupted by closing the window (thread stopped and awaited).

---

## 11. Roadmap

| Version | Content |
|---|---|
| **V1.0 (MVP)** | Recording (single USB/webcam), library, EPM/OFT/Barnes/NOR analysis, Excel + chart export. |
| **V1.1** | PDF report, session notes / CSV export, per-paradigm extra parameters in the UI. |
| **V1.2 (consider)** | Multi-camera, RTSP, screen capture (revisit out-of-scope list). |

---

## 12. Glossary

- **EPM** — Elevated Plus Maze.
- **OFT** — Open Field Test.
- **Barnes** — Barnes Maze.
- **NOR** — Novel Object Recognition.
- **ROI** — Region Of Interest (arena/zones used for classification).
- **fourcc** — Four-character code identifying the video codec (e.g. `mp4v`).
- **YOLO** — You Only Look Once object-detection model used for tracking.
- **Calibration** — Drawing/positioning the ROI zones on a video frame so analysis can classify behavior.
