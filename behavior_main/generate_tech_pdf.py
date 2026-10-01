#!/usr/bin/env python3
"""Generate technical architecture PDF for the Behavioral Analysis Platform."""
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(OUTPUT_DIR, "Technical_Architecture.pdf")

with PdfPages(PDF_PATH) as pdf:

    # ===== Page 1: Title =====
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis('off')
    ax.text(0.5, 0.75, "Behavioral Analysis Platform", fontsize=30,
            ha='center', va='center', fontweight='bold', color='#1e293b')
    ax.text(0.5, 0.62, "Technical Architecture Document", fontsize=18,
            ha='center', va='center', color='#475569')
    ax.text(0.5, 0.45,
            "Unified PyQt5 Desktop Application\n"
            "EPM  •  OFT  •  Barnes Maze  •  NOR",
            fontsize=14, ha='center', va='center', color='#64748b')
    ax.text(0.5, 0.25,
            "YOLO Object Detection  |  Kalman Filter  |  Perspective Correction\n"
            "Geometric Cross-Fitting  |  Publication-Quality Plotting  |  Batch Export",
            fontsize=11, ha='center', va='center', color='#94a3b8')
    ax.text(0.5, 0.08, "v1.0  |  2026", fontsize=10, ha='center', color='#cbd5e1')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)

    # ===== Page 2: System Architecture =====
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("System Architecture", fontsize=18, fontweight='bold', pad=20)

    boxes = [
        (1, 8.5, 8, 1.0, "#38bdf8", "main.py → QApplication + Fusion Style + Dark Theme Stylesheet"),
        (1, 7.0, 8, 1.0, "#34d399", "launcher.py → QStackedWidget + ModuleCard Grid + Deferred Loading (QTimer)"),
        (0.5, 5.2, 2.0, 1.2, "#fbbf24", "EPM\nWidget"),
        (2.8, 5.2, 2.0, 1.2, "#38bdf8", "OFT\nWidget"),
        (5.1, 5.2, 2.0, 1.2, "#f59e0b", "Barnes\nWidget"),
        (7.4, 5.2, 2.0, 1.2, "#f87171", "NOR\nWidget"),
        (0.5, 3.2, 4.2, 1.2, "#a78bfa", "Shared Widgets\nPlotCanvas | VideoPlayer | NavigationToolbar"),
        (5.2, 3.2, 4.2, 1.2, "#fb923c", "Shared Export\nexcel_export.py | chart_export.py (PDF/300DPI)"),
        (0.5, 1.2, 9.0, 1.2, "#64748b",
         "Per-Module: models.py (dataclass) | analyzer.py (metrics) | worker.py (QThread) | dialogs.py (ROI) | roi_manager.py"),
    ]
    for (x, y, w, h, color, text) in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                              facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=9, fontweight='bold', color=color)

    for x_start in [1.5, 3.8, 6.1, 8.4]:
        ax.annotate('', xy=(x_start, 6.4), xytext=(x_start, 7.0),
                    arrowprops=dict(arrowstyle='->', color='#94a3b8', lw=1.2))
    for x_start in [1.5, 3.8, 6.1, 8.4]:
        ax.annotate('', xy=(x_start if x_start < 5 else x_start, 4.4),
                    xytext=(x_start, 5.2),
                    arrowprops=dict(arrowstyle='->', color='#94a3b8', lw=1.2))

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)

    # ===== Page 3: Analysis Pipeline =====
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("Analysis Pipeline (Per Video)", fontsize=18, fontweight='bold', pad=20)

    steps = [
        (0.5, 8.5, "1. Video Input", "cv2.VideoCapture → frame loop\nTime range filtering | Frame skip (every 5th)"),
        (0.5, 7.0, "2. YOLO Detection", "model(frame, conf, iou) → bounding box / keypoint\nFirst box selection | Confidence threshold"),
        (0.5, 5.5, "3. Tracking & Smoothing", "Kalman Filter (4-state: x,y,vx,vy)\nFirst-detection init | Perspective correction (OFT)"),
        (0.5, 4.0, "4. Zone Classification", "Point-in-polygon / bounding-box hit test\nROI Manager: 5-zone EPM | 4×4 grid OFT | Circle Barnes | Dual-zone NOR"),
        (0.5, 2.5, "5. Metrics Accumulation", "Distance (px × scale_cm_per_pixel)\nSpeed | Resting detection | Center time | Discrimination index"),
        (0.5, 1.0, "6. Output", "PlotCanvas (trajectory/heatmap/speed/timeline)\nExcel (Summary + Trajectory + Statistics) | PDF charts | Trajectory video"),
    ]
    for (x, y, title, desc) in steps:
        rect = FancyBboxPatch((x, y), 9, 1.2, boxstyle="round,pad=0.05",
                              facecolor='#f1f5f9', edgecolor='#334155', linewidth=1)
        ax.add_patch(rect)
        ax.text(x + 0.2, y + 0.85, title, fontsize=11, fontweight='bold',
                va='center', color='#1e293b')
        ax.text(x + 0.2, y + 0.35, desc, fontsize=9, va='center', color='#475569')

    for i in range(len(steps) - 1):
        y_top = steps[i][1]
        y_bot = steps[i+1][1] + 1.2
        ax.annotate('', xy=(5, y_bot), xytext=(5, y_top),
                    arrowprops=dict(arrowstyle='->', color='#38bdf8', lw=2))

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)

    # ===== Page 4: Module Comparison =====
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis('off')
    ax.set_title("Module Technical Comparison", fontsize=18, fontweight='bold', pad=20)

    table_data = [
        ["Feature", "EPM", "OFT", "Barnes", "NOR"],
        ["Detection", "YOLO det (mouse.pt)", "YOLO det (best.pt)", "YOLO det (best.pt)", "YOLO pose (nose)"],
        ["Tracking", "Per-frame + fallback", "Kalman Filter", "Per-frame", "Per-frame keypoint"],
        ["ROI Shape", "5-zone polygon", "4×4 grid + perspective", "Circle (Hough)", "2 circular zones"],
        ["ROI Calibration", "Interactive + Seg fit", "Projection + Hough", "Hough + Manual", "Manual draw"],
        ["Key Metrics", "OE/CE, OT/CT, Dist", "Dist, Center%, Speed", "Dist, Efficiency, Vel", "DI, Preference%"],
        ["Special", "Cross-fit (seg mask)", "Interval + Event seg", "Traj video export", "Zone timeline"],
        ["Heatmap", "Gaussian KDE", "2D hist + Gaussian", "—", "—"],
        ["Export", "Excel + PDF charts", "Excel + PDF + Traj img", "Excel + PDF + Video", "Excel + PDF charts"],
    ]

    table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.8)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor('#334155')
            cell.set_text_props(color='white', fontweight='bold')
        elif col == 0:
            cell.set_facecolor('#f1f5f9')
            cell.set_text_props(fontweight='bold')
        else:
            cell.set_facecolor('white')

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)

    # ===== Page 5: ROI Calibration Algorithms =====
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis('off')
    ax.set_title("ROI Calibration Algorithms", fontsize=18, fontweight='bold', pad=20)

    sections = [
        ("EPM: Geometric Cross-Fitting (cross_fit.py)", [
            "Input: YOLO-seg mask of maze platform",
            "Step 1: clean_mask() → largest connected component + morphological close",
            "Step 2: Iterative tilt estimation via _tilt_residual() (arm-tip angle averaging)",
            "Step 3: _polish_angle() → grid search ±1.5° maximizing cross-IoU",
            "Step 4: _measure() → band detection (Otsu-like) + tip percentile (30%)",
            "Step 5: Symmetric mode → enforce equal arm widths, shared center",
            "Step 6: Inverse affine transform → map fitted ROIs back to original image",
            "Output: 5 Zone objects with polygon vertices (pixel-accurate)",
        ]),
        ("OFT: Projection + Hough (auto_roi.py + arena_calibrator.py)", [
            "Projection: Sobel gradient → axis projection → Gaussian smooth → peak detection",
            "Hough: Canny → HoughLinesP → classify H/V → intersect → 4 corners",
            "Perspective: cv2.getPerspectiveTransform(corners → 650×650 square)",
            "Grid: 4×4 in corrected space → inverse transform to pixel space",
        ]),
        ("Barnes: Hough Circles (roi_manager.py)", [
            "Gaussian blur (7×7) → adaptive Canny (0.66/1.33 × median)",
            "HoughCircles (dp=1.2, param2=30) → largest circle with brightness > 130",
            "Fallback: threshold(160) → morphologyEx → minEnclosingCircle → circularity > 0.5",
            "Scale: disk_diameter_cm / (2 × radius_px)",
        ]),
    ]

    y_pos = 9.0
    for title, items in sections:
        ax.text(0.5, y_pos, title, fontsize=12, fontweight='bold',
                color='#1e293b', transform=ax.transAxes)
        y_pos -= 0.04
        for item in items:
            ax.text(0.08, y_pos, f"• {item}", fontsize=9, color='#475569',
                    transform=ax.transAxes)
            y_pos -= 0.032
        y_pos -= 0.03

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)

    # ===== Page 6: Threading & Data Flow =====
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("Threading Model & Signal/Slot Architecture", fontsize=18, fontweight='bold', pad=20)

    # Main thread box
    rect = FancyBboxPatch((0.5, 6.5), 4, 3, boxstyle="round,pad=0.1",
                          facecolor='#dbeafe', edgecolor='#3b82f6', linewidth=2)
    ax.add_patch(rect)
    ax.text(2.5, 9.2, "Main Thread (GUI)", fontsize=12, fontweight='bold',
            ha='center', color='#1d4ed8')
    ax.text(2.5, 8.5, "QWidget UI\nPlotCanvas rendering\nUser interaction\nExport dialogs",
            fontsize=9, ha='center', va='top', color='#1e40af')

    # Worker thread box
    rect = FancyBboxPatch((5.5, 6.5), 4, 3, boxstyle="round,pad=0.1",
                          facecolor='#dcfce7', edgecolor='#22c55e', linewidth=2)
    ax.add_patch(rect)
    ax.text(7.5, 9.2, "Worker Thread (QThread)", fontsize=12, fontweight='bold',
            ha='center', color='#15803d')
    ax.text(7.5, 8.5, "YOLO inference\nFrame processing\nKalman filter\nMetrics accumulation",
            fontsize=9, ha='center', va='top', color='#166534')

    # Signals
    ax.annotate('progress(int, str)', xy=(5.5, 8.5), xytext=(4.5, 8.5),
                arrowprops=dict(arrowstyle='->', color='#f59e0b', lw=2))
    ax.annotate('preview_frame(ndarray)', xy=(5.5, 7.8), xytext=(4.5, 7.8),
                arrowprops=dict(arrowstyle='->', color='#f59e0b', lw=2))
    ax.annotate('video_finished(result)', xy=(5.5, 7.1), xytext=(4.5, 7.1),
                arrowprops=dict(arrowstyle='->', color='#f59e0b', lw=2))

    # Data flow
    rect = FancyBboxPatch((0.5, 3.5), 9, 2.5, boxstyle="round,pad=0.1",
                          facecolor='#fef3c7', edgecolor='#f59e0b', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(5, 5.7, "Data Flow", fontsize=12, fontweight='bold', ha='center', color='#92400e')
    ax.text(5, 4.8,
            "VideoResult dataclass → all_results dict → batch_table (QTableWidget)\n"
            "cellClicked signal → _on_batch_row_clicked → _show_result → redraw all tabs\n"
            "Export: result.frame_data → pandas DataFrame → openpyxl / matplotlib PDF",
            fontsize=9, ha='center', va='center', color='#78350f')

    # Pause/Stop
    rect = FancyBboxPatch((0.5, 1.0), 9, 2.0, boxstyle="round,pad=0.1",
                          facecolor='#fee2e2', edgecolor='#ef4444', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(5, 2.7, "Control Flow", fontsize=12, fontweight='bold', ha='center', color='#991b1b')
    ax.text(5, 1.8,
            "Pause: worker._is_paused=True → msleep(50) loop in frame processing\n"
            "Stop: worker._is_running=False → break frame loop → all_finished signal\n"
            "closeEvent / go_back: stop() + wait(3000) before navigation",
            fontsize=9, ha='center', va='center', color='#7f1d1d')

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)

    # ===== Page 7: File Structure =====
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis('off')
    ax.set_title("Project File Structure", fontsize=18, fontweight='bold', pad=20)

    tree = """behavior_main/
├── main.py                    # Entry point: QApplication + Fusion + Stylesheet
├── launcher.py                # Card-based module selector (QStackedWidget)
├── theme.py                   # Dark slate color palette + global QSS
├── widgets/
│   ├── plot_canvas.py         # White-bg matplotlib canvas + draw_trajectory/heatmap/speed/timeline
│   └── video_player.py        # OpenCV video display widget
├── export/
│   ├── excel_export.py        # export_excel() / export_batch_excel() / default_filename()
│   └── chart_export.py        # export_charts() → PDF @ 300 DPI
└── modules/
    ├── epm/
    │   ├── epm_widget.py      # Main EPM widget (full analysis UI)
    │   ├── models.py          # Zone, TrackingFrame, BehaviorMetrics, VideoResult
    │   ├── roi_manager.py     # 5-zone ROI: create/rotate/transform/scale/draw
    │   ├── analyzer.py        # Zone classification + speed/distance calculation
    │   ├── worker.py          # QThread: YOLO + ROI filter + tracking-loss fallback
    │   ├── dialogs.py         # Interactive ROI calibration (zoom/rotate/move/auto-detect/seg-fit)
    │   └── cross_fit.py       # Geometric cross-fitting from segmentation mask
    ├── oft/
    │   ├── oft_widget.py      # Main OFT widget (speed config, heatmap config, event seg)
    │   ├── models.py          # OFTFrameData, OFTMetrics, IntervalRow, OFTVideoResult
    │   ├── roi_manager.py     # 4×4 grid + perspective correction + center zone
    │   ├── arena_calibrator.py # Hough line detection + perspective transform
    │   ├── auto_roi.py        # Gradient projection arena detection
    │   ├── analyzer.py        # Kalman filter + resting detection + interval analysis
    │   ├── heatmap.py         # 2D histogram + Gaussian smoothing heatmap
    │   ├── worker.py          # QThread: YOLO + Kalman + perspective + metrics
    │   └── dialogs.py         # ROI calibration (projection/Hough/manual)
    ├── barnes/
    │   ├── barnes_widget.py   # Main Barnes widget (traj video/image export, batch)
    │   ├── models.py          # BarnesFrameData, BarnesMetrics, BarnesVideoResult
    │   ├── roi_manager.py     # Circular arena: Hough auto-detect + crop + scale
    │   ├── analyzer.py        # Distance/velocity/path efficiency calculation
    │   ├── worker.py          # QThread: YOLO + circular mask + metrics
    │   └── dialogs.py         # Circle ROI calibration (manual + auto-detect)
    └── nor/
        ├── nor_widget.py      # Main NOR widget (zone timeline, discrimination index)
        ├── models.py          # NORFrameData, NORMATrics, NORVideoResult
        ├── roi_manager.py     # Dual circular zones (novel + familiar)
        ├── analyzer.py        # Zone occupancy + discrimination index + entries
        ├── worker.py          # QThread: YOLO pose (nose keypoint) + zone tracking
        └── dialogs.py         # Zone calibration (draw novel + familiar circles)"""

    ax.text(0.05, 0.95, tree, fontsize=7.5, fontfamily='monospace',
            va='top', transform=ax.transAxes, color='#1e293b')

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)

print(f"PDF generated: {PDF_PATH}")
