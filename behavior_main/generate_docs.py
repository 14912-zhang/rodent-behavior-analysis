#!/usr/bin/env python3
"""Capture screenshots of each GUI module and generate an introduction PDF."""
import os
import sys

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap

app = QApplication(sys.argv)
app.setStyle('Fusion')

from theme import STYLESHEET
app.setStyleSheet(STYLESHEET)

from launcher import LauncherWindow

window = LauncherWindow()
window.setGeometry(50, 50, 1400, 900)
window.show()

screenshots_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
os.makedirs(screenshots_dir, exist_ok=True)

# Screenshot 1: Launcher
app.processEvents()
pixmap = window.grab()
pixmap.save(os.path.join(screenshots_dir, "01_launcher.png"))
print("Captured: 01_launcher.png")

# Screenshot each module
modules = ['epm', 'oft', 'barnes', 'nor']
module_names = {
    'epm': '02_epm.png',
    'oft': '03_oft.png',
    'barnes': '04_barnes.png',
    'nor': '05_nor.png',
}

for mid in modules:
    widget = window._create_module_widget(mid)
    if widget:
        window._module_widgets[mid] = widget
        window._stack.addWidget(widget)
        window._stack.setCurrentWidget(widget)
        app.processEvents()
        pixmap = window.grab()
        pixmap.save(os.path.join(screenshots_dir, module_names[mid]))
        print(f"Captured: {module_names[mid]}")
        window.go_home()
        app.processEvents()
    else:
        print(f"Failed to create module: {mid}")

print(f"\nAll screenshots saved to: {screenshots_dir}")

# Generate PDF
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.enums import TA_CENTER

    pdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Behavioral_Analysis_Platform_Intro.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    title_style = styles['Title']
    heading_style = styles['Heading2']
    body_style = styles['BodyText']

    story.append(Paragraph("Behavioral Analysis Platform", title_style))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(
        "A unified PyQt5 desktop application integrating four rodent behavioral "
        "analysis modules: Elevated Plus Maze (EPM), Open Field Test (OFT), "
        "Barnes Maze, and Novel Object Recognition (NOR). Built with YOLO-based "
        "object detection, Kalman filtering, and publication-quality plotting.",
        body_style))
    story.append(Spacer(1, 1 * cm))

    descriptions = [
        ("Launcher", "01_launcher.png",
         "Card-based module selection interface with dark theme. "
         "Click any card to enter the corresponding analysis module."),
        ("Elevated Plus Maze (EPM)", "02_epm.png",
         "5-zone ROI calibration (center + 2 open arms + 2 closed arms). "
         "Metrics: open/closed entries, time, distance, speed. "
         "Features: interactive ROI dialog with zoom/rotate/move, "
         "auto-detect via YOLO, geometric cross-fitting via segmentation."),
        ("Open Field Test (OFT)", "03_oft.png",
         "4x4 grid arena with center zone. Kalman-filtered tracking with "
         "perspective correction. Metrics: total distance, center time/distance "
         "ratio, speed distribution, resting detection. "
         "Features: configurable heatmap (colormap/sigma), interval analysis, "
         "event segmentation support."),
        ("Barnes Maze", "04_barnes.png",
         "Circular arena with Hough-circle auto-detection. "
         "Metrics: total distance, straight-line distance, path efficiency, "
         "average/max velocity, activity area. "
         "Features: trajectory video export, white-background trajectory PDF, "
         "scale bar, batch export with configurable options."),
        ("Novel Object Recognition (NOR)", "05_nor.png",
         "YOLO pose model (nose keypoint detection) with dual object zones. "
         "Metrics: discrimination index, preference ratio, novel/familiar "
         "exploration time, zone entries. "
         "Features: zone timeline visualization, color-coded trajectory."),
    ]

    for title, img_file, desc in descriptions:
        story.append(Paragraph(title, heading_style))
        story.append(Spacer(1, 0.3 * cm))
        img_path = os.path.join(screenshots_dir, img_file)
        if os.path.isfile(img_path):
            img = Image(img_path, width=16 * cm, height=10 * cm)
            story.append(img)
        story.append(Spacer(1, 0.3 * cm))
        story.append(Paragraph(desc, body_style))
        story.append(Spacer(1, 0.8 * cm))

    doc.build(story)
    print(f"\nPDF generated: {pdf_path}")

except ImportError:
    print("\nreportlab not installed. Generating PDF with matplotlib instead...")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    pdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Behavioral_Analysis_Platform_Intro.pdf")
    with PdfPages(pdf_path) as pdf:
        # Title page
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis('off')
        ax.text(0.5, 0.7, "Behavioral Analysis Platform", fontsize=28,
                ha='center', va='center', fontweight='bold')
        ax.text(0.5, 0.5, "Unified PyQt5 Desktop Application", fontsize=16,
                ha='center', va='center', color='gray')
        ax.text(0.5, 0.35,
                "EPM  |  OFT  |  Barnes Maze  |  NOR\n\n"
                "YOLO Detection + Kalman Filter + Publication Plots",
                fontsize=12, ha='center', va='center')
        pdf.savefig(fig)
        plt.close(fig)

        # Module pages
        descriptions = [
            ("Launcher", "01_launcher.png", "Card-based module selection with dark theme"),
            ("Elevated Plus Maze (EPM)", "02_epm.png",
             "5-zone ROI | Open/Closed entries | Time | Distance | Speed"),
            ("Open Field Test (OFT)", "03_oft.png",
             "4x4 Grid | Kalman Filter | Center ratio | Speed distribution | Heatmap"),
            ("Barnes Maze", "04_barnes.png",
             "Circular arena | Path efficiency | Velocity | Trajectory export"),
            ("Novel Object Recognition (NOR)", "05_nor.png",
             "Nose keypoint | Discrimination index | Zone timeline"),
        ]
        for title, img_file, desc in descriptions:
            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            ax.axis('off')
            ax.set_title(title, fontsize=18, fontweight='bold', pad=20)
            img_path = os.path.join(screenshots_dir, img_file)
            if os.path.isfile(img_path):
                img = plt.imread(img_path)
                ax.imshow(img, aspect='auto')
            ax.set_xlabel(desc, fontsize=11, color='gray')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

    print(f"\nPDF generated: {pdf_path}")

print("\nDone!")
