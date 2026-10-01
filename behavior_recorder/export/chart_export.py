import os
from datetime import datetime


def export_charts(output_dir, canvases, chart_opts=None, dpi=300, fmt='pdf'):
    """Export selected charts from PlotCanvas instances.

    Args:
        output_dir: directory to save files
        canvases: dict of {chart_name: PlotCanvas}
        chart_opts: dict of {chart_name: bool} controlling which to export.
                    None means all enabled.
        dpi: resolution for raster formats
        fmt: 'png' or 'pdf'

    Returns:
        list of saved file paths
    """
    if chart_opts is None:
        chart_opts = {name: True for name in canvases}

    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    saved = []

    for name, canvas in canvases.items():
        if not chart_opts.get(name, False):
            continue
        filename = f"{name}_{ts}.{fmt}"
        filepath = os.path.join(output_dir, filename)
        canvas.save(filepath, dpi=dpi)
        saved.append(filepath)

    return saved


def export_chart_single(canvas, filepath, dpi=300):
    """Export a single chart to a specific path."""
    canvas.save(filepath, dpi=dpi)
    return filepath
