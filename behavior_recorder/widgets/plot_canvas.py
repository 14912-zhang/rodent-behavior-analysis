import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Polygon as MplPolygon, Circle
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt


class PlotCanvas(FigureCanvas):
    """White-background matplotlib canvas following OFT publication style."""

    def __init__(self, parent=None, width=6, height=5, dpi=100):
        self._fig = Figure(figsize=(width, height), dpi=dpi, facecolor='white',
                           constrained_layout=True)
        super().__init__(self._fig)
        self.setParent(parent)

    @property
    def fig(self):
        return self._fig

    def clear(self):
        self._fig.clear()

    def save(self, path, dpi=300):
        self._fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')


def draw_trajectory(canvas, positions, arena_bounds=None, zones=None,
                    time_coloring=False, cmap='plasma', title='Trajectory',
                    line_color='#e53e3e'):
    """Draw trajectory plot in OFT style: white bg, red line, start/end markers.

    Args:
        canvas: PlotCanvas instance
        positions: list of (x, y) or Nx2 array
        arena_bounds: (x, y, w, h) or None
        zones: list of dicts with 'polygon' or 'x1','y1','x2','y2' and 'color'
        time_coloring: if True, color trajectory by time index
        cmap: colormap for time coloring
        title: plot title
        line_color: solid line color when ``time_coloring`` is False
    """
    canvas.clear()
    ax = canvas.fig.add_subplot(111)
    ax.set_facecolor('white')
    canvas.fig.patch.set_facecolor('white')

    if not positions or len(positions) < 2:
        ax.text(0.5, 0.5, 'No Data', transform=ax.transAxes,
                ha='center', va='center', fontsize=14, color='gray')
        ax.axis('off')
        canvas.draw()
        return

    pts = np.array(positions, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]

    if zones:
        for zone in zones:
            if zone.get('polygon') and len(zone['polygon']) >= 3:
                poly = MplPolygon(zone['polygon'], closed=True,
                                  facecolor=zone.get('color', '#cccccc'),
                                  edgecolor='black', linewidth=1.0, alpha=0.2)
                ax.add_patch(poly)
            elif all(k in zone for k in ('x1', 'y1', 'x2', 'y2')):
                rect = Rectangle((zone['x1'], zone['y1']),
                                 zone['x2'] - zone['x1'], zone['y2'] - zone['y1'],
                                 facecolor=zone.get('color', '#cccccc'),
                                 edgecolor='black', linewidth=1.0, alpha=0.2)
                ax.add_patch(rect)

    if arena_bounds:
        ax.add_patch(Rectangle(
            (arena_bounds[0], arena_bounds[1]), arena_bounds[2], arena_bounds[3],
            fill=False, edgecolor='black', linewidth=1.5))

    if time_coloring and len(x) >= 2:
        points_arr = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points_arr[:-1], points_arr[1:]], axis=1)
        norm = plt.Normalize(0, max(len(segments) - 1, 1))
        lc = LineCollection(segments, cmap=cmap, norm=norm, alpha=0.8, linewidth=1.5)
        lc.set_array(np.arange(len(segments)))
        ax.add_collection(lc)
        cbar = canvas.fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Time (frames)', fontsize=9)
    else:
        ax.plot(x, y, color=line_color, linewidth=1.2)

    ax.scatter(x[0], y[0], s=40, c='green', zorder=5, edgecolors='black', linewidth=0.5)
    ax.text(x[0] + 5, y[0], 'Start', color='green', fontsize=9, va='center')
    ax.scatter(x[-1], y[-1], s=40, c='blue', zorder=5, edgecolors='black', linewidth=0.5)
    ax.text(x[-1] + 5, y[-1], 'End', color='blue', fontsize=9, va='center')

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    if zones:
        for zone in zones:
            if zone.get('polygon') and len(zone['polygon']) >= 3:
                poly_pts = np.array(zone['polygon'])
                x_min = min(x_min, poly_pts[:, 0].min())
                x_max = max(x_max, poly_pts[:, 0].max())
                y_min = min(y_min, poly_pts[:, 1].min())
                y_max = max(y_max, poly_pts[:, 1].max())
            elif all(k in zone for k in ('x1', 'y1', 'x2', 'y2')):
                x_min = min(x_min, zone['x1'])
                x_max = max(x_max, zone['x2'])
                y_min = min(y_min, zone['y1'])
                y_max = max(y_max, zone['y2'])
    margin = 20
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.invert_yaxis()
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.axis('off')
    canvas.draw()


def draw_heatmap(canvas, positions, arena_size=None, arena_bounds=None,
                 zones=None, colormap='viridis', sigma=5, title='Heatmap',
                 mask_to_zones=False):
    """Draw spatial density heatmap in OFT style.

    Args:
        mask_to_zones: if True, clip the heatmap so only cells inside any zone
            (rectangle / polygon / circle) are colored; outside renders white.
            Used by EPM (cross) and Barnes (circular arena).
    """
    from scipy.ndimage import gaussian_filter
    from matplotlib.path import Path as MplPath

    if zones is None:
        zones = []
    canvas.clear()
    ax = canvas.fig.add_subplot(111)
    ax.set_facecolor('white')
    canvas.fig.patch.set_facecolor('white')

    if not positions or len(positions) < 10:
        ax.text(0.5, 0.5, 'Insufficient Data', transform=ax.transAxes,
                ha='center', va='center', fontsize=14, color='gray')
        ax.axis('off')
        canvas.draw()
        return

    pts = np.array(positions, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]

    if arena_size:
        x_min, x_max = 0, arena_size
        y_min, y_max = 0, arena_size
    elif arena_bounds:
        x_min = arena_bounds[0]
        y_min = arena_bounds[1]
        x_max = arena_bounds[0] + arena_bounds[2]
        y_max = arena_bounds[1] + arena_bounds[3]
    else:
        x_min, x_max = x.min() - 20, x.max() + 20
        y_min, y_max = y.min() - 20, y.max() + 20
        for zone in zones:
            if zone.get('circle'):
                cx, cy, r = zone['circle']
                x_min, y_min = min(x_min, cx - r), min(y_min, cy - r)
                x_max, y_max = max(x_max, cx + r), max(y_max, cy + r)
            elif zone.get('polygon') and len(zone['polygon']) >= 3:
                poly_pts = np.array(zone['polygon'])
                x_min = min(x_min, poly_pts[:, 0].min())
                x_max = max(x_max, poly_pts[:, 0].max())
                y_min = min(y_min, poly_pts[:, 1].min())
                y_max = max(y_max, poly_pts[:, 1].max())
            elif all(k in zone for k in ('x1', 'y1', 'x2', 'y2')):
                x_min = min(x_min, zone['x1'])
                x_max = max(x_max, zone['x2'])
                y_min = min(y_min, zone['y1'])
                y_max = max(y_max, zone['y2'])

    bins = max(20, min(200, int(max(x_max - x_min, y_max - y_min) // 4)))
    hist, xedges, yedges = np.histogram2d(
        x, y, bins=bins, range=[[x_min, x_max], [y_min, y_max]])

    if sigma > 0:
        hist = gaussian_filter(hist, sigma=sigma / (max(x_max - x_min, 1) / bins))

    hist_disp = hist.T
    if mask_to_zones and zones:
        # Test each histogram cell's bounding box against the zone shapes, so
        # that cells partially overlapping a zone are included even if their
        # centre point (or sub-cell centres) fall just outside.  This prevents
        # unfilled gaps along zone boundaries (e.g. EPM cross-arm edges).
        x_left = xedges[:-1]  # shape (bins,)
        x_right = xedges[1:]
        y_bottom = yedges[:-1]
        y_top = yedges[1:]
        inside = np.zeros((bins, bins), dtype=bool)  # inside[i, j] = cell (x_j, y_i)
        for zone in zones:
            if zone.get('circle'):
                cx, cy, r = zone['circle']
                closest_x = np.clip(cx, x_left[None, :], x_right[None, :])
                closest_y = np.clip(cy, y_bottom[:, None], y_top[:, None])
                inside |= (closest_x - cx) ** 2 + (closest_y - cy) ** 2 <= r ** 2
            elif zone.get('polygon') and len(zone['polygon']) >= 3:
                # Conservative: test cell bounding box against polygon bbox.
                # A corner test would be more precise but the bbox overlap
                # guarantees no gaps at the cost of a few extra pixels outside.
                poly_pts = np.array(zone['polygon'])
                zx_min, zx_max = poly_pts[:, 0].min(), poly_pts[:, 0].max()
                zy_min, zy_max = poly_pts[:, 1].min(), poly_pts[:, 1].max()
                inside |= ((x_left[None, :] < zx_max) & (x_right[None, :] > zx_min) &
                           (y_bottom[:, None] < zy_max) & (y_top[:, None] > zy_min))
            elif all(k in zone for k in ('x1', 'y1', 'x2', 'y2')):
                inside |= ((x_left[None, :] < zone['x2']) & (x_right[None, :] > zone['x1']) &
                           (y_bottom[:, None] < zone['y2']) & (y_top[:, None] > zone['y1']))
        hist_disp = np.where(inside, hist_disp, np.nan)

    cmap = plt.get_cmap(colormap).copy()
    if mask_to_zones and zones:
        cmap.set_bad('white')
    im = ax.imshow(hist_disp, origin='lower',
                   extent=[x_min, x_max, y_min, y_max],
                   cmap=cmap, aspect='equal', interpolation='bilinear')

    # Clip path for smooth anti-aliased mask edges. The NaN mask above
    # handles the colorbar range; the clip path handles the visual edge
    # quality so curved boundaries (e.g. Barnes circle) render smoothly.
    if mask_to_zones and zones:
        clip_paths = []
        for zone in zones:
            if zone.get('circle'):
                cx, cy, r = zone['circle']
                cp = Circle((cx, cy), r)
                clip_paths.append(cp.get_path().transformed(cp.get_patch_transform()))
            elif zone.get('polygon') and len(zone['polygon']) >= 3:
                pp = MplPolygon(zone['polygon'], closed=True)
                clip_paths.append(pp.get_path().transformed(pp.get_patch_transform()))
            elif all(k in zone for k in ('x1', 'y1', 'x2', 'y2')):
                rp = Rectangle((zone['x1'], zone['y1']),
                               zone['x2'] - zone['x1'], zone['y2'] - zone['y1'])
                clip_paths.append(rp.get_path().transformed(rp.get_patch_transform()))
        if clip_paths:
            combined = MplPath.make_compound_path(*clip_paths)
            im.set_clip_path(combined, ax.transData)

    for zone in zones:
        if zone.get('circle'):
            cx, cy, r = zone['circle']
            ax.add_patch(Circle((cx, cy), r, fill=False,
                                edgecolor='black', linewidth=1.0))
        elif zone.get('polygon') and len(zone['polygon']) >= 3:
            poly = MplPolygon(zone['polygon'], closed=True, fill=False,
                              edgecolor='black', linewidth=1.0)
            ax.add_patch(poly)
        elif all(k in zone for k in ('x1', 'y1', 'x2', 'y2')):
            rect = Rectangle((zone['x1'], zone['y1']),
                             zone['x2'] - zone['x1'], zone['y2'] - zone['y1'],
                             fill=False, edgecolor='black', linewidth=1.0)
            ax.add_patch(rect)

    if arena_bounds:
        ax.add_patch(Rectangle(
            (arena_bounds[0], arena_bounds[1]), arena_bounds[2], arena_bounds[3],
            fill=False, edgecolor='black', linewidth=1.5))

    cbar = canvas.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Density', fontsize=9)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.axis('off')
    canvas.draw()


def draw_speed_histogram(canvas, speeds, bin_width=5.0, speed_range=(0, 30),
                         title='Speed Distribution'):
    """Draw speed distribution histogram in OFT style."""
    canvas.clear()
    ax = canvas.fig.add_subplot(111)
    ax.set_facecolor('white')
    canvas.fig.patch.set_facecolor('white')

    if not speeds or len(speeds) == 0:
        ax.text(0.5, 0.5, 'No Data', transform=ax.transAxes,
                ha='center', va='center', fontsize=14, color='gray')
        ax.axis('off')
        canvas.draw()
        return

    speeds_arr = np.array(speeds, dtype=np.float64)
    lo, hi = speed_range
    bins = np.arange(lo, hi + bin_width, bin_width)

    ax.hist(speeds_arr, bins=bins, color='#38bdf8', edgecolor='white', alpha=0.85)
    ax.set_xlabel('Speed (cm/s)')
    ax.set_ylabel('Frame Count')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlim(lo, hi)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    canvas.draw()


def draw_zone_timeline(canvas, time_arr, zone_arr, speed_arr=None,
                       zone_colors=None, zone_labels=None, title='Zone Timeline'):
    """Draw zone occupancy timeline with optional speed overlay."""
    canvas.clear()
    ax = canvas.fig.add_subplot(111)
    ax.set_facecolor('white')
    canvas.fig.patch.set_facecolor('white')

    if zone_colors is None:
        zone_colors = {}
    if zone_labels is None:
        zone_labels = {}

    unique_zones = sorted(set(zone_arr))
    y_positions = {z: i for i, z in enumerate(unique_zones)}

    for zone in unique_zones:
        mask = np.array(zone_arr) == zone
        t = np.array(time_arr)[mask]
        color = zone_colors.get(zone, '#64748b')
        ax.scatter(t, np.full(mask.sum(), y_positions[zone]),
                   c=color, s=8, alpha=0.6)

    ax.set_yticks([y_positions[z] for z in unique_zones])
    ax.set_yticklabels([zone_labels.get(z, str(z)) for z in unique_zones])
    ax.set_xlabel('Time (s)')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if speed_arr is not None and len(speed_arr) == len(time_arr):
        ax2 = ax.twinx()
        ax2.plot(time_arr, speed_arr, color='#38bdf8', alpha=0.5, linewidth=1)
        ax2.set_ylabel('Speed (cm/s)', color='#38bdf8')
        ax2.tick_params(axis='y', colors='#38bdf8')
        ax2.spines['top'].set_visible(False)

    canvas.draw()
