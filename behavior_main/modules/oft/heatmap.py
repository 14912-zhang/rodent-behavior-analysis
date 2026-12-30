#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OFT Module - Heatmap Generation"""

import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.figure import Figure
from typing import List, Tuple


def generate_heatmap(positions: List[Tuple[float, float]], arena_size: float,
                     colormap: str = "viridis", sigma: float = 5.0,
                     grid_resolution: int = 100,
                     origin: Tuple[float, float] = (0.0, 0.0)) -> Figure:
    """Generate a spatial density heatmap in arena-local coordinates.

    ``positions`` may be given in any coordinate space; ``origin`` is the
    frame-space point that maps to arena-local ``(0, 0)`` (the ROI's top-left
    for a hand-drawn square, ``(0, 0)`` when positions are already local after
    a perspective transform).  Points outside ``[0, arena_size]`` are excluded
    by ``np.histogram2d`` (it never clamps), so ``fig.heatmap_stats`` reports
    how many were dropped — callers should log that instead of showing a
    silently cropped map.
    """
    if not positions:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_facecolor('white')
        ax.text(0.5, 0.5, 'No data', ha='center', va='center')
        fig.heatmap_stats = {'positions': 0, 'inside': 0, 'outside': 0,
                             'arena_size': float(arena_size),
                             'origin': tuple(origin)}
        return fig

    xs = [p[0] - origin[0] for p in positions]
    ys = [p[1] - origin[1] for p in positions]
    inside = sum(1 for x, y in zip(xs, ys)
                 if 0 <= x <= arena_size and 0 <= y <= arena_size)
    outside = len(xs) - inside

    bins = max(20, min(grid_resolution, int(arena_size) // 4))
    hist, xedges, yedges = np.histogram2d(xs, ys, bins=bins,
                                           range=[[0, arena_size], [0, arena_size]])
    smoothed = gaussian_filter(hist, sigma=sigma / (arena_size / bins))

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    im = ax.imshow(smoothed.T, origin='lower', cmap=colormap,
                   interpolation='bilinear', extent=[0, arena_size, 0, arena_size])
    fig.colorbar(im, ax=ax, label='Density')

    ax.add_patch(Rectangle((0, 0), arena_size, arena_size,
                           fill=False, edgecolor='black', linewidth=2))
    quarter = arena_size / 4
    ax.add_patch(Rectangle((quarter, quarter), arena_size / 2, arena_size / 2,
                           fill=False, edgecolor='red', linewidth=1.5, linestyle='--'))

    ax.set_xlabel('X (px)')
    ax.set_ylabel('Y (px)')
    ax.set_title('Spatial Density Heatmap')
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.heatmap_stats = {'positions': len(xs), 'inside': inside,
                         'outside': outside,
                         'arena_size': float(arena_size),
                         'origin': tuple(origin)}
    return fig
