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


def generate_heatmap(positions: List[Tuple[float, float]], arena_size: int,
                     colormap: str = "viridis", sigma: float = 5.0,
                     grid_resolution: int = 100) -> Figure:
    """Generate spatial density heatmap for open field test."""
    if not positions:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_facecolor('white')
        ax.text(0.5, 0.5, 'No data', ha='center', va='center')
        return fig

    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]

    bins = max(20, min(grid_resolution, arena_size // 4))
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
    return fig
