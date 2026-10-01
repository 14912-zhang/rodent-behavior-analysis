import numpy as np
from scipy.ndimage import gaussian_filter

try:
    import matplotlib
    try:
        matplotlib.use("Agg", force=True)
    except Exception:
        pass
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
except Exception as e:
    raise RuntimeError(
        "导出热力图需要 matplotlib（建议在 yolo 环境中安装 matplotlib）。"
    ) from e


def generate_heatmap(positions, arena_size, colormap="viridis", sigma=5, grid_resolution=100):
    """生成空间密度热力图。

    Args:
        positions: list of (x, y) 坐标点（已矫正或原始像素坐标）
        arena_size: 旷场边长 (px)
        colormap: matplotlib colormap 名称
        sigma: Gaussian 平滑核大小
        grid_resolution: 密度网格分辨率 (bins)

    Returns:
        matplotlib.figure.Figure
    """
    if not positions:
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor('white')
        ax.text(0.5, 0.5, "No Data", transform=ax.transAxes, ha='center', va='center',
                fontsize=14, color='gray')
        ax.axis('off')
        return fig

    xs = np.array([p[0] for p in positions], dtype=np.float64)
    ys = np.array([p[1] for p in positions], dtype=np.float64)

    # 2D 直方图 → 密度估计
    bins = max(20, min(grid_resolution, arena_size // 4))
    hist, xedges, yedges = np.histogram2d(xs, ys, bins=bins,
                                          range=[[0, arena_size], [0, arena_size]])

    # Gaussian 平滑
    if sigma > 0:
        hist = gaussian_filter(hist, sigma=sigma / (arena_size / bins))

    dpi = 100
    fig = plt.figure(figsize=(arena_size / dpi + 0.6, arena_size / dpi + 0.3), dpi=dpi)
    ax = fig.add_axes([0.05, 0.02, 0.85, 0.93])
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    # 热力图 (origin='lower' 使 y 轴与图像坐标一致)
    im = ax.imshow(hist.T, origin='lower', extent=[0, arena_size, 0, arena_size],
                   cmap=colormap, aspect='equal', interpolation='bilinear')

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label('Density', fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # 旷场外边框
    ax.add_patch(Rectangle((0, 0), arena_size, arena_size,
                           fill=False, edgecolor='black', linewidth=1.0))

    # 中心区域 (1/4 ~ 3/4)
    cell = arena_size / 4
    ax.add_patch(Rectangle((cell, cell), cell * 2, cell * 2,
                           fill=False, edgecolor='black', linewidth=1.0))

    ax.set_xlim(0, arena_size)
    ax.set_ylim(0, arena_size)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')

    return fig
