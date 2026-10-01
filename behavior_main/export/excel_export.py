import os
from datetime import datetime

import pandas as pd


def export_excel(path, summary_rows=None, trajectory_df=None,
                 interval_df=None, stats_df=None,
                 sheet_opts=None):
    """Unified Excel export.

    Args:
        path: output .xlsx path
        summary_rows: list of dicts (one per video) for Summary sheet
        trajectory_df: DataFrame with per-frame data for Trajectory sheet
        interval_df: DataFrame with interval analysis for Interval Analysis sheet
        stats_df: DataFrame with descriptive statistics for Statistics sheet
        sheet_opts: dict of {sheet_name: bool} to control which sheets are written.
                    Keys: 'summary', 'trajectory', 'interval', 'statistics'.
                    None means all enabled.
    """
    if sheet_opts is None:
        sheet_opts = {'summary': True, 'trajectory': True,
                      'interval': True, 'statistics': True}

    if not path.endswith('.xlsx'):
        path += '.xlsx'

    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        if sheet_opts.get('summary') and summary_rows:
            df = pd.DataFrame(summary_rows)
            df.to_excel(writer, sheet_name='Summary', index=False)

        if sheet_opts.get('trajectory') and trajectory_df is not None and not trajectory_df.empty:
            trajectory_df.to_excel(writer, sheet_name='Trajectory', index=False)

        if sheet_opts.get('interval') and interval_df is not None and not interval_df.empty:
            interval_df.to_excel(writer, sheet_name='Interval Analysis', index=False)

        if sheet_opts.get('statistics') and stats_df is not None and not stats_df.empty:
            stats_df.to_excel(writer, sheet_name='Statistics')

    return path


def export_batch_excel(path, all_summaries, per_video_trajectories=None,
                       sheet_opts=None):
    """Batch Excel export for multiple videos.

    Args:
        path: output .xlsx path
        all_summaries: list of dicts (one per video)
        per_video_trajectories: dict of {video_name: DataFrame} for per-video sheets
        sheet_opts: dict controlling sheets
    """
    if sheet_opts is None:
        sheet_opts = {'summary': True, 'trajectories': True, 'statistics': True}

    if not path.endswith('.xlsx'):
        path += '.xlsx'

    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        if sheet_opts.get('summary') and all_summaries:
            df = pd.DataFrame(all_summaries)
            df.to_excel(writer, sheet_name='Summary', index=False)

            if sheet_opts.get('statistics'):
                stats = df.describe()
                stats.to_excel(writer, sheet_name='Statistics')

        if sheet_opts.get('trajectories') and per_video_trajectories:
            used_names = set()
            for name, df in per_video_trajectories.items():
                safe = ''.join(ch for ch in name if ch not in '[]:*?/\\') or 'video'
                sheet_name = safe[:31]
                suffix = 1
                while sheet_name in used_names:
                    s = f"_{suffix}"
                    sheet_name = f"{safe[:31 - len(s)]}{s}"
                    suffix += 1
                used_names.add(sheet_name)
                df.to_excel(writer, sheet_name=sheet_name, index=False)

    return path


def default_filename(prefix, ext='xlsx'):
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{prefix}_{ts}.{ext}"
