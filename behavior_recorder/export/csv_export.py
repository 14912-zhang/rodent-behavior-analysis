# -*- coding: utf-8 -*-
"""Generic CSV export helper, alongside the Excel and chart exporters.

Used for the per-session event sidecar (``<video>.events.csv``) and available
for any future tabular export that does not warrant a full spreadsheet.
"""

from __future__ import annotations

import csv
import os
from typing import Iterable, List, Sequence


def write_rows_csv(path: str, header: Sequence[str],
                   rows: Iterable[Sequence]) -> str:
    """Write ``rows`` to ``path`` as CSV with ``header``, returning the path.

    Creates the parent directory if needed. UTF-8 with a plain ``csv.writer``,
    so non-ASCII paths and values round-trip on Windows without extra handling.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(header))
        writer.writerows(rows)
    return path


def rows_from_dicts(items: List[dict], header: Sequence[str]) -> List[list]:
    """Project a list of dicts onto ``header`` order (missing keys -> "")."""
    return [[item.get(key, "") for key in header] for item in items]
