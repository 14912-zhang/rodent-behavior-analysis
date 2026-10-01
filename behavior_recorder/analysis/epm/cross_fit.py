#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EPM Precise Geometric Cross ROI Fitting.

Fits a strict orthogonal geometric cross from a YOLO segmentation mask:
single rotation angle, shared center, four arms as precise rectangles,
5 non-overlapping ROIs.
"""
from __future__ import annotations

import cv2
import numpy as np

ROI_NAMES = {"top": "Open_South", "bottom": "Open_North",
             "left": "Closed_West", "right": "Closed_East",
             "center": "Center"}

ROI_COLORS = {"Open_South": (180, 220, 60), "Open_North": (180, 220, 60),
              "Closed_West": (60, 60, 220), "Closed_East": (60, 60, 220),
              "Center": (0, 165, 255)}


def clean_mask(mask: np.ndarray, close_ksize: int = 5) -> np.ndarray:
    m = np.where(mask > 0, 255, 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        m = np.where(lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]),
                     255, 0).astype(np.uint8)
    if close_ksize > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             np.ones((close_ksize, close_ksize), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out


def union_masks(masks: list[np.ndarray]) -> np.ndarray:
    u = np.zeros_like(masks[0])
    for m in masks:
        u = cv2.bitwise_or(u, np.where(m > 0, 255, 0).astype(np.uint8))
    return clean_mask(u)


def _rotate_keep(mask: np.ndarray, angle: float, margin: int = 30):
    h, w = mask.shape
    pad = int(np.ceil(max(h, w) * 0.5))
    mp = cv2.copyMakeBorder(mask, pad, pad, pad, pad,
                            cv2.BORDER_CONSTANT, value=0)
    Hp, Wp = mp.shape
    M = cv2.getRotationMatrix2D((Wp / 2.0, Hp / 2.0), angle, 1.0)
    r = cv2.warpAffine(mp, M, (Wp, Hp), flags=cv2.INTER_LINEAR, borderValue=0)
    r = np.where(r > 127, 255, 0).astype(np.uint8)
    ys, xs = np.nonzero(r)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, Hp)
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, Wp)
    T_in = np.float64([[1, 0, pad], [0, 1, pad]])
    T_out = np.float64([[1, 0, -x0], [0, 1, -y0]])
    A = M @ np.vstack([T_in, [0, 0, 1]])
    M_full = T_out @ np.vstack([A, [0, 0, 1]])
    return r[y0:y1, x0:x1], M_full[:2]


def _band(prof: np.ndarray) -> tuple[int, int]:
    idx = np.nonzero(prof)[0]
    v = prof[idx].astype(float)
    med = np.median(v)
    lo, hi = v[v <= med], v[v > med]
    thr = (lo.mean() + hi.mean()) / 2 if hi.size else v.max() * 0.5
    b = idx[prof[idx] > thr]
    return int(b.min()), int(b.max())


def _tips(sub_any: np.ndarray, pct: float = 0.3) -> tuple[int, int]:
    idx = np.nonzero(sub_any)[0]
    return (int(np.floor(np.percentile(idx, pct))),
            int(np.ceil(np.percentile(idx, 100 - pct))))


def _measure(m: np.ndarray):
    rows, cols = (m > 0).sum(1), (m > 0).sum(0)
    hy0, hy1 = _band(rows)
    vx0, vx1 = _band(cols)
    hx0, hx1 = _tips((m[hy0:hy1 + 1] > 0).any(0))
    vy0, vy1 = _tips((m[:, vx0:vx1 + 1] > 0).any(1))
    return hy0, hy1, vx0, vx1, hx0, hx1, vy0, vy1


def _cross_iou(m: np.ndarray) -> float:
    hy0, hy1, vx0, vx1, hx0, hx1, vy0, vy1 = _measure(m)
    ideal = np.zeros_like(m)
    cv2.rectangle(ideal, (hx0, hy0), (hx1, hy1), 255, -1)
    cv2.rectangle(ideal, (vx0, vy0), (vx1, vy1), 255, -1)
    inter = np.logical_and(m > 0, ideal > 0).sum()
    union = np.logical_or(m > 0, ideal > 0).sum()
    return inter / max(union, 1)


def _polish_angle(base: np.ndarray, tot: float, span: float = 1.5,
                  steps: tuple = (0.05, 0.01)):
    best_t, best_s = tot, _cross_iou(_rotate_keep(base, tot)[0])
    for step in steps:
        for e in np.arange(-span, span + 1e-9, step):
            t = best_t + float(e)
            s = _cross_iou(_rotate_keep(base, t)[0])
            if s > best_s:
                best_s, best_t = s, t
        span = step
    return best_t, best_s


def _tilt_residual(m: np.ndarray, tip_frac: float = 0.12) -> float:
    rows, cols = (m > 0).sum(1), (m > 0).sum(0)
    hy0, hy1 = _band(rows)
    vx0, vx1 = _band(cols)
    band = m[hy0:hy1 + 1] > 0
    xs = np.nonzero(band.any(0))[0]
    xL, xR = int(xs.min()), int(xs.max())
    sp = xR - xL
    ys_l, xs_l = np.nonzero(band[:, :xL + int(tip_frac * sp)])
    ys_r, xs_r = np.nonzero(band[:, xR - int(tip_frac * sp):])
    ang_h = np.degrees(np.arctan2(
        ys_r.mean() - ys_l.mean(),
        (xs_r.mean() + xR - int(tip_frac * sp)) - xs_l.mean()))
    bandc = m[:, vx0:vx1 + 1] > 0
    ys2 = np.nonzero(bandc.any(1))[0]
    yT, yB = int(ys2.min()), int(ys2.max())
    sp2 = yB - yT
    ys_t, xs_t = np.nonzero(bandc[:yT + int(tip_frac * sp2), :])
    ys_b, xs_b = np.nonzero(bandc[yB - int(tip_frac * sp2):, :])
    ang_v = np.degrees(np.arctan2(
        -(xs_b.mean() - xs_t.mean()),
        (ys_b.mean() + yB - int(tip_frac * sp2)) - ys_t.mean()))
    return float((ang_h + ang_v) / 2.0)


def _combine(a: float, b: float, mode: str) -> float:
    return {"min": min, "mean": lambda x, y: (x + y) / 2,
            "max": max}[mode](a, b)


def fit_plus_maze(mask: np.ndarray,
                  side_inset: float = 0.0,
                  tip_inset: float = 0.0,
                  expand: float = 0.0,
                  symmetric: str | None = "min",
                  max_iter: int = 8) -> dict:
    """Fit a precise geometric cross from a binary maze mask."""
    m = clean_mask(mask)
    img_h, img_w = m.shape

    scratch = m.copy()
    tot = 0.0
    for _ in range(max_iter):
        r = _tilt_residual(scratch)
        if abs(r) < 0.02:
            break
        scratch, _ = _rotate_keep(scratch, r)
        tot += r

    base = m
    tot, iou = _polish_angle(base, tot)
    m, M_acc = _rotate_keep(base, tot)

    hy0, hy1, vx0, vx1, hx0, hx1, vy0, vy1 = _measure(m)

    if symmetric:
        cx = (vx0 + vx1) / 2.0
        cy = (hy0 + hy1) / 2.0
        Minv0 = cv2.invertAffineTransform(M_acc)

        def _touches_border(px: float, py: float, tol: float = 3.0) -> bool:
            q = Minv0 @ np.array([px, py, 1.0])
            return (q[0] < tol or q[0] > img_w - 1 - tol
                    or q[1] < tol or q[1] > img_h - 1 - tol)

        edge_l = _touches_border(hx0, cy)
        edge_r = _touches_border(hx1, cy)
        edge_t = _touches_border(cx, vy0)
        edge_b = _touches_border(cx, vy1)

        def _side(a, b, a_edge, b_edge):
            if a_edge and not b_edge:
                return b
            if b_edge and not a_edge:
                return a
            return _combine(a, b, symmetric)

        w_arm = _combine(hy1 - hy0 + 1, vx1 - vx0 + 1, symmetric)
        L_h = _side(cx - hx0, hx1 - cx, edge_l, edge_r)
        L_v = _side(cy - vy0, vy1 - cy, edge_t, edge_b)
        half = (w_arm - 1) / 2.0
        vx0, vx1 = cx - half, cx + half
        hy0, hy1 = cy - half, cy + half
        hx0, hx1 = cx - L_h, cx + L_h
        vy0, vy1 = cy - L_v, cy + L_v

    hx0 += tip_inset - expand; hx1 -= tip_inset - expand
    vy0 += tip_inset - expand; vy1 -= tip_inset - expand
    hy0 += side_inset - expand; hy1 -= side_inset - expand
    vx0 += side_inset - expand; vx1 -= side_inset - expand
    hx0, hx1 = max(hx0, 0), min(hx1, img_w - 1)
    vx0, vx1 = max(vx0, 0), min(vx1, img_w - 1)
    hy0, hy1 = max(hy0, 0), min(hy1, img_h - 1)
    vy0, vy1 = max(vy0, 0), min(vy1, img_h - 1)

    cross = np.array([
        [vx0, vy0], [vx1, vy0], [vx1, hy0], [hx1, hy0],
        [hx1, hy1], [vx1, hy1], [vx1, vy1], [vx0, vy1],
        [vx0, hy1], [hx0, hy1], [hx0, hy0], [vx0, hy0],
    ], dtype=np.float64)
    rects = {
        "top":    np.array([[vx0, vy0], [vx1, vy0], [vx1, hy0], [vx0, hy0]], float),
        "bottom": np.array([[vx0, hy1], [vx1, hy1], [vx1, vy1], [vx0, vy1]], float),
        "left":   np.array([[hx0, hy0], [vx0, hy0], [vx0, hy1], [hx0, hy1]], float),
        "right":  np.array([[vx1, hy0], [hx1, hy0], [hx1, hy1], [vx1, hy1]], float),
        "center": np.array([[vx0, hy0], [vx1, hy0], [vx1, hy1], [vx0, hy1]], float),
    }

    Minv = cv2.invertAffineTransform(M_acc)

    def back(pts: np.ndarray) -> np.ndarray:
        p = np.hstack([pts, np.ones((len(pts), 1))])
        return (Minv @ p.T).T

    rois = {ROI_NAMES[k]: back(v) for k, v in rects.items()}
    cx, cy = (vx0 + vx1) / 2.0, (hy0 + hy1) / 2.0
    return {
        "angle_deg": -tot,
        "cross_iou": round(float(iou), 4),
        "cross_polygon": back(cross),
        "rois": rois,
        "center_xy": tuple(back(np.array([[cx, cy]]))[0]),
        "arm_width": hy1 - hy0 + 1,
        "arm_len_h": hx1 - hx0 + 1,
        "arm_len_v": vy1 - vy0 + 1,
        "symmetric": symmetric,
    }


def locate_point(x: float, y: float, fit: dict) -> str | None:
    for name, poly in fit["rois"].items():
        if cv2.pointPolygonTest(poly.astype(np.float32), (x, y), False) >= 0:
            return name
    return None


def draw_fit(image: np.ndarray, fit: dict, alpha: float = 0.40,
             with_labels: bool = True) -> np.ndarray:
    vis = image.copy()
    overlay = image.copy()
    for name, poly in fit["rois"].items():
        cv2.fillPoly(overlay, [poly.astype(np.int32)], ROI_COLORS.get(name, (0, 255, 0)))
    vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)
    cv2.polylines(vis, [fit["cross_polygon"].astype(np.int32)], True, (0, 255, 255), 2)
    for name, poly in fit["rois"].items():
        p = poly.astype(np.int32)
        cv2.polylines(vis, [p], True, (0, 255, 255), 1)
        if with_labels:
            c = p.mean(0).astype(int)
            cv2.putText(vis, name, tuple(c - [40, -4]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
