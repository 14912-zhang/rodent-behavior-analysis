
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# ---------------- ROI 命名（按需修改：图像坐标系，y 向下） ----------------
ROI_NAMES = {"top": "Open_South", "bottom": "Open_North",
             "left": "Closed_West", "right": "Closed_East",
             "center": "Center"}


# ============================ 基础工具 ============================

def mask_from_yolo_txt(txt_path: str | Path, img_w: int, img_h: int,
                       class_id: int | None = None) -> np.ndarray:
    """从 YOLO seg 标签文件生成二值 mask（取面积最大的多边形）。"""
    best, best_area = None, -1.0
    for line in Path(txt_path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        cls = int(float(parts[0]))
        if class_id is not None and cls != class_id:
            continue
        pts = np.array(parts[1:], dtype=np.float64).reshape(-1, 2)
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h
        area = cv2.contourArea(pts.astype(np.float32))
        if area > best_area:
            best_area, best = area, pts
    if best is None:
        raise ValueError(f"{txt_path} 中没有可用的分割多边形")
    m = np.zeros((img_h, img_w), np.uint8)
    cv2.fillPoly(m, [best.astype(np.int32)], 255)
    return m


def clean_mask(mask: np.ndarray, close_ksize: int = 5) -> np.ndarray:
    """保留最大连通域、闭运算、填充外轮廓 -> 实心十字。"""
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
    """多帧 mask 取并集再清理，用于整段视频拟合一次固定 ROI。"""
    u = np.zeros_like(masks[0])
    for m in masks:
        u = cv2.bitwise_or(u, np.where(m > 0, 255, 0).astype(np.uint8))
    return clean_mask(u)


# ============================ 核心拟合 ============================

def _rotate_keep(mask: np.ndarray, angle: float, margin: int = 30):
    """旋转且不丢内容，之后裁回包围盒；返回(新mask, 原图->新图的2x3仿射)。"""
    h, w = mask.shape
    pad = int(np.ceil(max(h, w) * 0.5))
    mp = cv2.copyMakeBorder(mask, pad, pad, pad, pad,
                            cv2.BORDER_CONSTANT, value=0)
    Hp, Wp = mp.shape
    M = cv2.getRotationMatrix2D((Wp / 2.0, Hp / 2.0), angle, 1.0)
    r = cv2.warpAffine(mp, M, (Wp, Hp), flags=cv2.INTER_LINEAR,
                       borderValue=0)
    r = np.where(r > 127, 255, 0).astype(np.uint8)
    ys, xs = np.nonzero(r)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, Hp)
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, Wp)
    # 组合仿射：原图 ->(平移+pad)-> padded ->(M)-> 旋转 ->(裁剪平移)-> 输出
    T_in = np.float64([[1, 0, pad], [0, 1, pad]])
    T_out = np.float64([[1, 0, -x0], [0, 1, -y0]])
    A = M @ np.vstack([T_in, [0, 0, 1]])           # 原图 -> 旋转后
    M_full = T_out @ np.vstack([A, [0, 0, 1]])     # 再扣掉裁剪偏移
    return r[y0:y1, x0:x1], M_full[:2]


def _band(prof: np.ndarray) -> tuple[int, int]:
    """投影曲线呈两级平台(臂宽 vs 臂长)，返回高平台(横带)的起止索引。"""
    idx = np.nonzero(prof)[0]
    v = prof[idx].astype(float)
    med = np.median(v)
    lo, hi = v[v <= med], v[v > med]
    thr = (lo.mean() + hi.mean()) / 2 if hi.size else v.max() * 0.5
    b = idx[prof[idx] > thr]
    return int(b.min()), int(b.max())


def _tips(sub_any: np.ndarray, pct: float = 0.3) -> tuple[int, int]:
    """臂端坐标，用分位数抗毛刺。"""
    idx = np.nonzero(sub_any)[0]
    return (int(np.floor(np.percentile(idx, pct))),
            int(np.ceil(np.percentile(idx, 100 - pct))))


def _measure(m: np.ndarray):
    """摆正坐标系下的 8 个测量值：臂带 + 四臂端。"""
    rows, cols = (m > 0).sum(1), (m > 0).sum(0)
    hy0, hy1 = _band(rows)
    vx0, vx1 = _band(cols)
    hx0, hx1 = _tips((m[hy0:hy1 + 1] > 0).any(0))
    vy0, vy1 = _tips((m[:, vx0:vx1 + 1] > 0).any(1))
    return hy0, hy1, vx0, vx1, hx0, hx1, vy0, vy1


def _cross_iou(m: np.ndarray) -> float:
    """mask 与其最佳轴对齐理想十字的 IoU —— 越接近标准十字越大。"""
    hy0, hy1, vx0, vx1, hx0, hx1, vy0, vy1 = _measure(m)
    ideal = np.zeros_like(m)
    cv2.rectangle(ideal, (hx0, hy0), (hx1, hy1), 255, -1)
    cv2.rectangle(ideal, (vx0, vy0), (vx1, vy1), 255, -1)
    inter = np.logical_and(m > 0, ideal > 0).sum()
    union = np.logical_or(m > 0, ideal > 0).sum()
    return inter / max(union, 1)


def _polish_angle(base: np.ndarray, tot: float, span: float = 1.5,
                  steps: tuple = (0.05, 0.01)):
    """围绕当前摆正角 tot 搜索更优角：所有候选都从干净基准 base
    单步旋转生成（保证可比性），最大化十字 IoU。返回(最优角, IoU)。"""
    best_t, best_s = tot, _cross_iou(_rotate_keep(base, tot)[0])
    for step in steps:
        for e in np.arange(-span, span + 1e-9, step):
            t = best_t + float(e)
            s = _cross_iou(_rotate_keep(base, t)[0])
            if s > best_s:
                best_s, best_t = s, t
        span = step  # 下一轮只在上一步步长邻域内细搜
    return best_t, best_s


def _tilt_residual(m: np.ndarray, tip_frac: float = 0.12) -> float:
    """臂端质心连线测残余倾角：水平臂左右端、垂直臂上下端，取平均。"""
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
    """
    从二值 mask 拟合精准几何十字。

    参数
    ----
    mask       : uint8 二值图(0/255)，整个十字 maze 的分割 mask
    side_inset : 各 ROI 沿臂宽方向向内收缩的像素（避开臂壁/边缘过冲）
    tip_inset  : 臂端向内收缩的像素（末端区域不计入）
    expand     : 整体向外扩张的像素（臂加宽 + 臂端加长，超出画面自动裁剪）。
                 在 inset 之后施加，可与 inset 组合微调
    symmetric  : 对称化模式。真实 EPM 两臂等宽、对臂等长、中心为方形，
                 mask 的不对称属于分割噪声，应对称化：
                 "min"  取两侧较小值（保守，不超出任何一侧 mask）——默认
                 "mean" 取两侧平均
                 "max"  取两侧较大值（覆盖最全，超出画面自动裁剪）
                 None   关闭，忠实跟随 mask 的实测不对称
    max_iter   : 倾角迭代次数

    返回
    ----
    dict:
      angle_deg    : 迷宫相对图像坐标系的倾角（度）
      cross_iou    : mask 与拟合十字的 IoU（对称化前，衡量 mask 质量）
      cross_polygon: (12,2) 十字外轮廓（原图坐标）
      rois         : {名称: (4,2) 矩形四角}，含 center/上下/左右 5 个
      center_xy    : 十字中心 (x, y)
      arm_width    : 臂宽（像素，两臂相同）
      arm_len_h/v  : 水平/垂直臂长（像素，对臂相同）
    """
    m = clean_mask(mask)
    img_h, img_w = m.shape

    # ---- 1) 臂端质心法在"草稿副本"上迭代估计倾角 ----
    #     （反复旋转会累积插值伪影，这里只借它定角度）
    scratch = m.copy()
    tot = 0.0
    for _ in range(max_iter):
        r = _tilt_residual(scratch)
        if abs(r) < 0.02:
            break
        scratch, _ = _rotate_keep(scratch, r)
        tot += r

    # ---- 2) IoU 精调：候选均从干净基准单步旋转，选出最优摆正角 ----
    base = m  # clean_mask 后的原图 mask
    tot, iou = _polish_angle(base, tot)
    m, M_acc = _rotate_keep(base, tot)

    # ---- 2) 摆正坐标系下测量 ----
    hy0, hy1, vx0, vx1, hx0, hx1, vy0, vy1 = _measure(m)

    # ---- 3) 对称化：中心等距镜像，两臂等宽、对臂等长、中心为方形 ----
    if symmetric:
        cx = (vx0 + vx1) / 2.0
        cy = (hy0 + hy1) / 2.0
        # 贴画面边缘的臂端不可靠（臂被裁断，真实长度未知）-> 该侧取对侧镜像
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

    # ---- 4) 收缩/扩张（可选）+ 裁剪到画面内 ----
    hx0 += tip_inset - expand; hx1 -= tip_inset - expand
    vy0 += tip_inset - expand; vy1 -= tip_inset - expand
    hy0 += side_inset - expand; hy1 -= side_inset - expand
    vx0 += side_inset - expand; vx1 -= side_inset - expand
    hx0, hx1 = max(hx0, 0), min(hx1, img_w - 1)
    vx0, vx1 = max(vx0, 0), min(vx1, img_w - 1)
    hy0, hy1 = max(hy0, 0), min(hy1, img_h - 1)
    vy0, vy1 = max(vy0, 0), min(vy1, img_h - 1)

    # ---- 5) 构造几何体（摆正坐标系）----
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

    # ---- 5) 反变换回原图坐标 ----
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


# ============================ 下游使用 ============================

def locate_point(x: float, y: float, fit: dict) -> str | None:
    """判断点 (x,y) 落在哪个 ROI；不在迷宫内返回 None。"""
    for name, poly in fit["rois"].items():
        if cv2.pointPolygonTest(poly.astype(np.float32), (x, y), False) >= 0:
            return name
    return None


ROI_COLORS = {"Open_South": (180, 220, 60), "Open_North": (180, 220, 60),
              "Closed_West": (60, 60, 220), "Closed_East": (60, 60, 220),
              "Center": (0, 165, 255)}


def draw_fit(image: np.ndarray, fit: dict, alpha: float = 0.40,
             with_labels: bool = True) -> np.ndarray:
    """把拟合结果画到图上（填充矩形 + 黄色描边 + 名称）。"""
    vis = image.copy()
    overlay = image.copy()
    for name, poly in fit["rois"].items():
        cv2.fillPoly(overlay, [poly.astype(np.int32)], ROI_COLORS.get(name, (0, 255, 0)))
    vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)
    cv2.polylines(vis, [fit["cross_polygon"].astype(np.int32)], True,
                  (0, 255, 255), 2)
    for name, poly in fit["rois"].items():
        p = poly.astype(np.int32)
        cv2.polylines(vis, [p], True, (0, 255, 255), 1)
        if with_labels:
            c = p.mean(0).astype(int)
            cv2.putText(vis, name, tuple(c - [40, -4]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                        cv2.LINE_AA)
    return vis


def fit_to_json(fit: dict) -> str:
    return json.dumps({
        "angle_deg": round(fit["angle_deg"], 3),
        "cross_iou": fit["cross_iou"],
        "symmetric": fit["symmetric"],
        "center_xy": [round(v, 1) for v in fit["center_xy"]],
        "arm_width": fit["arm_width"],
        "arm_len_h": fit["arm_len_h"], "arm_len_v": fit["arm_len_v"],
        "cross_polygon": np.round(fit["cross_polygon"], 1).tolist(),
        "rois": {k: np.round(v, 1).tolist() for k, v in fit["rois"].items()},
    }, ensure_ascii=False, indent=2)


# ============================ 命令行 ============================

def main():
    ap = argparse.ArgumentParser(description="EPM 精准十字 ROI 拟合")
    ap.add_argument("--image", required=True, help="代表帧图片")
    ap.add_argument("--label", help="对应的 YOLO seg 标签 txt")
    ap.add_argument("--mask", help="或直接给二值 mask 图")
    ap.add_argument("--class-id", type=int, default=None)
    ap.add_argument("--side-inset", type=float, default=0.0)
    ap.add_argument("--tip-inset", type=float, default=0.0)
    ap.add_argument("--expand", type=float, default=0.0, help="整体外扩像素")
    ap.add_argument("--symmetric", choices=["min", "mean", "max", "off"],
                    default="min", help="对称化模式，off 关闭")
    ap.add_argument("--out", default="epm_roi", help="输出前缀")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    h, w = img.shape[:2]
    if args.label:
        mask = mask_from_yolo_txt(args.label, w, h, args.class_id)
    elif args.mask:
        mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    else:
        raise SystemExit("需要 --label 或 --mask 之一")

    sym = None if args.symmetric == "off" else args.symmetric
    fit = fit_plus_maze(mask, side_inset=args.side_inset,
                        tip_inset=args.tip_inset, expand=args.expand,
                        symmetric=sym)
    Path(args.out + ".json").write_text(fit_to_json(fit), encoding="utf-8")
    cv2.imwrite(args.out + "_preview.png", draw_fit(img, fit))
    print(f"角度 {fit['angle_deg']:+.2f}°  臂宽 {fit['arm_width']}  "
          f"臂长 h={fit['arm_len_h']} v={fit['arm_len_v']}  "
          f"-> {args.out}.json / _preview.png")


if __name__ == "__main__":
    main()
