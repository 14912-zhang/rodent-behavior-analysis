import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
from PIL import Image, ImageTk
import threading
import os
import glob
import time
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import pandas as pd
import math
import sys

from oft_auto_detect import ArenaHoughCalibrator
from auto_roi import detect_open_field, draw_detection


class ROIFunctions:

    def auto_detect_square(self):
            """使用亮度梯度投影法自动检测旷场，并弹出预览窗口微调参数。"""
            if not self.video_path:
                messagebox.showwarning("警告", "请先选择视频文件!")
                return

            try:
                self.status_var.set("正在读取视频帧用于自动检测...")
                self.root.update_idletasks()

                frames = self._collect_auto_detect_frames()
                if not frames:
                    messagebox.showerror("错误", "无法读取视频帧用于自动检测!")
                    return

                self._open_auto_detect_preview(frames)
                self._refresh_auto_detect_preview()

            except Exception as e:
                messagebox.showerror("错误", f"自动检测时出错:\n{str(e)}")

    def _collect_auto_detect_frames(self):
            """采样用于自动检测的视频帧。"""
            cap = cv2.VideoCapture(self.video_path)
            frames = []
            for _ in range(self.square_sample_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            cap.release()
            return frames

    def _get_projection_params(self):
            """从滑块获取当前投影检测参数。"""
            params = dict(getattr(self, 'auto_detect_projection_params', {
                'edge_ratio': 0.25,
                'margin': 3,
                'sigma': 5,
            }))
            if hasattr(self, 'proj_edge_ratio_var'):
                try:
                    params['edge_ratio'] = float(self.proj_edge_ratio_var.get())
                except Exception:
                    pass
            if hasattr(self, 'proj_margin_var'):
                try:
                    params['margin'] = int(self.proj_margin_var.get())
                except Exception:
                    pass
            if hasattr(self, 'proj_sigma_var'):
                try:
                    params['sigma'] = float(self.proj_sigma_var.get())
                except Exception:
                    pass
            return params

    def _open_auto_detect_preview(self, frames):
            """打开自动检测预览窗口（仅亮度梯度投影法，深色主题）。"""
            self._auto_detect_frames = frames
            self._auto_detect_calibrator = None
            self._auto_detect_square_result = None
            self._auto_detect_preview_frame = None
            self._auto_detect_preview_index = None

            if getattr(self, "auto_detect_preview_window", None) and self.auto_detect_preview_window.winfo_exists():
                self.auto_detect_preview_window.destroy()

            self.auto_detect_preview_window = tk.Toplevel(self.root)
            self.auto_detect_preview_window.title("旷场标定预览")
            self.auto_detect_preview_window.geometry("980x900")
            self.auto_detect_preview_window.transient(self.root)
            self.auto_detect_preview_window.configure(bg="#181825")
            self.auto_detect_preview_window.protocol("WM_DELETE_WINDOW", self._close_auto_detect_preview)

            outer = tk.Frame(self.auto_detect_preview_window, bg="#181825")
            outer.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

            self.auto_detect_preview_image_label = tk.Label(outer, bg="#11111B")
            self.auto_detect_preview_image_label.pack(fill=tk.BOTH, expand=True)

            proj_params = self._get_projection_params()

            slider_frame = tk.Frame(outer, bg="#181825")
            slider_frame.pack(fill=tk.X, pady=(12, 0))

            # Method label (single method)
            method_label = tk.Label(slider_frame, text="录制时,画面不能包含旷场板边缘.否则自动检测需要调阈值,优先尝试sigma=1", bg="#1E1E2E", fg="#CDD6F4",
                                   font=("Microsoft YaHei", 9))
            method_label.pack(anchor=tk.W, pady=(0, 6))

            # Projection params in a card-style frame
            card_outer = tk.Frame(slider_frame, bg="#33334D")
            card_inner = tk.Frame(card_outer, bg="#252538")
            card_inner.pack(fill=tk.X, padx=1, pady=1)

            # Edge Ratio
            prow1 = tk.Frame(card_inner, bg="#252538")
            prow1.pack(fill=tk.X, padx=10, pady=(8, 2))
            tk.Label(prow1, text="Edge Ratio:", width=14, bg="#252538", fg="#A6ADC8",
                    font=("Microsoft YaHei", 9), anchor="w").pack(side=tk.LEFT)
            self.proj_edge_ratio_var = tk.DoubleVar(value=proj_params['edge_ratio'])
            tk.Scale(prow1, from_=0.10, to=0.45, orient=tk.HORIZONTAL, resolution=0.01,
                     variable=self.proj_edge_ratio_var, command=self._on_projection_param_change,
                     length=280, bg="#252538", fg="#CDD6F4", troughcolor="#45475A",
                     highlightthickness=0).pack(side=tk.LEFT, padx=(4, 8))
            self.proj_edge_ratio_label = tk.Label(prow1, text=f"{proj_params['edge_ratio']:.2f}",
                                                  bg="#252538", fg="#CDD6F4", font=("Microsoft YaHei", 9))
            self.proj_edge_ratio_label.pack(side=tk.LEFT, padx=(0, 10))

            # Margin
            prow2 = tk.Frame(card_inner, bg="#252538")
            prow2.pack(fill=tk.X, pady=2, padx=10)
            tk.Label(prow2, text="Margin:", width=14, bg="#252538", fg="#A6ADC8",
                    font=("Microsoft YaHei", 9), anchor="w").pack(side=tk.LEFT)
            self.proj_margin_var = tk.IntVar(value=proj_params['margin'])
            tk.Scale(prow2, from_=0, to=20, orient=tk.HORIZONTAL, resolution=1,
                     variable=self.proj_margin_var, command=self._on_projection_param_change,
                     length=280, bg="#252538", fg="#CDD6F4", troughcolor="#45475A",
                     highlightthickness=0).pack(side=tk.LEFT, padx=(4, 8))
            self.proj_margin_label = tk.Label(prow2, text=str(proj_params['margin']),
                                              bg="#252538", fg="#CDD6F4", font=("Microsoft YaHei", 9))
            self.proj_margin_label.pack(side=tk.LEFT, padx=(0, 10))

            # Sigma
            prow3 = tk.Frame(card_inner, bg="#252538")
            prow3.pack(fill=tk.X, pady=(2, 8), padx=10)
            tk.Label(prow3, text="Sigma:", width=14, bg="#252538", fg="#A6ADC8",
                    font=("Microsoft YaHei", 9), anchor="w").pack(side=tk.LEFT)
            self.proj_sigma_var = tk.DoubleVar(value=proj_params['sigma'])
            tk.Scale(prow3, from_=1.0, to=15.0, orient=tk.HORIZONTAL, resolution=0.5,
                     variable=self.proj_sigma_var, command=self._on_projection_param_change,
                     length=280, bg="#252538", fg="#CDD6F4", troughcolor="#45475A",
                     highlightthickness=0).pack(side=tk.LEFT, padx=(4, 8))
            self.proj_sigma_label = tk.Label(prow3, text=f"{proj_params['sigma']:.1f}",
                                             bg="#252538", fg="#CDD6F4", font=("Microsoft YaHei", 9))
            self.proj_sigma_label.pack(side=tk.LEFT, padx=(0, 10))

            card_outer.pack(fill=tk.X, pady=(0, 8))

            # Buttons
            btn_row = tk.Frame(slider_frame, bg="#181825")
            btn_row.pack(fill=tk.X, pady=(8, 0))
            apply_btn = tk.Button(btn_row, text="应用并保存", command=self._confirm_auto_detect_preview,
                                 bg="#3B82F6", fg="white", relief="flat", font=("Microsoft YaHei", 10),
                                 padx=16, pady=4, cursor="hand2")
            apply_btn.pack(side=tk.RIGHT, padx=(6, 0))
            cancel_btn = tk.Button(btn_row, text="取消", command=self._close_auto_detect_preview,
                                  bg="#45475A", fg="#CDD6F4", relief="flat", font=("Microsoft YaHei", 10),
                                  padx=16, pady=4, cursor="hand2")
            cancel_btn.pack(side=tk.RIGHT)

            self.auto_detect_preview_info = tk.Label(outer, text="", bg="#181825", fg="#A6ADC8",
                                                     font=("Microsoft YaHei", 9), anchor="w")
            self.auto_detect_preview_info.pack(anchor=tk.W, pady=(10, 0))

    def _on_projection_param_change(self, value):
            """投影法参数变化时刷新标签和预览。"""
            try:
                if hasattr(self, 'proj_edge_ratio_label'):
                    self.proj_edge_ratio_label.config(text=f"{self.proj_edge_ratio_var.get():.2f}")
                if hasattr(self, 'proj_margin_label'):
                    self.proj_margin_label.config(text=str(self.proj_margin_var.get()))
                if hasattr(self, 'proj_sigma_label'):
                    self.proj_sigma_label.config(text=f"{self.proj_sigma_var.get():.1f}")
            except Exception:
                pass
            self._refresh_auto_detect_preview()

    def _refresh_auto_detect_preview(self):
            """使用 detect_open_field 刷新预览画面。"""
            if not getattr(self, "_auto_detect_frames", None):
                return

            proj_params = self._get_projection_params()
            self.auto_detect_projection_params = proj_params
            self._auto_detect_calibrator = None
            self._auto_detect_square_result = None
            self._auto_detect_preview_frame = None
            self._auto_detect_preview_index = None

            preview_frame = None
            preview_index = None

            for index, frame in enumerate(self._auto_detect_frames):
                result = detect_open_field(
                    frame,
                    edge_ratio=proj_params['edge_ratio'],
                    margin=proj_params['margin'],
                    sigma=proj_params['sigma']
                )
                if result is not None:
                    x, y, w, h = result['bbox']
                    side_length = min(w, h)
                    self._auto_detect_square_result = (x, y, side_length)
                    preview_frame = draw_detection(frame, result)
                    preview_index = index
                    break

            if preview_frame is None:
                preview_frame = self._auto_detect_frames[0].copy()
                cv2.putText(
                    preview_frame,
                    "projection detection failed",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2
                )
                self.auto_detect_preview_info.config(
                    text=f"未检测到旷场区域 | method=projection | "
                         f"edge_ratio={proj_params['edge_ratio']:.2f} margin={proj_params['margin']} sigma={proj_params['sigma']:.1f}")
            else:
                self._auto_detect_preview_index = preview_index
                bounding = self._auto_detect_square_result
                self.auto_detect_preview_info.config(
                    text=f"frame={preview_index + 1}/{len(self._auto_detect_frames)} | method=projection | "
                         f"edge_ratio={proj_params['edge_ratio']:.2f} margin={proj_params['margin']} sigma={proj_params['sigma']:.1f} | "
                         f"ROI=({bounding[0]}, {bounding[1]}, {bounding[2]})")

            self._auto_detect_preview_frame = preview_frame
            self._show_auto_detect_preview_image(preview_frame)

    def _show_auto_detect_preview_image(self, frame):
            """把预览帧显示到预览窗口。"""
            if frame is None or not getattr(self, "auto_detect_preview_image_label", None):
                return

            frame_height, frame_width = frame.shape[:2]
            max_width = 920
            max_height = 620
            scale = min(max_width / frame_width, max_height / frame_height, 1.0)
            new_width = max(1, int(frame_width * scale))
            new_height = max(1, int(frame_height * scale))

            resized_frame = cv2.resize(frame, (new_width, new_height))
            rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            photo = ImageTk.PhotoImage(image=pil_image)

            self.auto_detect_preview_image_label.configure(image=photo)
            self.auto_detect_preview_image_label.image = photo

    def _confirm_auto_detect_preview(self):
            """确认当前预览结果并应用 ROI（仅投影法）。"""
            if getattr(self, "_auto_detect_square_result", None) is None:
                messagebox.showwarning("警告", "当前参数下未检测到有效旷场区域")
                return

            self.square_area = self._auto_detect_square_result
            self.arena_calibrator = None
            self.arena_corners = None

            self.save_current_roi()

            try:
                self.oft_size_cm = float(self.oft_size_var.get())
                if self.square_area:
                    self.scale_cm_per_pixel = self.oft_size_cm / self.square_area[2]
                    self.scale_var.set(f"{self.scale_cm_per_pixel:.4f}")
            except Exception:
                pass

            self.create_grid_cells()

            if getattr(self, "_auto_detect_preview_frame", None) is not None:
                annotated_frame = self.draw_grid_on_frame(self._auto_detect_preview_frame.copy())
                self.display_frame(annotated_frame)

            self.square_label.config(
                text=f"✓ 标定检测: {self.square_area[2]}px ({self.oft_size_cm}cm)",
                foreground="green"
            )
            self.status_var.set("旷场检测完成，已应用 ROI（投影法）")
            self._close_auto_detect_preview()

    def _close_auto_detect_preview(self):
            """关闭自动检测预览窗口。"""
            if getattr(self, "auto_detect_preview_window", None) and self.auto_detect_preview_window.winfo_exists():
                self.auto_detect_preview_window.destroy()
            self.auto_detect_preview_window = None
            self.auto_detect_preview_image_label = None
            self.auto_detect_preview_info = None

    def create_grid_cells(self):
            """将正方形划分为16个小格（4x4），支持透视模式和传统模式。"""
            if not self.square_area:
                return

            self.center_cells = [5, 6, 9, 10]

            if self.arena_calibrator is not None and self.arena_calibrator.M_inv is not None:
                cell_size = self.arena_size_px / 4
                self.grid_cells_corrected = []
                for row in range(4):
                    for col in range(4):
                        self.grid_cells_corrected.append(
                            (col * cell_size, row * cell_size, cell_size, cell_size))

                self.grid_cells = []
                for (cx, cy, cw, ch) in self.grid_cells_corrected:
                    corners_corrected = np.array([
                        [cx, cy], [cx + cw, cy],
                        [cx + cw, cy + ch], [cx, cy + ch]
                    ], dtype=np.float32).reshape(-1, 1, 2)
                    corners_orig = cv2.perspectiveTransform(corners_corrected, self.arena_calibrator.M_inv)
                    x_min = int(min(corners_orig[i][0][0] for i in range(4)))
                    x_max = int(max(corners_orig[i][0][0] for i in range(4)))
                    y_min = int(min(corners_orig[i][0][1] for i in range(4)))
                    y_max = int(max(corners_orig[i][0][1] for i in range(4)))
                    self.grid_cells.append((x_min, y_min, x_max - x_min, y_max - y_min))
            else:
                self.grid_cells_corrected = []
                x, y, side_length = self.square_area
                cell_size = side_length // 4
                self.grid_cells = []
                for row in range(4):
                    for col in range(4):
                        cell_x = x + col * cell_size
                        cell_y = y + row * cell_size
                        self.grid_cells.append((cell_x, cell_y, cell_size, cell_size))

    def draw_grid_on_frame(self, frame):
            """在帧上绘制网格，支持透视模式和传统模式。"""
            if self.arena_calibrator is not None and self.arena_corners is not None:
                pts = self.arena_corners.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], True, (0, 255, 0), 2)

                if self.grid_cells:
                    for i, (cx, cy, cw, ch) in enumerate(self.grid_cells):
                        color = (255, 0, 0) if i in self.center_cells else (100, 100, 100)
                        thickness = 2 if i in self.center_cells else 1
                        cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), color, thickness)

                if self.square_area:
                    x, y, side_length = self.square_area
                    center_x = x + side_length // 2
                    center_y = y + side_length // 2
                    cv2.putText(frame, "CENTER", (center_x - 50, center_y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                return frame

            if not self.square_area or not self.grid_cells:
                return frame

            x, y, side_length = self.square_area

            cv2.rectangle(frame, (x, y), (x + side_length, y + side_length),
                         (0, 255, 0), 2)

            for i, (cx, cy, cw, ch) in enumerate(self.grid_cells):
                color = (255, 0, 0) if i in self.center_cells else (100, 100, 100)
                thickness = 2 if i in self.center_cells else 1
                cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), color, thickness)

            center_x = x + side_length // 2
            center_y = y + side_length // 2
            cv2.putText(frame, "CENTER", (center_x - 50, center_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

            return frame

    def is_in_center_area(self, point):
            """判断点是否在中心四格内，支持透视模式和传统模式。"""
            if self.arena_calibrator is not None and self.arena_calibrator.M is not None:
                corrected = self.arena_calibrator.transform_point(point)
                if not self.arena_calibrator.is_inside_arena(corrected):
                    return False
                if self.grid_cells_corrected:
                    for cell_idx in self.center_cells:
                        cx, cy, cw, ch = self.grid_cells_corrected[cell_idx]
                        if cx <= corrected[0] <= cx + cw and cy <= corrected[1] <= cy + ch:
                            return True
                return False

            if not self.grid_cells or not self.center_cells:
                return False

            px, py = point
            for cell_idx in self.center_cells:
                cx, cy, cw, ch = self.grid_cells[cell_idx]
                if cx <= px <= cx + cw and cy <= py <= cy + ch:
                    return True

            return False

    def is_in_square_area(self, point):
            """判断点是否在正方形区域内，支持透视模式和传统模式。"""
            if self.arena_calibrator is not None and self.arena_calibrator.M is not None:
                corrected = self.arena_calibrator.transform_point(point)
                return self.arena_calibrator.is_inside_arena(corrected)

            if not self.square_area:
                return False

            x, y, side_length = self.square_area
            px, py = point
            return x <= px <= x + side_length and y <= py <= y + side_length

    def get_corrected_position(self, raw_position):
            """将原始像素坐标转换为透视矫正坐标。"""
            if self.arena_calibrator is not None and self.arena_calibrator.M is not None:
                return self.arena_calibrator.transform_point(raw_position)
            return raw_position

    def init_kalman(self):
            """初始化卡尔曼滤波器"""
            kf = cv2.KalmanFilter(4, 2)
            kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                           [0, 1, 0, 0]], np.float32)
            kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                          [0, 1, 0, 1],
                                          [0, 0, 1, 0],
                                          [0, 0, 0, 1]], np.float32)
            kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
            kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1
            return kf
