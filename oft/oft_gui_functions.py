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

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class GUIFunctions:

    # ==================== THEME CONSTANTS ====================
    BG_MAIN = "#1E1E2E"
    BG_CARD = "#252538"
    BG_HEADER = "#181825"
    BG_STATUS = "#181825"
    BORDER = "#33334D"
    TEXT_PRIMARY = "#CDD6F4"
    TEXT_SECONDARY = "#A6ADC8"
    TEXT_MUTED = "#585B70"
    ACCENT_BLUE = "#3B82F6"
    ACCENT_BLUE_HOVER = "#60A5FA"
    ACCENT_GREEN = "#10B981"
    ACCENT_GREEN_HOVER = "#34D399"
    ACCENT_ORANGE = "#F59E0B"
    ACCENT_RED = "#EF4444"
    BG_BUTTON = "#45475A"
    BG_BUTTON_HOVER = "#585B70"

    # ==================== MAIN UI ====================

    def setup_ui(self):
        """构建现代仪表板式主界面。"""
        self.root.configure(bg=self.BG_MAIN)
        self.main_container = tk.Frame(self.root, bg=self.BG_MAIN)
        self.main_container.pack(fill=tk.BOTH, expand=True)

        self._setup_header(self.main_container)
        self._setup_body(self.main_container)
        self._setup_status_bar()

    def _setup_header(self, parent):
        """顶部标题栏：标题、全局摘要、核心操作。"""
        header = tk.Frame(parent, bg=self.BG_HEADER, height=52)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        # 底部细边框
        border = tk.Frame(header, bg=self.BORDER, height=1)
        border.pack(side=tk.BOTTOM, fill=tk.X)

        # 左侧：标题 + 状态点
        left = tk.Frame(header, bg=self.BG_HEADER)
        left.pack(side=tk.LEFT, padx=(16, 0))

        self.header_indicator = tk.Canvas(left, width=10, height=10,
                                          bg=self.BG_HEADER, highlightthickness=0)
        self.header_indicator.pack(side=tk.LEFT, padx=(0, 10), pady=2)
        self.header_dot = self.header_indicator.create_oval(
            1, 1, 9, 9, fill=self.ACCENT_GREEN, outline="")

        tk.Label(left, text="OFT 旷场分析系统", bg=self.BG_HEADER, fg=self.TEXT_PRIMARY,
                 font=("Microsoft YaHei", 13, "bold")).pack(side=tk.LEFT)

        # 中部：全局摘要
        center = tk.Frame(header, bg=self.BG_HEADER)
        center.pack(side=tk.LEFT, padx=(28, 0))

        self.header_model_label = tk.Label(
            center, text=f"模型: {os.path.basename(self.model_path)}",
            bg=self.BG_HEADER, fg=self.TEXT_SECONDARY, font=("Microsoft YaHei", 9))
        self.header_model_label.pack(side=tk.LEFT, padx=(0, 18))

        self.header_video_label = tk.Label(
            center, text="未选择视频", bg=self.BG_HEADER, fg=self.TEXT_MUTED,
            font=("Microsoft YaHei", 9))
        self.header_video_label.pack(side=tk.LEFT)

        # 右侧：核心操作
        right = tk.Frame(header, bg=self.BG_HEADER)
        right.pack(side=tk.RIGHT, padx=(0, 16))

        select_video_btn = tk.Button(right, text="选择视频", command=self.select_multiple_videos,
                                     bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                                     font=("Microsoft YaHei", 9), cursor="hand2", padx=14, pady=5)
        select_video_btn.pack(side=tk.LEFT, padx=(0, 8))
        self._style_button(select_video_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        select_model_btn = tk.Button(right, text="选择模型", command=self.select_model,
                                     bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                                     font=("Microsoft YaHei", 9), cursor="hand2", padx=14, pady=5)
        select_model_btn.pack(side=tk.LEFT, padx=(0, 8))
        self._style_button(select_model_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        self.start_analysis_btn = tk.Button(right, text="▶ 开始分析", command=self.start_analysis,
                                            bg=self.ACCENT_BLUE, fg="white", relief="flat",
                                            font=("Microsoft YaHei", 9, "bold"),
                                            cursor="hand2", padx=18, pady=5)
        self.start_analysis_btn.pack(side=tk.LEFT)
        self._style_button(self.start_analysis_btn, self.ACCENT_BLUE, self.ACCENT_BLUE_HOVER)

    def _setup_body(self, parent):
        """主体：左侧控制面板 + 右侧主视图。"""
        body = tk.Frame(parent, bg=self.BG_MAIN)
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))
        self._setup_left_panel(body)
        self._setup_right_panel(body)

    # ==================== LEFT PANEL ====================

    def _setup_left_panel(self, parent):
        """左侧 380px 控制面板，紧凑卡片布局。"""
        left_frame = tk.Frame(parent, bg=self.BG_MAIN, width=380)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left_frame.pack_propagate(False)

        container = tk.Frame(left_frame, bg=self.BG_MAIN)
        container.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(container, bg=self.BG_MAIN, highlightthickness=0)
        scrollbar = tk.Scrollbar(container, orient="vertical", command=canvas.yview,
                                 bg=self.BG_CARD, troughcolor=self.BG_MAIN)
        self.control_frame = tk.Frame(canvas, bg=self.BG_MAIN)
        self.control_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        window_id = canvas.create_window((0, 0), window=self.control_frame, anchor="nw")

        def _on_canvas_configure(event):
            try:
                canvas.itemconfigure(window_id, width=event.width)
            except Exception:
                pass

        canvas.bind("<Configure>", _on_canvas_configure)
        canvas.configure(yscrollcommand=scrollbar.set)

        def _on_mousewheel(event):
            try:
                if event.delta:
                    canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
                else:
                    canvas.yview_scroll(-1, "units")
            except Exception:
                pass

        def _bind_mousewheel(_event=None):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def _unbind_mousewheel(_event=None):
            canvas.unbind_all("<MouseWheel>")

        canvas.bind("<Enter>", _bind_mousewheel)
        canvas.bind("<Leave>", _unbind_mousewheel)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self._build_source_card(self.control_frame)
        self._build_roi_card(self.control_frame)
        self._build_params_card(self.control_frame)
        self._build_event_card(self.control_frame)
        self._build_heatmap_card(self.control_frame)
        self._build_control_card(self.control_frame)

    def _create_card(self, parent, title):
        """创建统一风格的卡片。"""
        outer = tk.Frame(parent, bg=self.BORDER, highlightthickness=0)
        inner = tk.Frame(outer, bg=self.BG_CARD, highlightthickness=0)
        inner.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        if title:
            title_row = tk.Frame(inner, bg=self.BG_CARD)
            title_row.pack(fill=tk.X, padx=12, pady=(8, 4))
            tk.Label(title_row, text=title, bg=self.BG_CARD, fg=self.TEXT_PRIMARY,
                     font=("Microsoft YaHei", 10, "bold"), anchor="w").pack(side=tk.LEFT)
            sep = tk.Frame(inner, bg=self.BORDER, height=1)
            sep.pack(fill=tk.X, padx=12, pady=(0, 6))
        return outer, inner

    def _style_button(self, btn, base_color, hover_color, text_color="white", font_size=9):
        """为按钮添加悬停高亮效果。"""
        btn.configure(bg=base_color, fg=text_color, relief="flat",
                      font=("Microsoft YaHei", font_size), cursor="hand2",
                      activebackground=hover_color, activeforeground=text_color)
        btn.bind("<Enter>", lambda e: btn.configure(bg=hover_color))
        btn.bind("<Leave>", lambda e: btn.configure(bg=base_color))

    def _dark_entry(self, parent, textvariable, width=10):
        """深色主题输入框。"""
        entry = tk.Entry(parent, textvariable=textvariable, width=width,
                         bg="#313244", fg=self.TEXT_PRIMARY, insertbackground=self.TEXT_PRIMARY,
                         relief="flat", font=("Microsoft YaHei", 9))
        return entry

    def _dark_label(self, parent, text, fg=TEXT_SECONDARY, font_size=9, **kwargs):
        """深色主题标签。"""
        return tk.Label(parent, text=text, bg=self.BG_CARD, fg=fg,
                        font=("Microsoft YaHei", font_size), **kwargs)

    def _build_source_card(self, parent):
        """卡片1：源与模型（合并原模型信息+文件管理核心部分）。"""
        outer, inner = self._create_card(parent, "源与模型")
        outer.pack(fill=tk.X, pady=(0, 5), padx=2)

        # 模型状态行
        model_row = tk.Frame(inner, bg=self.BG_CARD)
        model_row.pack(fill=tk.X, padx=12, pady=(2, 6))

        self.model_indicator_canvas = tk.Canvas(model_row, width=12, height=12,
                                                bg=self.BG_CARD, highlightthickness=0)
        self.model_indicator_canvas.pack(side=tk.LEFT, padx=(0, 8))
        self.model_indicator_dot = self.model_indicator_canvas.create_oval(
            1, 1, 11, 11, fill=self.ACCENT_GREEN, outline="")

        model_name = os.path.basename(self.model_path)
        self.model_name_label = tk.Label(model_row, text=model_name, bg=self.BG_CARD,
                                         fg=self.ACCENT_GREEN, font=("Microsoft YaHei", 9, "bold"),
                                         anchor="w")
        self.model_name_label.pack(side=tk.LEFT, fill=tk.X)

        self.model_status_label = tk.Label(inner, text="模型已就绪", bg=self.BG_CARD,
                                           fg=self.TEXT_SECONDARY, font=("Microsoft YaHei", 8),
                                           anchor="w")
        self.model_status_label.pack(fill=tk.X, padx=12, pady=(0, 2))

        # 视频选择 + 导航
        file_row = tk.Frame(inner, bg=self.BG_CARD)
        file_row.pack(fill=tk.X, padx=12, pady=2)

        select_btn = tk.Button(file_row, text="选择视频", command=self.select_multiple_videos,
                               bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                               font=("Microsoft YaHei", 9), cursor="hand2", padx=12, pady=4)
        select_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._style_button(select_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        nav_frame = tk.Frame(file_row, bg=self.BG_CARD)
        nav_frame.pack(side=tk.RIGHT, padx=(8, 0))
        prev_btn = tk.Button(nav_frame, text="◀", command=self.prev_video,
                             bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                             font=("Microsoft YaHei", 8), cursor="hand2", width=3, pady=4)
        prev_btn.pack(side=tk.LEFT, padx=(0, 4))
        self._style_button(prev_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)
        next_btn = tk.Button(nav_frame, text="▶", command=self.next_video,
                             bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                             font=("Microsoft YaHei", 8), cursor="hand2", width=3, pady=4)
        next_btn.pack(side=tk.LEFT)
        self._style_button(next_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        # 文件状态
        self.file_label = tk.Label(inner, text="未选择文件", bg=self.BG_CARD,
                                   fg=self.ACCENT_RED, font=("Microsoft YaHei", 9), anchor="w")
        self.file_label.pack(fill=tk.X, padx=12, pady=(6, 0))

        self.file_count_label = tk.Label(inner, text="", bg=self.BG_CARD,
                                         fg=self.TEXT_MUTED, font=("Microsoft YaHei", 8), anchor="w")
        self.file_count_label.pack(fill=tk.X, padx=12, pady=(0, 6))

    def _build_roi_card(self, parent):
        """卡片2：ROI 设置。"""
        outer, inner = self._create_card(parent, "ROI 设置")
        outer.pack(fill=tk.X, pady=(0, 5), padx=2)

        # 缩略图
        self.roi_thumbnail_label = tk.Label(inner, text="预览缩略图", bg="#11111B",
                                            fg=self.TEXT_MUTED, font=("Microsoft YaHei", 9),
                                            width=44, height=1)
        self.roi_thumbnail_label.pack(fill=tk.X, padx=12, pady=(3, 3))

        # 操作按钮
        btn_row1 = tk.Frame(inner, bg=self.BG_CARD)
        btn_row1.pack(fill=tk.X, padx=12, pady=2)
        auto_btn = tk.Button(btn_row1, text="🔍 自动检测", command=self.auto_detect_square,
                             bg=self.ACCENT_BLUE, fg="white", relief="flat",
                             font=("Microsoft YaHei", 9), cursor="hand2", padx=8, pady=4)
        auto_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._style_button(auto_btn, self.ACCENT_BLUE, self.ACCENT_BLUE_HOVER)

        manual_btn = tk.Button(btn_row1, text="✏ 手动绘制", command=self.start_manual_draw,
                               bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                               font=("Microsoft YaHei", 9), cursor="hand2", padx=8, pady=4)
        manual_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(8, 0))
        self._style_button(manual_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        apply_btn = tk.Button(inner, text="Apply ROI to All", command=self.apply_roi_to_all_videos,
                              bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                              font=("Microsoft YaHei", 9), cursor="hand2", padx=12, pady=3)
        apply_btn.pack(fill=tk.X, padx=12, pady=(4, 4))
        self._style_button(apply_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        # ROI 状态 + 比例尺
        status_row = tk.Frame(inner, bg=self.BG_CARD)
        status_row.pack(fill=tk.X, padx=12, pady=(2, 2))
        self.square_label = tk.Label(status_row, text="未检测正方形区域", bg=self.BG_CARD,
                                     fg=self.ACCENT_RED, font=("Microsoft YaHei", 9), anchor="w")
        self.square_label.pack(side=tk.LEFT)

        scale_row = tk.Frame(inner, bg=self.BG_CARD)
        scale_row.pack(fill=tk.X, padx=12, pady=(0, 6))
        tk.Label(scale_row, text="比例尺:", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                 font=("Microsoft YaHei", 8)).pack(side=tk.LEFT)
        self.scale_var = tk.StringVar(value="未计算")
        tk.Label(scale_row, textvariable=self.scale_var, bg=self.BG_CARD, fg=self.ACCENT_BLUE,
                 font=("Microsoft YaHei", 8, "bold")).pack(side=tk.LEFT, padx=(4, 0))

    def _build_params_card(self, parent):
        """卡片3：分析参数（紧凑双列布局）。"""
        outer, inner = self._create_card(parent, "分析参数")
        outer.pack(fill=tk.X, pady=(0, 5), padx=2)

        # 置信度
        conf_row = tk.Frame(inner, bg=self.BG_CARD)
        conf_row.pack(fill=tk.X, padx=12, pady=(2, 0))
        tk.Label(conf_row, text="置信度阈值", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                 font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        self.conf_value_label = tk.Label(conf_row, text=f"{self.conf_threshold:.2f}",
                                         bg=self.BG_CARD, fg=self.TEXT_PRIMARY,
                                         font=("Microsoft YaHei", 9, "bold"))
        self.conf_value_label.pack(side=tk.RIGHT)

        self.conf_scale = tk.Scale(inner, from_=0.01, to=1.0, orient=tk.HORIZONTAL,
                                   bg=self.BG_CARD, fg=self.TEXT_PRIMARY, troughcolor=self.BG_BUTTON,
                                   highlightthickness=0, length=280, resolution=0.01,
                                   font=("Microsoft YaHei", 8), sliderlength=16, width=8)
        self.conf_scale.set(self.conf_threshold)
        self.conf_scale.pack(fill=tk.X, padx=12, pady=(0, 2))
        self.conf_scale.configure(command=self.update_conf_label)

        # 旷场箱尺寸 + 分析时间段（双列）
        grid = tk.Frame(inner, bg=self.BG_CARD)
        grid.pack(fill=tk.X, padx=12, pady=1)
        grid.grid_columnconfigure(0, weight=1)
        grid.grid_columnconfigure(1, weight=1)

        # 左：旷场箱尺寸
        size_cell = tk.Frame(grid, bg=self.BG_CARD)
        size_cell.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(size_cell, text="旷场箱尺寸(cm)", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                 font=("Microsoft YaHei", 8), anchor="w").pack(anchor=tk.W)
        self.oft_size_var = tk.StringVar(value="40.0")
        self._dark_entry(size_cell, self.oft_size_var, width=10).pack(anchor=tk.W, pady=(2, 0))

        # 右：时间段起止
        time_cell = tk.Frame(grid, bg=self.BG_CARD)
        time_cell.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(time_cell, text="分析时段(0=不限)", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                 font=("Microsoft YaHei", 8), anchor="w").pack(anchor=tk.W)
        range_row = tk.Frame(time_cell, bg=self.BG_CARD)
        range_row.pack(anchor=tk.W, pady=(2, 0))
        tk.Label(range_row, text="起", bg=self.BG_CARD, fg=self.TEXT_MUTED,
                 font=("Microsoft YaHei", 8)).pack(side=tk.LEFT)
        self.analyze_start_var = tk.StringVar(value="0")
        self._dark_entry(range_row, self.analyze_start_var, width=7).pack(side=tk.LEFT, padx=(2, 6))
        tk.Label(range_row, text="止", bg=self.BG_CARD, fg=self.TEXT_MUTED,
                 font=("Microsoft YaHei", 8)).pack(side=tk.LEFT)
        self.analyze_end_var = tk.StringVar(value="0")
        self._dark_entry(range_row, self.analyze_end_var, width=7).pack(side=tk.LEFT, padx=(2, 0))

        tk.Label(inner, text="格式: 秒 / mm:ss / hh:mm:ss", bg=self.BG_CARD, fg=self.TEXT_MUTED,
                 font=("Microsoft YaHei", 7), anchor="w").pack(fill=tk.X, padx=12, pady=(0, 2))

        # 分段分析
        interval_row = tk.Frame(inner, bg=self.BG_CARD)
        interval_row.pack(fill=tk.X, padx=12, pady=(2, 2))
        cb = tk.Checkbutton(interval_row, text="分段分析", variable=self.enable_interval_analysis,
                            bg=self.BG_CARD, fg=self.TEXT_SECONDARY, selectcolor="#313244",
                            activebackground=self.BG_CARD, activeforeground=self.TEXT_PRIMARY,
                            font=("Microsoft YaHei", 9))
        cb.pack(side=tk.LEFT)
        tk.Label(interval_row, text="时长:", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                 font=("Microsoft YaHei", 9)).pack(side=tk.LEFT, padx=(8, 2))
        self.interval_duration_var = tk.StringVar(value="30")
        self._dark_entry(interval_row, self.interval_duration_var, width=7).pack(side=tk.LEFT)

        # 速度分布
        speed_outer = tk.Frame(inner, bg=self.BORDER)
        speed_inner = tk.Frame(speed_outer, bg=self.BG_CARD)
        speed_inner.pack(fill=tk.X, padx=1, pady=1)
        speed_outer.pack(fill=tk.X, padx=12, pady=(3, 3))

        cb2 = tk.Checkbutton(speed_inner, text="生成速度频率分布图",
                             variable=self.enable_speed_histogram,
                             bg=self.BG_CARD, fg=self.TEXT_SECONDARY, selectcolor="#313244",
                             activebackground=self.BG_CARD, activeforeground=self.TEXT_PRIMARY,
                             font=("Microsoft YaHei", 9))
        cb2.pack(anchor=tk.W, padx=8, pady=(3, 2))

        self.speed_detail_frame = tk.Frame(speed_inner, bg=self.BG_CARD)
        self.speed_detail_frame.pack(fill=tk.X, padx=8, pady=(0, 4))

        speed_grid = tk.Frame(self.speed_detail_frame, bg=self.BG_CARD)
        speed_grid.pack(anchor=tk.W, pady=1, fill=tk.X)
        tk.Label(speed_grid, text="最小", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                 font=("Microsoft YaHei", 8)).grid(row=0, column=0, sticky="w")
        self.speed_hist_min_var = tk.StringVar(value="0")
        self._dark_entry(speed_grid, self.speed_hist_min_var, width=6).grid(row=0, column=1, padx=(4, 8))
        tk.Label(speed_grid, text="最大", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                 font=("Microsoft YaHei", 8)).grid(row=0, column=2, sticky="w")
        self.speed_hist_max_var = tk.StringVar(value="30")
        self._dark_entry(speed_grid, self.speed_hist_max_var, width=6).grid(row=0, column=3, padx=(4, 8))
        tk.Label(speed_grid, text="分箱", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                 font=("Microsoft YaHei", 8)).grid(row=0, column=4, sticky="w")
        self.speed_hist_bin_var = tk.StringVar(value="5")
        self._dark_entry(speed_grid, self.speed_hist_bin_var, width=6).grid(row=0, column=5, padx=(4, 0))

        cb3 = tk.Checkbutton(self.speed_detail_frame, text="导出速度分布Excel",
                             variable=self.export_speed_distribution_excel,
                             bg=self.BG_CARD, fg=self.TEXT_SECONDARY, selectcolor="#313244",
                             activebackground=self.BG_CARD, activeforeground=self.TEXT_PRIMARY,
                             font=("Microsoft YaHei", 9))
        cb3.pack(anchor=tk.W, pady=(2, 0))

        self._toggle_speed_detail()
        self.enable_speed_histogram.trace_add("write", lambda *args: self._toggle_speed_detail())

    def _build_event_card(self, parent):
        """卡片4：Event 配置（可折叠展开）。"""
        outer, inner = self._create_card(parent, "Event 分段配置")
        outer.pack(fill=tk.X, pady=(0, 5), padx=2)

        cb = tk.Checkbutton(inner, text="按 Event CSV 分段分析",
                            variable=self.enable_event_segment_analysis,
                            bg=self.BG_CARD, fg=self.TEXT_SECONDARY, selectcolor="#313244",
                            activebackground=self.BG_CARD, activeforeground=self.TEXT_PRIMARY,
                            font=("Microsoft YaHei", 9))
        cb.pack(anchor=tk.W, padx=12, pady=(2, 4))

        self.event_detail_frame = tk.Frame(inner, bg=self.BG_CARD)
        self.event_detail_frame.pack(fill=tk.X, padx=12, pady=(0, 6))

        btn_row = tk.Frame(self.event_detail_frame, bg=self.BG_CARD)
        btn_row.pack(fill=tk.X, pady=2)
        evt_btn = tk.Button(btn_row, text="选择Event", command=self.select_event_csv_for_current_video,
                            bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                            font=("Microsoft YaHei", 8), cursor="hand2", padx=10, pady=3)
        evt_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._style_button(evt_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)
        cam_btn = tk.Button(btn_row, text="选择CamTS", command=self.select_cam_timestamp_csv_for_current_video,
                            bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                            font=("Microsoft YaHei", 8), cursor="hand2", padx=10, pady=3)
        cam_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(8, 0))
        self._style_button(cam_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        auto_btn = tk.Button(self.event_detail_frame, text="自动匹配Event文件",
                             command=self.auto_match_event_files_for_current_video,
                             bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                             font=("Microsoft YaHei", 8), cursor="hand2", padx=12, pady=3)
        auto_btn.pack(fill=tk.X, pady=(6, 4))
        self._style_button(auto_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        self.event_file_label = tk.Label(self.event_detail_frame, text="Event: 未配置\nCamTS: 未配置",
                                         bg=self.BG_CARD, fg=self.TEXT_MUTED,
                                         font=("Microsoft YaHei", 8), anchor=tk.W, justify=tk.LEFT)
        self.event_file_label.pack(fill=tk.X, pady=(2, 0))

        # 根据开关初始显示/隐藏详情
        self._toggle_event_detail()
        self.enable_event_segment_analysis.trace_add("write",
                                                      lambda *args: self._toggle_event_detail())

    def _toggle_event_detail(self):
        """切换 Event 详情区域的显示。"""
        if self.enable_event_segment_analysis.get():
            self.event_detail_frame.pack(fill=tk.X, padx=12, pady=(0, 6))
        else:
            self.event_detail_frame.pack_forget()

    def _build_heatmap_card(self, parent):
            """卡片：热力图配置。"""
            outer, inner = self._create_card(parent, "热力图配置")
            outer.pack(fill=tk.X, pady=(0, 5), padx=2)

            cb = tk.Checkbutton(inner, text="生成空间密度热力图",
                                variable=self.enable_heatmap,
                                bg=self.BG_CARD, fg=self.TEXT_SECONDARY, selectcolor="#313244",
                                activebackground=self.BG_CARD, activeforeground=self.TEXT_PRIMARY,
                                font=("Microsoft YaHei", 9))
            cb.pack(anchor=tk.W, padx=12, pady=(2, 4))

            self.heatmap_detail_frame = tk.Frame(inner, bg=self.BG_CARD)
            self.heatmap_detail_frame.pack(fill=tk.X, padx=12, pady=(0, 6))

            cmap_row = tk.Frame(self.heatmap_detail_frame, bg=self.BG_CARD)
            cmap_row.pack(fill=tk.X, pady=2)
            tk.Label(cmap_row, text="Colormap:", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                     font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
            cmap_combo = ttk.Combobox(cmap_row, textvariable=self.heatmap_colormap_var,
                                      values=["viridis", "plasma", "inferno", "magma", "hot", "jet"],
                                      state="readonly", width=12)
            cmap_combo.pack(side=tk.LEFT, padx=(6, 0))
            self.heatmap_colormap_var.trace_add("write", lambda *args: self._on_heatmap_param_change())

            sigma_row = tk.Frame(self.heatmap_detail_frame, bg=self.BG_CARD)
            sigma_row.pack(fill=tk.X, pady=(4, 2))
            tk.Label(sigma_row, text="Gaussian σ:", bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                     font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
            self.heatmap_sigma_label = tk.Label(sigma_row, text=self.heatmap_sigma_var.get(),
                                                bg=self.BG_CARD, fg=self.TEXT_PRIMARY,
                                                font=("Microsoft YaHei", 9, "bold"))
            self.heatmap_sigma_label.pack(side=tk.RIGHT)
            sigma_scale = tk.Scale(self.heatmap_detail_frame, from_=1, to=20, orient=tk.HORIZONTAL,
                                   variable=self.heatmap_sigma_var, bg=self.BG_CARD, fg=self.TEXT_PRIMARY,
                                   troughcolor=self.BG_BUTTON, highlightthickness=0, length=280,
                                   resolution=1, font=("Microsoft YaHei", 8), sliderlength=16, width=8,
                                   command=self._update_heatmap_sigma_label)
            sigma_scale.pack(fill=tk.X, pady=(0, 2))

            self._toggle_heatmap_detail()
            self.enable_heatmap.trace_add("write", lambda *args: self._toggle_heatmap_detail())

    def _update_heatmap_sigma_label(self, value):
            """更新 sigma 标签并触发热力图刷新。"""
            if hasattr(self, 'heatmap_sigma_label'):
                self.heatmap_sigma_label.config(text=value)
            self._on_heatmap_param_change()

    def _on_heatmap_param_change(self):
            """colormap/sigma 变更时重新生成热力图预览。"""
            if hasattr(self, 'refresh_heatmap'):
                self.refresh_heatmap()

    def _toggle_heatmap_detail(self):
            """切换热力图详情区域的显示。"""
            if self.enable_heatmap.get():
                self.heatmap_detail_frame.pack(fill=tk.X, padx=12, pady=(0, 6))
            else:
                self.heatmap_detail_frame.pack_forget()

    def _toggle_speed_detail(self):
        """切换速度分布详情区域的显示。"""
        if self.enable_speed_histogram.get():
            self.speed_detail_frame.pack(fill=tk.X, padx=8, pady=(0, 4))
        else:
            self.speed_detail_frame.pack_forget()

    def _build_control_card(self, parent):
        """卡片5：控制操作。"""
        outer, inner = self._create_card(parent, "控制操作")
        outer.pack(fill=tk.X, pady=(0, 5), padx=2)

        btn_row = tk.Frame(inner, bg=self.BG_CARD)
        btn_row.pack(fill=tk.X, padx=12, pady=(2, 2))
        self.pause_btn = tk.Button(btn_row, text="⏸ 暂停", command=self.toggle_pause,
                                   bg=self.BG_BUTTON, fg=self.TEXT_PRIMARY, relief="flat",
                                   font=("Microsoft YaHei", 9), cursor="hand2", padx=12, pady=5)
        self.pause_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self._style_button(self.pause_btn, self.BG_BUTTON, self.BG_BUTTON_HOVER)

        self.stop_btn = tk.Button(btn_row, text="⏹ 停止", command=self.stop_detection,
                                  bg=self.ACCENT_RED, fg="white", relief="flat",
                                  font=("Microsoft YaHei", 9), cursor="hand2", padx=12, pady=5)
        self.stop_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(6, 0))
        self._style_button(self.stop_btn, self.ACCENT_RED, "#F87171")

        self.progress_canvas = tk.Canvas(inner, bg="#313244", height=12,
                                         highlightthickness=0)
        self.progress_canvas.pack(fill=tk.X, padx=12, pady=(4, 0))
        self.progress_bar_id = self.progress_canvas.create_rectangle(
            0, 0, 0, 12, fill=self.ACCENT_BLUE, outline="")

        self.progress_label = tk.Label(inner, text="就绪", bg=self.BG_CARD,
                                       fg=self.TEXT_SECONDARY, font=("Microsoft YaHei", 8), anchor="w")
        self.progress_label.pack(fill=tk.X, padx=12, pady=(1, 4))

    def _build_right_stats_bar(self, parent):
        """右侧实时统计条（水平 4 指标）。"""
        outer, inner = self._create_card(parent, None)
        outer.pack(fill=tk.X, pady=(0, 8))

        stats = [
            ("总距离 (cm)", self.ACCENT_BLUE),
            ("中心距离 (cm)", self.ACCENT_GREEN),
            ("中心时间 (s)", self.ACCENT_ORANGE),
            ("轨迹点数", "#8B5CF6"),
        ]
        self.stats_value_labels = {}
        self.stats_bar_canvases = {}

        for idx, (label_text, color) in enumerate(stats):
            cell = tk.Frame(inner, bg=self.BG_CARD)
            cell.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0 if idx == 0 else 8, 0))

            tk.Label(cell, text=label_text, bg=self.BG_CARD, fg=self.TEXT_SECONDARY,
                     font=("Microsoft YaHei", 8), anchor="w").pack(anchor=tk.W)
            val_label = tk.Label(cell, text="0.00", bg=self.BG_CARD, fg=color,
                                 font=("Microsoft YaHei", 14, "bold"), anchor="w")
            val_label.pack(anchor=tk.W, pady=(1, 3))
            self.stats_value_labels[label_text] = val_label

            bar_canvas = tk.Canvas(cell, bg="#313244", height=3, highlightthickness=0)
            bar_canvas.pack(fill=tk.X)
            bar_id = bar_canvas.create_rectangle(0, 0, 0, 3, fill=color, outline="")
            self.stats_bar_canvases[label_text] = (bar_canvas, bar_id)

    # ==================== RIGHT PANEL ====================

    def _setup_right_panel(self, parent):
        """右侧主视图：视频画布 + 结果标签页。"""
        right_frame = tk.Frame(parent, bg=self.BG_MAIN)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 视频区
        video_outer, video_inner = self._create_card(right_frame, None)
        video_outer.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        self.canvas = tk.Canvas(video_inner, bg="#11111B", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.idle_hint_id = self.canvas.create_text(
            500, 350, text="请选择视频文件并检测区域以开始分析",
            fill=self.TEXT_MUTED, font=("Microsoft YaHei", 14), justify=tk.CENTER, tags="idle_hint")

        # 实时统计条
        self._build_right_stats_bar(right_frame)

        # 结果标签页
        tab_outer, tab_inner = self._create_card(right_frame, None)
        tab_outer.pack(fill=tk.X, pady=(0, 0))
        tab_outer.configure(height=220)

        style = ttk.Style()
        style.configure("Dark.TNotebook", background=self.BG_CARD, borderwidth=0)
        style.configure("Dark.TNotebook.Tab", background="#313244", foreground=self.TEXT_PRIMARY,
                        padding=[14, 5], font=("Microsoft YaHei", 9))
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", self.BG_CARD)],
                  foreground=[("selected", self.TEXT_PRIMARY)])

        self.right_tabs = ttk.Notebook(tab_inner, style="Dark.TNotebook")
        self.right_tabs.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.tab_trajectory = tk.Frame(self.right_tabs, bg=self.BG_CARD)
        self.right_tabs.add(self.tab_trajectory, text="轨迹图")
        self.traj_canvas = tk.Canvas(self.tab_trajectory, bg=self.BG_MAIN, highlightthickness=0)
        self.traj_canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.traj_canvas.create_text(200, 80, text="分析完成后显示轨迹图",
                                     fill=self.TEXT_MUTED, font=("Microsoft YaHei", 11))

        self.tab_stats = tk.Frame(self.right_tabs, bg=self.BG_CARD)
        self.right_tabs.add(self.tab_stats, text="统计图表")
        self.stats_chart_canvas = tk.Canvas(self.tab_stats, bg=self.BG_MAIN, highlightthickness=0)
        self.stats_chart_canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.stats_chart_canvas.create_text(200, 80, text="分析完成后显示统计图表",
                                            fill=self.TEXT_MUTED, font=("Microsoft YaHei", 11))

        self.tab_data = tk.Frame(self.right_tabs, bg=self.BG_CARD)
        self.right_tabs.add(self.tab_data, text="数据表")
        columns = ("frame", "time", "x", "y", "center", "resting")
        self.data_tree = ttk.Treeview(self.tab_data, columns=columns, show="headings", height=8)
        self.data_tree.heading("frame", text="帧号")
        self.data_tree.heading("time", text="时间(s)")
        self.data_tree.heading("x", text="X")
        self.data_tree.heading("y", text="Y")
        self.data_tree.heading("center", text="中心区")
        self.data_tree.heading("resting", text="静止")
        self.data_tree.column("frame", width=55)
        self.data_tree.column("time", width=65)
        self.data_tree.column("x", width=55)
        self.data_tree.column("y", width=55)
        self.data_tree.column("center", width=55)
        self.data_tree.column("resting", width=50)
        style.configure("Treeview", background="#313244", foreground=self.TEXT_PRIMARY,
                        fieldbackground="#313244", borderwidth=0)
        style.configure("Treeview.Heading", background=self.BG_BUTTON, foreground=self.TEXT_PRIMARY,
                        font=("Microsoft YaHei", 8))
        style.map("Treeview", background=[("selected", self.ACCENT_BLUE)])
        self.data_tree.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.tab_heatmap = tk.Frame(self.right_tabs, bg=self.BG_CARD)
        self.right_tabs.add(self.tab_heatmap, text="热力图")
        self.heatmap_canvas = tk.Canvas(self.tab_heatmap, bg=self.BG_MAIN, highlightthickness=0)
        self.heatmap_canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.heatmap_canvas.create_text(200, 80, text="分析完成后显示热力图",
                                        fill=self.TEXT_MUTED, font=("Microsoft YaHei", 11))

    # ==================== STATUS BAR ====================

    def _setup_status_bar(self):
        """底部状态栏。"""
        self.status_frame = tk.Frame(self.root, bg=self.BG_STATUS, height=30)
        self.status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.status_frame.pack_propagate(False)

        left_section = tk.Frame(self.status_frame, bg=self.BG_STATUS)
        left_section.pack(side=tk.LEFT, padx=(12, 0))

        self.status_indicator = tk.Canvas(left_section, width=10, height=10,
                                          bg=self.BG_STATUS, highlightthickness=0)
        self.status_indicator.pack(side=tk.LEFT, padx=(0, 6))
        self.pulse_circle = self.status_indicator.create_oval(
            1, 1, 9, 9, fill=self.ACCENT_GREEN, outline="")

        self.status_text = tk.Label(left_section, text="就绪", bg=self.BG_STATUS,
                                    fg=self.TEXT_SECONDARY, font=("Microsoft YaHei", 9))
        self.status_text.pack(side=tk.LEFT)

        right_section = tk.Frame(self.status_frame, bg=self.BG_STATUS)
        right_section.pack(side=tk.RIGHT, padx=(0, 12))

        self.status_video_label = tk.Label(right_section, text="", bg=self.BG_STATUS,
                                           fg=self.TEXT_MUTED, font=("Microsoft YaHei", 9))
        self.status_video_label.pack(side=tk.LEFT, padx=(0, 16))
        self.status_fps_label = tk.Label(right_section, text="", bg=self.BG_STATUS,
                                         fg=self.TEXT_MUTED, font=("Microsoft YaHei", 9))
        self.status_fps_label.pack(side=tk.LEFT, padx=(0, 16))
        self.status_progress_label = tk.Label(right_section, text="", bg=self.BG_STATUS,
                                              fg=self.TEXT_MUTED, font=("Microsoft YaHei", 9))
        self.status_progress_label.pack(side=tk.LEFT, padx=(0, 16))
        self.status_mem_label = tk.Label(right_section, text="", bg=self.BG_STATUS,
                                         fg=self.TEXT_MUTED, font=("Microsoft YaHei", 9))
        self.status_mem_label.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="就绪")
        self.info_var = tk.StringVar(value="")

        self._start_pulse()

    def _start_pulse(self):
        """启动状态指示器脉冲动画。"""
        if self.pulse_job_id:
            self.root.after_cancel(self.pulse_job_id)
        self.pulse_phase = 0
        self._pulse_step()

    def _pulse_step(self):
        """脉冲动画步进。"""
        if not hasattr(self, 'status_indicator') or not self.status_indicator.winfo_exists():
            return
        import math
        alpha = 0.35 + 0.65 * (math.sin(self.pulse_phase * math.pi / 180) ** 2)
        r = int(16 * alpha + 24 * (1 - alpha))
        g = int(185 * alpha + 24 * (1 - alpha))
        b = int(129 * alpha + 37 * (1 - alpha))
        color = f"#{r:02x}{g:02x}{b:02x}"
        self.status_indicator.itemconfig(self.pulse_circle, fill=color)
        self.pulse_phase = (self.pulse_phase + 5) % 360
        self.pulse_job_id = self.root.after(50, self._pulse_step)

    def _update_heatmap_tab(self, fig):
            """将热力图 Figure 嵌入右侧 Tab。"""
            for widget in self.tab_heatmap.winfo_children():
                widget.destroy()
            canvas = FigureCanvasTkAgg(fig, master=self.tab_heatmap)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ==================== BUSINESS LOGIC METHODS ====================

    def load_model(self):
            """加载YOLO模型。"""
            try:
                self.status_var.set("正在加载模型...")
                self.root.update()

                self.model = YOLO(self.model_path)
                model_name = os.path.basename(self.model_path)

                if hasattr(self, 'model_name_label') and self.model_name_label:
                    self.model_name_label.config(text=model_name, fg="#10B981")
                if hasattr(self, 'header_model_label') and self.header_model_label:
                    self.header_model_label.config(text=f"模型: {model_name}", fg=self.TEXT_SECONDARY)
                if hasattr(self, 'model_indicator_canvas') and self.model_indicator_canvas:
                    self.model_indicator_canvas.itemconfig(self.model_indicator_dot, fill="#10B981")
                if hasattr(self, 'header_indicator') and self.header_indicator:
                    self.header_indicator.itemconfig(self.header_dot, fill="#10B981")
                if hasattr(self, 'model_status_label') and self.model_status_label:
                    self.model_status_label.config(text="模型已就绪")

                self.status_var.set(f"模型加载成功: {model_name}")

            except Exception as e:
                messagebox.showerror("错误", f"模型加载失败:\n{str(e)}")
                self.status_var.set("模型加载失败")
                if hasattr(self, 'model_indicator_canvas') and self.model_indicator_canvas:
                    self.model_indicator_canvas.itemconfig(self.model_indicator_dot, fill="#EF4444")
                if hasattr(self, 'header_indicator') and self.header_indicator:
                    self.header_indicator.itemconfig(self.header_dot, fill=self.ACCENT_RED)
                if hasattr(self, 'model_status_label') and self.model_status_label:
                    self.model_status_label.config(text="加载失败")
                if hasattr(self, 'header_model_label') and self.header_model_label:
                    self.header_model_label.config(text="模型: 加载失败", fg=self.ACCENT_RED)

    def select_model(self):
            """选择模型文件。"""
            file_path = filedialog.askopenfilename(
                title="选择YOLO模型文件",
                filetypes=[("PyTorch模型", "*.pt"), ("所有文件", "*.*")]
            )
            if file_path:
                self.model_path = file_path
                self.load_model()

    def select_video(self):
            """选择单个视频文件。"""
            file_path = filedialog.askopenfilename(
                title="选择视频文件",
                filetypes=[
                    ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
                    ("所有文件", "*.*")
                ]
            )
            if file_path:
                self.video_files = [file_path]
                self.current_video_index = 0
                video_name = os.path.basename(file_path)
                self.file_label.config(text=f"✓ {video_name}", fg="#10B981")
                if hasattr(self, 'header_video_label') and self.header_video_label:
                    self.header_video_label.config(text=f"视频: {video_name}", fg=self.TEXT_SECONDARY)
                self.status_var.set(f"视频已选择: {video_name}")
                self.get_video_info()
                self._auto_match_event_files_for_video(file_path)
                self.update_video_navigation()

    def select_multiple_videos(self):
            """选择多个视频文件（分批合并去重）。"""
            collected = []
            while True:
                file_paths = filedialog.askopenfilenames(
                    title="选择多个视频文件（可在多个文件夹中分批选择）",
                    filetypes=[
                        ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
                        ("所有文件", "*.*")
                    ]
                )
                if file_paths:
                    collected.extend(list(file_paths))
                    cont = messagebox.askyesno(
                        "继续选择",
                        "是否继续从其他文件夹添加视频？\n选择是继续选择，选择否结束并使用已选文件。"
                    )
                    if not cont:
                        break
                else:
                    break

            if not collected:
                return

            unique_paths = []
            seen = set()
            for p in collected:
                if p not in seen:
                    seen.add(p)
                    unique_paths.append(p)

            self.video_files = unique_paths
            self.current_video_index = 0
            self.video_path = self.video_files[0]

            video_count = len(self.video_files)
            first_video_name = os.path.basename(self.video_files[0])

            if video_count == 1:
                self.file_label.config(text=f"✓ {first_video_name}", fg="#10B981")
            else:
                self.file_label.config(text=f"✓ {video_count} 个视频", fg="#3B82F6")

            if hasattr(self, 'header_video_label') and self.header_video_label:
                self.header_video_label.config(
                    text=f"视频: {first_video_name}{' 等' if video_count > 1 else ''}",
                    fg=self.TEXT_SECONDARY
                )

            self.video_rois = {}
            self.video_event_files = {}
            self.video_cam_timestamp_files = {}
            for vf in self.video_files:
                self._auto_match_event_files_for_video(vf)

            self.load_roi_if_exists()
            self.update_video_navigation()
            self.status_var.set(f"已选择 {video_count} 个视频")
            self.get_video_info()

            self.analysis_pending_count = video_count
            if hasattr(self, 'start_analysis_btn') and self.start_analysis_btn:
                self.start_analysis_btn.config(
                    text=f"▶ 开始批量分析 ({video_count}个视频)")

    def update_video_navigation(self):
            """更新视频导航状态和显示。"""
            if not self.video_files:
                self.file_count_label.config(text="")
                return

            total = len(self.video_files)
            current = self.current_video_index + 1
            name = os.path.basename(self.video_path)

            has_roi = "✓ROI" if self.video_path in self.video_rois else "无ROI"
            has_event = self._has_event_file_config(self.video_path)
            event_tag = "✓Event" if has_event else "无Event"
            roi_color = "#10B981" if (self.video_path in self.video_rois and has_event) else (
                "#0a7f00" if self.video_path in self.video_rois else "#F59E0B"
            )

            self.file_count_label.config(
                text=f"({current}/{total}) {name} [{has_roi}|{event_tag}]",
                fg=roi_color
            )
            self.update_event_file_status()

            if hasattr(self, 'status_video_label') and self.status_video_label:
                self.status_video_label.config(text=f"视频: {name}")

            if hasattr(self, 'header_video_label') and self.header_video_label:
                self.header_video_label.config(text=f"视频: {name}", fg=self.TEXT_SECONDARY)

            self.show_preview_frame()

    def prev_video(self):
            """上一个视频。"""
            if not self.video_files or self.current_video_index <= 0:
                return
            self.current_video_index -= 1
            self.video_path = self.video_files[self.current_video_index]
            self.load_roi_if_exists()
            self.update_video_navigation()

    def next_video(self):
            """下一个视频。"""
            if not self.video_files or self.current_video_index >= len(self.video_files) - 1:
                return
            self.current_video_index += 1
            self.video_path = self.video_files[self.current_video_index]
            self.load_roi_if_exists()
            self.update_video_navigation()

    def load_roi_if_exists(self):
            """加载当前视频的ROI如果存在，支持新旧格式。"""
            if self.video_path in self.video_rois:
                roi_data = self.video_rois[self.video_path]
                if isinstance(roi_data, dict):
                    self.square_area = roi_data['square_area']
                    corners = roi_data.get('arena_corners')
                    if corners is not None:
                        import numpy as np
                        from oft_auto_detect import ArenaHoughCalibrator
                        self.arena_corners = np.array(corners, dtype=np.float32)
                        arena_size = roi_data.get('arena_size', 650)
                        cal = ArenaHoughCalibrator(arena_size=arena_size)
                        cal.corners = self.arena_corners
                        dst = np.array([[0, 0], [cal.arena_size, 0],
                                        [cal.arena_size, cal.arena_size],
                                        [0, cal.arena_size]], dtype=np.float32)
                        import cv2
                        cal.M = cv2.getPerspectiveTransform(cal.corners, dst)
                        cal.M_inv = np.linalg.inv(cal.M)
                        self.arena_calibrator = cal
                    else:
                        self.arena_calibrator = None
                        self.arena_corners = None
                elif isinstance(roi_data, tuple):
                    self.square_area = roi_data
                    self.arena_calibrator = None
                    self.arena_corners = None
                self.create_grid_cells()
                self.square_label.config(text=f"✓ 已加载预设区域 ({self.square_area[2]}px)", fg="#10B981")
            else:
                self.square_area = None
                self.arena_calibrator = None
                self.arena_corners = None
                self.grid_cells = []
                self.square_label.config(text="未设置区域", fg="#EF4444")

    def _normalize_cols(self, columns):
            return [str(c).strip().lower().replace(" ", "_") for c in columns]

    def _is_valid_event_csv(self, csv_path):
            if not csv_path or not os.path.exists(csv_path):
                return False
            try:
                head = pd.read_csv(csv_path, nrows=1)
                cols = set(self._normalize_cols(head.columns))
                return {"start_time", "end_time", "event_type"}.issubset(cols)
            except Exception:
                return False

    def _is_valid_cam_timestamp_csv(self, csv_path):
            if not csv_path or not os.path.exists(csv_path):
                return False
            try:
                head = pd.read_csv(csv_path, nrows=1)
                cols = set(self._normalize_cols(head.columns))
                return {"frame_index", "timestamp"}.issubset(cols)
            except Exception:
                return False

    def _has_event_file_config(self, video_path):
            event_csv = self.video_event_files.get(video_path)
            cam_csv = self.video_cam_timestamp_files.get(video_path)
            return self._is_valid_event_csv(event_csv) and self._is_valid_cam_timestamp_csv(cam_csv)

    def update_event_file_status(self):
            if not hasattr(self, 'event_file_label'):
                return
            if not self.video_path:
                self.event_file_label.config(text="Event文件: 未配置", fg="#585B70")
                return

            event_csv = self.video_event_files.get(self.video_path)
            cam_csv = self.video_cam_timestamp_files.get(self.video_path)

            event_text = os.path.basename(event_csv) if (event_csv and os.path.exists(event_csv)) else "未配置"
            cam_text = os.path.basename(cam_csv) if (cam_csv and os.path.exists(cam_csv)) else "未配置"

            ok = self._is_valid_event_csv(event_csv) and self._is_valid_cam_timestamp_csv(cam_csv)
            color = "#10B981" if ok else "#F59E0B"
            self.event_file_label.config(
                text=f"Event: {event_text}\nCamTS: {cam_text}",
                fg=color
            )

    def _find_event_file_candidates(self, video_path):
            video_dir = os.path.dirname(video_path)
            video_stem = os.path.splitext(os.path.basename(video_path))[0]
            video_lower = video_stem.lower()
            prefix = video_stem.split("_cam", 1)[0] if "_cam" in video_stem else video_stem
            prefix_lower = prefix.lower()

            event_candidates = []
            cam_candidates = []

            cam_candidates.append(os.path.join(video_dir, f"{video_stem}_timestamps.csv"))

            if "_cam" in video_stem:
                cam_tail = video_stem.split("_cam", 1)[1]
                if "_" in cam_tail:
                    timestamp_tail = cam_tail.split("_", 1)[1]
                    event_candidates.append(os.path.join(video_dir, f"{prefix}_events_{timestamp_tail}.csv"))
                    event_candidates.append(os.path.join(video_dir, f"{prefix}_event_{timestamp_tail}.csv"))

            try:
                all_csv = sorted(
                    [os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.lower().endswith(".csv")]
                )
            except Exception:
                all_csv = []

            for path in all_csv:
                name_lower = os.path.basename(path).lower()
                if "event" in name_lower and prefix_lower in name_lower:
                    event_candidates.append(path)
                if "timestamp" in name_lower and (video_lower in name_lower or prefix_lower in name_lower):
                    cam_candidates.append(path)

            def _dedupe_keep_order(paths):
                seen = set()
                out = []
                for p in paths:
                    pp = os.path.normpath(p)
                    if pp not in seen and os.path.exists(pp):
                        seen.add(pp)
                        out.append(pp)
                return out

            return _dedupe_keep_order(event_candidates), _dedupe_keep_order(cam_candidates)

    def _auto_match_event_files_for_video(self, video_path):
            if not video_path:
                return None, None
            event_candidates, cam_candidates = self._find_event_file_candidates(video_path)

            event_csv = next((p for p in event_candidates if self._is_valid_event_csv(p)), None)
            cam_csv = next((p for p in cam_candidates if self._is_valid_cam_timestamp_csv(p)), None)

            if event_csv:
                self.video_event_files[video_path] = event_csv
            if cam_csv:
                self.video_cam_timestamp_files[video_path] = cam_csv

            return event_csv, cam_csv

    def resolve_event_files_for_video(self, video_path):
            event_csv = self.video_event_files.get(video_path)
            cam_csv = self.video_cam_timestamp_files.get(video_path)

            if not self._is_valid_event_csv(event_csv):
                event_csv = None
            if not self._is_valid_cam_timestamp_csv(cam_csv):
                cam_csv = None

            if not event_csv or not cam_csv:
                auto_event, auto_cam = self._auto_match_event_files_for_video(video_path)
                if not event_csv:
                    event_csv = auto_event
                if not cam_csv:
                    cam_csv = auto_cam

            if event_csv:
                self.video_event_files[video_path] = event_csv
            if cam_csv:
                self.video_cam_timestamp_files[video_path] = cam_csv

            return event_csv, cam_csv

    def select_event_csv_for_current_video(self):
            if not self.video_path:
                messagebox.showwarning("警告", "请先选择视频文件!")
                return
            event_csv = filedialog.askopenfilename(
                title="选择 events CSV 文件",
                filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
            )
            if not event_csv:
                return
            if not self._is_valid_event_csv(event_csv):
                messagebox.showerror("错误", "所选文件不是有效的 events CSV（需包含 start_time/end_time/Event Type 列）。")
                return

            self.video_event_files[self.video_path] = event_csv
            self.update_event_file_status()
            self.update_video_navigation()
            self.status_var.set(f"已为当前视频设置Event文件: {os.path.basename(event_csv)}")

    def select_cam_timestamp_csv_for_current_video(self):
            if not self.video_path:
                messagebox.showwarning("警告", "请先选择视频文件!")
                return
            cam_csv = filedialog.askopenfilename(
                title="选择 camera timestamps CSV 文件",
                filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")]
            )
            if not cam_csv:
                return
            if not self._is_valid_cam_timestamp_csv(cam_csv):
                messagebox.showerror("错误", "所选文件不是有效的Cam时间戳CSV（需包含 Frame_Index/Timestamp 列）。")
                return

            self.video_cam_timestamp_files[self.video_path] = cam_csv
            self.update_event_file_status()
            self.update_video_navigation()
            self.status_var.set(f"已为当前视频设置CamTS文件: {os.path.basename(cam_csv)}")

    def auto_match_event_files_for_current_video(self):
            if not self.video_path:
                messagebox.showwarning("警告", "请先选择视频文件!")
                return

            event_csv, cam_csv = self._auto_match_event_files_for_video(self.video_path)
            self.update_event_file_status()
            self.update_video_navigation()

            if event_csv and cam_csv:
                messagebox.showinfo(
                    "匹配成功",
                    f"Event: {os.path.basename(event_csv)}\nCamTS: {os.path.basename(cam_csv)}"
                )
                self.status_var.set("已自动匹配当前视频的Event与CamTS文件")
            else:
                messagebox.showwarning(
                    "未完全匹配",
                    "未找到完整的Event+CamTS文件对，请手动选择。"
                )
                self.status_var.set("自动匹配Event文件失败，请手动选择")

    def show_preview_frame(self):
            """显示当前视频的预览帧（带ROI）。"""
            if not self.video_path:
                return

            cap = cv2.VideoCapture(self.video_path)
            ret, frame = cap.read()
            cap.release()

            if ret:
                self.frame_height, self.frame_width = frame.shape[:2]

                if self.square_area:
                    annotated_frame = self.draw_grid_on_frame(frame)
                    self.display_frame(annotated_frame)
                else:
                    self.display_frame(frame)

                # Update ROI thumbnail
                self._update_roi_thumbnail(frame)

    def _update_roi_thumbnail(self, frame):
            """更新ROI卡片中的缩略图。"""
            if not hasattr(self, 'roi_thumbnail_label') or not self.roi_thumbnail_label:
                return

            h, w = frame.shape[:2]
            scale = min(300 / w, 140 / h)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            resized = cv2.resize(frame, (new_w, new_h))

            if self.square_area:
                sx, sy, ss = self.square_area
                sx_s = int(sx * scale)
                sy_s = int(sy * scale)
                ss_s = int(ss * scale)
                cv2.rectangle(resized, (sx_s, sy_s), (sx_s + ss_s, sy_s + ss_s), (0, 255, 0), 2)

            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(image=pil_image)
            self.roi_thumbnail_label.configure(image=photo, text="")
            self.roi_thumbnail_label.image = photo

    def apply_roi_to_all_videos(self):
            """将当前ROI应用到所有视频。"""
            if not self.square_area:
                messagebox.showwarning("Warning", "No ROI set currently!")
                return

            if not self.video_files:
                return

            roi_data = {
                'square_area': self.square_area,
                'arena_corners': self.arena_corners.tolist() if self.arena_corners is not None else None,
                'arena_size': getattr(self, 'arena_size_px', 650),
            }
            for vf in self.video_files:
                self.video_rois[vf] = roi_data

            messagebox.showinfo("Success", f"Applied current ROI to all {len(self.video_files)} videos.")
            self.update_video_navigation()

    def get_video_info(self):
            """获取视频信息并更新状态栏。"""
            if not self.video_path:
                return

            try:
                cap = cv2.VideoCapture(self.video_path)
                self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
                self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()

                if hasattr(self, 'status_fps_label') and self.status_fps_label:
                    self.status_fps_label.config(text=f"FPS: {self.fps}")
            except Exception:
                pass

    def save_current_roi(self):
            """保存当前ROI到字典（新格式包含标定信息）。"""
            if self.video_path and self.square_area:
                roi_data = {
                    'square_area': self.square_area,
                    'arena_corners': self.arena_corners.tolist() if self.arena_corners is not None else None,
                    'arena_size': getattr(self, 'arena_size_px', 650),
                }
                self.video_rois[self.video_path] = roi_data
                self.update_video_navigation()

    def update_conf_label(self, value):
            """更新置信度标签。"""
            self.conf_threshold = float(value)
            self.conf_value_label.config(text=f"{self.conf_threshold:.2f}")

    def start_manual_draw(self):
            """开始手动绘制正方形。"""
            if not self.video_path:
                messagebox.showwarning("警告", "请先选择视频文件!")
                return

            cap = cv2.VideoCapture(self.video_path)
            ret, frame = cap.read()
            cap.release()

            if not ret:
                messagebox.showerror("错误", "无法读取视频帧!")
                return

            self.display_frame(frame)
            self.status_var.set("请在视频区域拖动鼠标绘制正方形...")

            self.canvas.bind("<Button-1>", self.on_mouse_down)
            self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
            self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
            self.canvas.config(cursor="cross")
            self.is_drawing_mode = True

    def on_mouse_down(self, event):
            """鼠标按下事件。"""
            if not self.is_drawing_mode:
                return
            self.draw_start_x = event.x
            self.draw_start_y = event.y
            if self.draw_rect_id:
                self.canvas.delete(self.draw_rect_id)
            self.draw_rect_id = self.canvas.create_rectangle(
                self.draw_start_x, self.draw_start_y,
                self.draw_start_x, self.draw_start_y,
                outline="#10B981", width=2
            )

    def on_mouse_drag(self, event):
            """鼠标拖动事件。"""
            if not self.is_drawing_mode or not self.draw_rect_id:
                return
            self.canvas.coords(
                self.draw_rect_id,
                self.draw_start_x, self.draw_start_y,
                event.x, event.y
            )

    def on_mouse_up(self, event):
            """鼠标释放事件。"""
            if not self.is_drawing_mode:
                return

            self.is_drawing_mode = False
            self.canvas.config(cursor="")
            self.canvas.unbind("<Button-1>")
            self.canvas.unbind("<B1-Motion>")
            self.canvas.unbind("<ButtonRelease-1>")

            x1 = min(self.draw_start_x, event.x)
            y1 = min(self.draw_start_y, event.y)
            x2 = max(self.draw_start_x, event.x)
            y2 = max(self.draw_start_y, event.y)

            frame_x1 = int((x1 - self.offset_x) / self.display_scale)
            frame_y1 = int((y1 - self.offset_y) / self.display_scale)
            frame_x2 = int((x2 - self.offset_x) / self.display_scale)
            frame_y2 = int((y2 - self.offset_y) / self.display_scale)

            frame_x1 = max(0, frame_x1)
            frame_y1 = max(0, frame_y1)
            frame_x2 = min(self.frame_width, frame_x2)
            frame_y2 = min(self.frame_height, frame_y2)

            w = frame_x2 - frame_x1
            h = frame_y2 - frame_y1

            if w < 10 or h < 10:
                messagebox.showwarning("警告", "绘制的区域太小!")
                self.canvas.delete(self.draw_rect_id)
                return

            side_length = max(w, h)
            center_x = (frame_x1 + frame_x2) // 2
            center_y = (frame_y1 + frame_y2) // 2
            half_side = side_length // 2

            new_x1 = center_x - half_side
            new_y1 = center_y - half_side
            new_x2 = center_x + half_side
            new_y2 = center_y + half_side

            if new_x1 < 0: new_x1 = 0
            if new_y1 < 0: new_y1 = 0
            if new_x2 > self.frame_width: new_x2 = self.frame_width
            if new_y2 > self.frame_height: new_y2 = self.frame_height

            final_w = new_x2 - new_x1
            final_h = new_y2 - new_y1
            side_length = min(final_w, final_h)

            self.square_area = (new_x1, new_y1, side_length)
            self.arena_calibrator = None
            self.arena_corners = None
            self.save_current_roi()

            try:
                self.oft_size_cm = float(self.oft_size_var.get())
                self.scale_cm_per_pixel = self.oft_size_cm / side_length
                self.scale_var.set(f"{self.scale_cm_per_pixel:.4f}")
            except ValueError:
                pass

            self.create_grid_cells()

            cap = cv2.VideoCapture(self.video_path)
            ret, frame = cap.read()
            cap.release()
            if ret:
                annotated_frame = self.draw_grid_on_frame(frame)
                self.display_frame(annotated_frame)

            self.square_label.config(
                text=f"✓ 手动绘制: {side_length}px ({self.oft_size_cm}cm)",
                fg="#10B981"
            )
            self.status_var.set("正方形区域已设定")

    def update_progress(self, frame_count):
            """更新Canvas进度条和状态栏进度。"""
            if self.total_frames > 0:
                progress = (frame_count / self.total_frames) * 100
                if hasattr(self, 'progress_canvas') and self.progress_canvas:
                    w = self.progress_canvas.winfo_width()
                    if w > 1:
                        fill_w = int(w * progress / 100)
                        self.progress_canvas.coords(self.progress_bar_id, 0, 0, fill_w, 14)
                if hasattr(self, 'progress_label') and self.progress_label:
                    self.progress_label.config(
                        text=f"进度: {frame_count}/{self.total_frames} ({progress:.1f}%)"
                    )
                if hasattr(self, 'status_progress_label') and self.status_progress_label:
                    self.status_progress_label.config(text=f"进度: {progress:.0f}%")

    def update_real_time_stats(self):
            """更新实时统计卡片（2x2 数据网格）。"""
            if not hasattr(self, 'stats_value_labels') or not self.stats_value_labels:
                return

            # Update values
            self.stats_value_labels.get("总距离 (cm)", tk.Label()).config(
                text=f"{self.total_distance:.2f}")
            self.stats_value_labels.get("中心距离 (cm)", tk.Label()).config(
                text=f"{self.center_distance:.2f}")
            self.stats_value_labels.get("中心时间 (s)", tk.Label()).config(
                text=f"{self.center_time:.2f}")
            self.stats_value_labels.get("轨迹点数", tk.Label()).config(
                text=str(len(self.trajectory_points)))

            # Update mini bars
            total_dist_max = max(self.total_distance, 1.0)
            center_time_max = max(self.total_frames / max(self.fps, 1), 1.0)

            bars = [
                ("总距离 (cm)", self.total_distance / total_dist_max),
                ("中心距离 (cm)", self.center_distance / total_dist_max if self.total_distance > 0 else 0),
                ("中心时间 (s)", self.center_time / center_time_max),
                ("轨迹点数", len(self.trajectory_points) / max(self.total_frames, 1)),
            ]
            for label_text, ratio in bars:
                if label_text in self.stats_bar_canvases:
                    bar_canvas, bar_id = self.stats_bar_canvases[label_text]
                    w = bar_canvas.winfo_width()
                    if w > 1:
                        bar_canvas.coords(bar_id, 0, 0, int(w * min(ratio, 1.0)), 4)

    def update_stats(self, text):
            """向后兼容的统计文本更新（保留兼容性）。"""
            pass

    def display_frame(self, frame):
            """显示帧到画布。"""
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()

            if canvas_width <= 1 or canvas_height <= 1:
                canvas_width = 900
                canvas_height = 560

            # Remove idle hint on first real frame
            if hasattr(self, 'idle_hint_id') and self.idle_hint_id:
                self.canvas.delete(self.idle_hint_id)
                self.idle_hint_id = None

            frame_height, frame_width = frame.shape[:2]
            self.display_scale = min(canvas_width / frame_width, canvas_height / frame_height)

            new_width = int(frame_width * self.display_scale)
            new_height = int(frame_height * self.display_scale)
            self.offset_x = (canvas_width - new_width) // 2
            self.offset_y = (canvas_height - new_height) // 2

            resized_frame = cv2.resize(frame, (new_width, new_height))
            rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            photo = ImageTk.PhotoImage(image=pil_image)

            self.canvas.delete("all")
            self.canvas.create_image(canvas_width // 2, canvas_height // 2,
                                    image=photo, anchor=tk.CENTER)
            self.canvas.image = photo

    def toggle_pause(self):
            """暂停/继续。"""
            if not self.is_detecting:
                messagebox.showinfo("提示", "当前没有正在进行的分析")
                return

            self.is_paused = not self.is_paused
            status = "已暂停" if self.is_paused else "继续分析"
            self.status_var.set(status)

    def stop_detection(self):
            """停止检测。"""
            if self.is_detecting:
                self.is_detecting = False
                self.is_paused = False
                self.status_var.set("已停止分析")
            else:
                messagebox.showinfo("提示", "当前没有正在进行的分析")

    def export_results(self):
            """导出结果到Excel。"""
            if not self.frame_data:
                messagebox.showwarning("警告", "没有可导出的数据!")
                return

            try:
                video_name = os.path.splitext(os.path.basename(self.video_path))[0]
                default_name = f"OFT_Result_{video_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

                save_path = filedialog.asksaveasfilename(
                    title="保存结果",
                    defaultextension=".xlsx",
                    initialfile=default_name,
                    filetypes=[("Excel文件", "*.xlsx"), ("所有文件", "*.*")]
                )

                if not save_path:
                    return

                with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                    summary_data = {
                        '指标': [
                            '视频文件', '视频时长(秒)', '总帧数', '帧率(FPS)',
                            '旷场箱尺寸(cm)', '总运动距离(cm)', '中心区域距离(cm)',
                            '中心区域时间(秒)', '中心距离占比(%)', '中心时间占比(%)', '轨迹点数'
                        ],
                        '值': [
                            os.path.basename(self.video_path),
                            f"{self.total_frames / self.fps:.2f}",
                            self.total_frames, self.fps, self.oft_size_cm,
                            f"{self.total_distance:.2f}",
                            f"{self.center_distance:.2f}",
                            f"{self.center_time:.2f}",
                            f"{(self.center_distance / self.total_distance * 100) if self.total_distance > 0 else 0:.2f}",
                            f"{(self.center_time / (self.total_frames / self.fps) * 100) if self.total_frames > 0 else 0:.2f}",
                            len(self.trajectory_points)
                        ]
                    }
                    df_summary = pd.DataFrame(summary_data)
                    df_summary.to_excel(writer, sheet_name='汇总数据', index=False)

                    trajectory_data = []
                    for data in self.frame_data:
                        pos = data['position']
                        trajectory_data.append({
                            '帧号': data['frame'],
                            '时间(秒)': f"{data['time_sec']:.2f}",
                            'X坐标': pos[0] if pos else '',
                            'Y坐标': pos[1] if pos else '',
                            '在中心区域': '是' if data['in_center'] else '否',
                            '静止状态': '是' if data.get('is_resting', False) else '否'
                        })
                    df_trajectory = pd.DataFrame(trajectory_data)
                    df_trajectory.to_excel(writer, sheet_name='轨迹数据', index=False)

                messagebox.showinfo("成功", f"结果已导出到:\n{save_path}")
                self.status_var.set("结果导出成功")

            except Exception as e:
                messagebox.showerror("错误", f"导出结果时出错:\n{str(e)}")
