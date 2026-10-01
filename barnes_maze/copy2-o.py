#!/usr/bin/env python3
"""
增强版YOLO鼠标追踪工具
功能包括：
1. 白色圆盘自动检测和切割（75cm半径）
2. 鼠标轨迹追踪和红线绘制
3. 运动参数计算（距离、速度等）
4. Excel数据导出
5. 批量处理功能
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
from PIL import Image, ImageTk
import threading
import os
import time
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import pandas as pd
from datetime import datetime
import math
import re

class EnhancedMouseTracker:
    def __init__(self, root):
        self.root = root
        self.root.title("🐭 巴恩斯迷宫分析工具")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # 状态变量
        self.model_path = ""
        self.video_path = ""
        self.video_files = []  # 存储多个视频文件路径
        self.current_video_index = 0  # 当前处理的视频索引
        self.model = None
        self.cap = None
        self.is_detecting = False
        self.is_paused = False
        self.result_frames = []
        self.detection_results = []
        self.trajectory_data = []
        
        # 视频信息
        self.total_frames = 0
        self.current_frame = 0
        self.fps = 30
        self.frame_width = 640
        self.frame_height = 480
        
        # 检测参数
        self.conf_threshold = 0.25
        self.iou_threshold = 0.45
        
        # 检测区域和轨迹参数
        self.detection_area = None  # 手动选择的检测区域 (x1, y1, x2, y2)
        self.scale_cm_per_pixel = 0.1  # 比例尺：cm/像素，将根据75cm圆盘自动计算
        self.disk_diameter_cm = 75.0  # 白色圆盘直径75cm
        self.crop_offset_x = 0  # 裁剪偏移量
        self.crop_offset_y = 0
        self.mouse_positions = []  # 存储鼠标位置历史
        self.trajectory_points = []  # 轨迹点
        
        # 框选相关变量
        self.selecting_area = False
        self.selection_start = None
        self.selection_end = None
        self.preview_frame = None
        self.selection_mode = "circle"  # 固定使用圆形模式
        self.circle_center = None
        self.circle_radius = 0
        
        # 运动分析参数
        self.total_distance = 0
        self.movement_data = []
        self.velocity_data = []
        
        # 性能优化参数
        self.ui_update_interval = 5.0  # UI更新间隔（秒）
        self.last_ui_update_time = 0
        self.frame_skip_for_display = 150  # 每150帧显示一次（约5秒@30fps）
        self.display_update_counter = 0
        self.batch_size = 10  # 批量处理帧数
        
        self.setup_ui()
        self.load_default_models()
    
    def setup_ui(self):
        """设置用户界面"""
        # 创建主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧控制面板
        self.setup_control_panel(main_frame)
        
        # 右侧视频显示区域
        self.setup_video_panel(main_frame)
        
        # 底部状态栏
        self.setup_status_bar()
    
    def setup_control_panel(self, parent):
        """设置控制面板"""
        # 创建可滚动的控制面板
        control_main_frame = ttk.Frame(parent)
        control_main_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # 创建Canvas和Scrollbar
        canvas = tk.Canvas(control_main_frame, width=280)
        scrollbar = ttk.Scrollbar(control_main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # 添加鼠标滚轮支持
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # 在scrollable_frame中创建控制面板内容
        control_frame = ttk.LabelFrame(scrollable_frame, text="控制面板", padding=15)
        control_frame.pack(fill=tk.X, pady=5)
        
        # 模型选择区域
        model_frame = ttk.LabelFrame(control_frame, text="模型设置", padding=10)
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(model_frame, text="选择训练模型 (.pt)", 
                  command=self.select_model, width=20).pack(fill=tk.X, pady=2)
        
        self.model_label = ttk.Label(model_frame, text="未选择模型", 
                                   foreground="red", font=("Arial", 9))
        self.model_label.pack(anchor=tk.W, pady=2)
        
        # 快速模型选择
        ttk.Label(model_frame, text="或选择预训练模型:").pack(anchor=tk.W, pady=(10, 2))
        self.model_var = tk.StringVar()
        model_combo = ttk.Combobox(model_frame, textvariable=self.model_var, 
                                  values=[], state="readonly", width=18)
        model_combo.pack(fill=tk.X, pady=2)
        model_combo.bind('<<ComboboxSelected>>', self.on_model_select)
        self.model_combo = model_combo
        
        # 文件选择区域
        file_frame = ttk.LabelFrame(control_frame, text="文件设置", padding=10)
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(file_frame, text="选择单个视频", 
                  command=self.select_video, width=20).pack(fill=tk.X, pady=2)
        
        ttk.Button(file_frame, text="选择多个视频", 
                  command=self.select_multiple_videos, width=20).pack(fill=tk.X, pady=2)
        
        self.file_label = ttk.Label(file_frame, text="未选择文件", 
                                   foreground="red", font=("Arial", 9))
        self.file_label.pack(anchor=tk.W, pady=2)
        
        # 检测参数区域
        param_frame = ttk.LabelFrame(control_frame, text="检测参数", padding=10)
        param_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 置信度阈值
        ttk.Label(param_frame, text="置信度阈值:").pack(anchor=tk.W)
        self.conf_scale = ttk.Scale(param_frame, from_=0.01, to=1.0, 
                                   orient=tk.HORIZONTAL, length=180)
        self.conf_scale.set(self.conf_threshold)
        self.conf_scale.pack(fill=tk.X, pady=2)
        
        self.conf_value_label = ttk.Label(param_frame, text=f"{self.conf_threshold:.2f}")
        self.conf_value_label.pack(anchor=tk.W)
        self.conf_scale.configure(command=self.update_conf_label)
        
        # IoU阈值
        ttk.Label(param_frame, text="IoU阈值:").pack(anchor=tk.W, pady=(10, 0))
        self.iou_scale = ttk.Scale(param_frame, from_=0.01, to=1.0, 
                                  orient=tk.HORIZONTAL, length=180)
        self.iou_scale.set(self.iou_threshold)
        self.iou_scale.pack(fill=tk.X, pady=2)
        
        self.iou_value_label = ttk.Label(param_frame, text=f"{self.iou_threshold:.2f}")
        self.iou_value_label.pack(anchor=tk.W)
        self.iou_scale.configure(command=self.update_iou_label)
        
        # 检测区域设置
        area_frame = ttk.LabelFrame(control_frame, text="检测区域设置", padding=10)
        area_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(area_frame, text="📋 手动框选圆形区域", 
                  command=self.select_detection_area, width=20).pack(fill=tk.X, pady=2)
        
        ttk.Button(area_frame, text="🎯 自动检测白色圆盘", 
                  command=self.auto_detect_white_disk, width=20).pack(fill=tk.X, pady=2)
        
        self.area_label = ttk.Label(area_frame, text="未选择检测区域", 
                                   foreground="red", font=("Arial", 9))
        self.area_label.pack(anchor=tk.W, pady=2)
        
        # 比例尺设置
        ttk.Label(area_frame, text="圆盘直径(cm):").pack(anchor=tk.W, pady=(10, 0))
        self.disk_diameter_var = tk.StringVar(value="75.0")
        disk_entry = ttk.Entry(area_frame, textvariable=self.disk_diameter_var, width=10)
        disk_entry.pack(anchor=tk.W, pady=2)
        
        ttk.Label(area_frame, text="计算得出比例尺(cm/px):").pack(anchor=tk.W, pady=(5, 0))
        self.scale_display_var = tk.StringVar(value="未计算")
        scale_display = ttk.Label(area_frame, textvariable=self.scale_display_var, foreground="blue")
        scale_display.pack(anchor=tk.W, pady=2)
        
        ttk.Button(area_frame, text="🔄 重置区域", 
                  command=self.reset_detection_area, width=20).pack(fill=tk.X, pady=(5, 0))
        
        # 控制按钮区域
        button_frame = ttk.LabelFrame(control_frame, text="控制操作", padding=10)
        button_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(button_frame, text="🎬 开始分析", 
                  command=self.start_analysis, width=20).pack(fill=tk.X, pady=2)
        
        ttk.Button(button_frame, text="⏸️ 暂停/继续", 
                  command=self.toggle_pause, width=20).pack(fill=tk.X, pady=2)
        
        ttk.Button(button_frame, text="⏹️ 停止分析", 
                  command=self.stop_detection, width=20).pack(fill=tk.X, pady=2)
        
        # 导出选项配置
        export_options_frame = ttk.LabelFrame(control_frame, text="导出选项配置", padding=10)
        export_options_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(export_options_frame, text="选择批量导出内容:").pack(anchor=tk.W, pady=(0, 5))
        
        # 创建复选框变量
        self.export_video = tk.BooleanVar(value=True)
        self.export_trajectory = tk.BooleanVar(value=True)
        self.export_white_trajectory = tk.BooleanVar(value=False)  # 白色背景轨迹图
        self.export_data = tk.BooleanVar(value=True)
        
        # 复选框
        cb_frame = ttk.Frame(export_options_frame)
        cb_frame.pack(fill=tk.X, pady=2)
        
        ttk.Checkbutton(cb_frame, text="📹 轨迹视频", 
                       variable=self.export_video).pack(anchor=tk.W, pady=1)
        ttk.Checkbutton(cb_frame, text="🖼️ 轨迹图片", 
                       variable=self.export_trajectory).pack(anchor=tk.W, pady=1)
        ttk.Checkbutton(cb_frame, text="⚪ 白底轨迹图", 
                       variable=self.export_white_trajectory).pack(anchor=tk.W, pady=1)
        ttk.Checkbutton(cb_frame, text="📊 数据报告", 
                       variable=self.export_data).pack(anchor=tk.W, pady=1)
        
        # 快速选择按钮
        quick_select_frame = ttk.Frame(export_options_frame)
        quick_select_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Button(quick_select_frame, text="全选", 
                  command=self.select_all_export_options, width=8).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(quick_select_frame, text="全不选", 
                  command=self.deselect_all_export_options, width=8).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(quick_select_frame, text="仅图数据", 
                  command=self.select_images_data_only, width=10).pack(side=tk.LEFT)
        
        # 单独导出按钮
        single_export_frame = ttk.Frame(export_options_frame)
        single_export_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(single_export_frame, text="⚪ 导出白色背景轨迹图", 
                  command=self.export_white_background_trajectory, width=25).pack(fill=tk.X, pady=2)
        
        # 批量导出按钮
        export_button_frame = ttk.Frame(export_options_frame)
        export_button_frame.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Button(export_button_frame, text="🚀 开始批量导出", 
                  command=self.smart_batch_export, width=20).pack(fill=tk.X, pady=2)
        
        # 进度条
        progress_frame = ttk.LabelFrame(control_frame, text="分析进度", padding=10)
        progress_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.progress = ttk.Progressbar(progress_frame, mode='determinate', length=200)
        self.progress.pack(fill=tk.X, pady=2)
        
        self.progress_label = ttk.Label(progress_frame, text="就绪")
        self.progress_label.pack(anchor=tk.W, pady=2)
        
        # 运动统计信息
        stats_frame = ttk.LabelFrame(control_frame, text="运动统计", padding=10)
        stats_frame.pack(fill=tk.X, expand=True)
        
        self.stats_text = tk.Text(stats_frame, height=8, width=25, font=("Courier", 9))
        stats_scrollbar = ttk.Scrollbar(stats_frame, orient="vertical", command=self.stats_text.yview)
        self.stats_text.configure(yscrollcommand=stats_scrollbar.set)
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        stats_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    
    def setup_video_panel(self, parent):
        """设置视频显示面板"""
        video_frame = ttk.LabelFrame(parent, text="视频预览与轨迹分析", padding=10)
        video_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 创建画布
        self.canvas = tk.Canvas(video_frame, bg="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # 绑定鼠标事件用于框选
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        
        # 添加提示文字
        self.canvas.create_text(500, 400, text="请选择模型和视频文件，然后框选圆形检测区域开始分析\n从圆心拖拽到边缘定义圆形区域", 
                               fill="white", font=("Arial", 16), justify=tk.CENTER)
    
    def setup_status_bar(self):
        """设置状态栏"""
        self.status_frame = ttk.Frame(self.root)
        self.status_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 10))
        
        self.status_var = tk.StringVar(value="就绪 - 请选择模型和视频文件")
        status_label = ttk.Label(self.status_frame, textvariable=self.status_var, 
                               relief=tk.SUNKEN, padding=5)
        status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # 实时信息显示
        self.info_var = tk.StringVar(value="")
        info_label = ttk.Label(self.status_frame, textvariable=self.info_var, 
                             relief=tk.SUNKEN, padding=5)
        info_label.pack(side=tk.RIGHT)
    
    def load_default_models(self):
        """加载默认可用的模型"""
        models = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"]
        
        # 查找训练好的自定义模型 - 使用绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        runs_detect_path = os.path.join(current_dir, "runs", "detect")
        
        print(f"查找自定义模型路径: {runs_detect_path}")
        
        if os.path.exists(runs_detect_path):
            try:
                for item in os.listdir(runs_detect_path):
                    item_path = os.path.join(runs_detect_path, item)
                    if os.path.isdir(item_path):  # 确保是目录
                        weights_dir = os.path.join(item_path, "weights")
                        if os.path.exists(weights_dir):
                            best_pt = os.path.join(weights_dir, "best.pt")
                            if os.path.exists(best_pt):
                                models.insert(0, f"自定义模型: {item}")
                                print(f"找到自定义模型: {item}")
            except Exception as e:
                print(f"扫描自定义模型时出错: {e}")
        else:
            print(f"runs/detect 目录不存在: {runs_detect_path}")
        
        self.model_combo['values'] = models
        if models:
            self.model_combo.current(0)
            print(f"加载模型列表: {models}")
    
    def update_conf_label(self, value):
        """更新置信度标签"""
        self.conf_threshold = float(value)
        self.conf_value_label.config(text=f"{self.conf_threshold:.2f}")
    
    def update_iou_label(self, value):
        """更新IoU标签"""
        self.iou_threshold = float(value)
        self.iou_value_label.config(text=f"{self.iou_threshold:.2f}")
    
    def select_model(self):
        """选择模型文件"""
        file_path = filedialog.askopenfilename(
            title="选择YOLO模型文件",
            filetypes=[("PyTorch模型", "*.pt"), ("所有文件", "*.*")]
        )
        
        if file_path:
            self.model_path = file_path
            self.load_model()
    
    def on_model_select(self, event):
        """模型下拉选择事件"""
        selected = self.model_var.get()
        if selected.startswith("自定义模型:"):
            # 自定义模型 - 使用绝对路径
            model_name = selected.split(": ")[1]
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, "runs", "detect", model_name, "weights", "best.pt")
            print(f"尝试加载自定义模型: {model_path}")
            if os.path.exists(model_path):
                self.model_path = model_path
                self.load_model()
            else:
                print(f"自定义模型文件不存在: {model_path}")
                messagebox.showerror("错误", f"模型文件不存在:\n{model_path}")
        else:
            # 预训练模型
            self.model_path = selected
            self.load_model()
    
    def load_model(self):
        """加载YOLO模型"""
        if not self.model_path:
            return
        
        try:
            self.status_var.set("正在加载模型...")
            self.root.update()
            
            self.model = YOLO(self.model_path)
            
            model_name = os.path.basename(self.model_path)
            self.model_label.config(text=f"✓ {model_name}", foreground="green")
            self.status_var.set(f"模型加载成功: {model_name}")
            
            # 显示模型信息
            self.update_stats(f"模型: {model_name}\n加载成功\n")
            
        except Exception as e:
            self.model_label.config(text=f"✗ 加载失败", foreground="red")
            self.status_var.set(f"模型加载失败: {str(e)}")
            messagebox.showerror("错误", f"模型加载失败:\n{str(e)}")
    
    def select_video(self):
        """选择单个视频文件"""
        file_path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
                ("MP4文件", "*.mp4"),
                ("AVI文件", "*.avi"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            self.video_path = file_path
            self.video_files = [file_path]  # 单个视频也放入列表
            self.current_video_index = 0
            video_name = os.path.basename(file_path)
            self.file_label.config(text=f"✓ 单个文件: {video_name}", foreground="green")
            self.status_var.set(f"视频已选择: {video_name}")
            
            # 获取视频信息
            self.get_video_info()
    
    def select_multiple_videos(self):
        """选择多个视频文件"""
        file_paths = filedialog.askopenfilenames(
            title="选择多个视频文件",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
                ("MP4文件", "*.mp4"),
                ("AVI文件", "*.avi"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_paths:
            self.video_files = list(file_paths)
            self.current_video_index = 0
            self.video_path = self.video_files[0]  # 设置第一个视频为当前视频
            
            video_count = len(self.video_files)
            first_video_name = os.path.basename(self.video_files[0])
            
            if video_count == 1:
                self.file_label.config(text=f"✓ 单个文件: {first_video_name}", foreground="green")
                self.status_var.set(f"视频已选择: {first_video_name}")
            else:
                self.file_label.config(text=f"✓ 多个文件: {video_count} 个视频", foreground="blue")
                self.status_var.set(f"已选择 {video_count} 个视频文件，首个: {first_video_name}")
            
            # 获取第一个视频信息
            self.get_video_info()
    
    def get_video_info(self):
        """获取视频信息"""
        if not self.video_path:
            return
        
        try:
            cap = cv2.VideoCapture(self.video_path)
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
            self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = self.total_frames / self.fps
            
            cap.release()
            
            info_text = f"分辨率: {self.frame_width}x{self.frame_height}\n"
            info_text += f"帧率: {self.fps} FPS\n"
            info_text += f"总帧数: {self.total_frames}\n"
            info_text += f"时长: {duration:.1f}秒\n"
            
            self.update_stats(info_text)
            
        except Exception as e:
            messagebox.showerror("错误", f"无法获取视频信息:\n{str(e)}")
    
    def select_detection_area(self):
        """选择检测区域（圆形模式）"""
        if not self.video_path:
            messagebox.showwarning("警告", "请先选择视频文件!")
            return
        
        # 读取视频第一帧用于选择区域
        cap = cv2.VideoCapture(self.video_path)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            messagebox.showerror("错误", "无法读取视频第一帧!")
            return
        
        self.preview_frame = frame
        self.selecting_area = True
        self.selection_start = None
        self.selection_end = None
        
        # 显示第一帧
        self.display_frame(frame)
        
        messagebox.showinfo("提示", "圆形框选模式\n请在视频画面上拖拽鼠标选择圆形检测区域\n从圆心拖拽到边缘确定半径")
    
    def reset_detection_area(self):
        """重置检测区域"""
        self.detection_area = None
        self.selecting_area = False
        self.selection_start = None
        self.selection_end = None
        self.circle_center = None
        self.circle_radius = 0
        self.area_label.config(text="未选择检测区域", foreground="red")
        
        # 清除画布
        self.canvas.delete("all")
        self.canvas.create_text(500, 400, text="请选择模型和视频文件，然后框选圆形检测区域\n从圆心拖拽到边缘定义圆形区域", 
                               fill="white", font=("Arial", 16), justify=tk.CENTER)
    
    def auto_detect_white_disk(self):
        """自动检测视频中的白色圆盘"""
        if not self.video_path:
            messagebox.showwarning("警告", "请先选择视频文件!")
            return
        
        try:
            self.status_var.set("正在自动检测白色圆盘...")
            self.root.update()
            
            # 读取视频第一帧
            cap = cv2.VideoCapture(self.video_path)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                messagebox.showerror("错误", "无法读取视频第一帧!")
                return
            
            # 保存预览帧
            self.preview_frame = frame
            
            # 检测白色圆盘
            detection_result = self.detect_white_circular_disk(frame)
            
            if detection_result:
                circle_x, circle_y, circle_radius, confidence = detection_result
                
                # 设置检测区域（圆形的外接矩形）
                x1 = max(0, int(circle_x - circle_radius))
                y1 = max(0, int(circle_y - circle_radius))
                x2 = min(frame.shape[1], int(circle_x + circle_radius))
                y2 = min(frame.shape[0], int(circle_y + circle_radius))
                
                self.detection_area = (x1, y1, x2, y2)
                
                # 保存圆形信息（用于圆形蒙版）
                self.selection_mode = "circle"
                self.circle_center = (int(circle_x), int(circle_y))
                self.circle_radius = int(circle_radius)
                
                # 自动计算比例尺
                if self.calculate_scale_from_detection_area():
                    # 在预览帧上绘制检测结果
                    annotated_frame = frame.copy()
                    cv2.circle(annotated_frame, (int(circle_x), int(circle_y)), int(circle_radius), (0, 255, 0), 3)
                    cv2.circle(annotated_frame, (int(circle_x), int(circle_y)), 5, (0, 255, 0), -1)
                    cv2.putText(annotated_frame, f"Auto-detected Disk (r={circle_radius:.1f}px)", 
                               (int(circle_x) - 80, int(circle_y) - int(circle_radius) - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    
                    # 显示结果
                    self.display_frame(annotated_frame)
                    
                    # 更新状态
                    diameter_cm = float(self.disk_diameter_var.get())
                    self.area_label.config(text=f"✓ 自动检测: 圆盘半径{circle_radius:.1f}px", foreground="green")
                    self.status_var.set("白色圆盘自动检测成功!")
                    
                    # 显示检测统计
                    detection_info = f"\n=== 自动检测结果 ===\n"
                    detection_info += f"圆心坐标: ({circle_x:.1f}, {circle_y:.1f})\n"
                    detection_info += f"圆盘半径: {circle_radius:.1f} 像素\n"
                    detection_info += f"圆盘直径: {circle_radius*2:.1f} 像素\n"
                    detection_info += f"检测置信度: {confidence:.2f}\n"
                    detection_info += f"设置圆盘直径: {diameter_cm} cm\n"
                    detection_info += f"计算比例尺: {self.scale_cm_per_pixel:.6f} cm/px\n\n"
                    self.update_stats(detection_info)
                    
                    messagebox.showinfo("成功", 
                                      f"✓ 白色圆盘自动检测成功!\n\n"
                                      f"圆心: ({circle_x:.1f}, {circle_y:.1f})\n"
                                      f"半径: {circle_radius:.1f} 像素\n"
                                      f"直径: {circle_radius*2:.1f} 像素\n"
                                      f"检测置信度: {confidence:.2f}\n\n"
                                      f"比例尺已自动计算: {self.scale_cm_per_pixel:.6f} cm/px")
                else:
                    messagebox.showwarning("警告", "检测到圆盘但比例尺计算失败!")
            else:
                messagebox.showerror("失败", 
                                   "未能检测到白色圆盘!\n\n"
                                   "建议:\n"
                                   "1. 确保视频中有明显的白色圆形区域\n"
                                   "2. 检查光照条件是否良好\n"
                                   "3. 尝试使用手动框选功能")
                self.status_var.set("自动检测失败，请尝试手动框选")
                
        except Exception as e:
            error_msg = f"自动检测过程出错:\n{str(e)}"
            messagebox.showerror("错误", error_msg)
            print(f"自动检测错误: {e}")
            import traceback
            traceback.print_exc()
            self.status_var.set("自动检测失败")
    
    def detect_white_circular_disk(self, frame):
        """
        检测图像中的白色圆形区域（Barnes迷宫圆盘）
        返回: (center_x, center_y, radius, confidence) 或 None
        """
        try:
            # 转为灰度并平滑，降低噪声
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (7, 7), 0)

            # 使用Canny边缘检测，阈值使用中位数自适应策略
            v = np.median(blur)
            lower = int(max(0, 0.66 * v))
            upper = int(min(255, 1.33 * v))
            edges = cv2.Canny(blur, lower, upper)

            # 为霍夫圆准备图像：对边缘做轻微膨胀以连通边缘
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            edges_dilated = cv2.morphologyEx(edges, cv2.MORPH_DILATE, kernel)

            # 霍夫圆参数：根据图像尺寸动态设置最小/最大半径
            h, w = gray.shape[:2]
            min_r = max(20, int(min(w, h) * 0.08))
            max_r = max(50, int(min(w, h) * 0.6))

            circles = cv2.HoughCircles(
                edges_dilated,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=int(min_r * 0.8),
                param1=upper if upper>0 else 100,
                param2=30,
                minRadius=min_r,
                maxRadius=max_r
            )

            best_circle = None
            best_radius = 0
            best_confidence = 0.0

            if circles is not None:
                circles = np.round(circles[0]).astype(int)
                # 选择最大的圆，同时检查圆内亮度是否足够白
                for (x, y, r) in circles:
                    if x - r < 0 or x + r >= w or y - r < 0 or y + r >= h:
                        continue
                    mask = np.zeros_like(gray, dtype=np.uint8)
                    cv2.circle(mask, (x, y), r, (255,), -1)
                    mean_brightness = cv2.mean(gray, mask=mask)[0]
                    confidence = mean_brightness / 255.0
                    # 要求亮度较高以排除暗色大圆
                    if mean_brightness > 130 and r > best_radius:
                        best_radius = r
                        best_circle = (x, y, r)
                        best_confidence = confidence

            # 如果霍夫结果可用且通过亮度检查，返回最大圆
            if best_circle is not None:
                x, y, r = best_circle
                print(f"边缘+霍夫检测到圆: 圆心({x}, {y}), 半径{r}, 置信度{best_confidence:.2f}")
                return (x, y, r, best_confidence)

            # 霍夫失败后，使用轮廓作为回退（在边缘图或阈值图上查找大轮廓）
            # 先用较低阈值提取亮区域备用
            _, white_mask = cv2.threshold(blur, 160, 255, cv2.THRESH_BINARY)
            white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                # 找到面积最大的轮廓
                largest = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest)
                (cx, cy), radius = cv2.minEnclosingCircle(largest)
                if radius > min_r and area > (np.pi * (radius * 0.5) ** 2):
                    circularity = area / (np.pi * radius * radius) if radius > 0 else 0
                    mask = np.zeros_like(gray, dtype=np.uint8)
                    cv2.drawContours(mask, [largest], -1, (255,), -1)
                    mean_brightness = cv2.mean(gray, mask=mask)[0]
                    confidence = mean_brightness / 255.0
                    if circularity > 0.5 and mean_brightness > 120:
                        print(f"轮廓回退检测到圆: 圆心({cx:.1f}, {cy:.1f}), 半径{radius:.1f}, 圆度{circularity:.2f}")
                        return (float(cx), float(cy), float(radius), confidence)

            print("未检测到符合条件的白色圆盘（边缘法）")
            return None

        except Exception as e:
            print(f"检测白色圆盘时出错: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def on_canvas_click(self, event):
        """画布点击事件"""
        if self.selecting_area and self.preview_frame is not None:
            # 转换画布坐标到图像坐标
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            if canvas_width > 1 and canvas_height > 1:
                # 计算图像在画布中的显示位置和尺寸
                img_height, img_width = self.preview_frame.shape[:2]
                scale_x = canvas_width / img_width
                scale_y = canvas_height / img_height
                scale = min(scale_x, scale_y)
                
                display_width = int(img_width * scale)
                display_height = int(img_height * scale)
                display_x = (canvas_width - display_width) // 2
                display_y = (canvas_height - display_height) // 2
                
                # 转换坐标
                canvas_x = event.x - display_x
                canvas_y = event.y - display_y
                
                if 0 <= canvas_x <= display_width and 0 <= canvas_y <= display_height:
                    img_x = int(canvas_x / scale)
                    img_y = int(canvas_y / scale)
                    self.selection_start = (img_x, img_y)
                    self.selection_end = None
                    
                    # 设置圆心
                    self.circle_center = (img_x, img_y)
                    self.circle_radius = 0
    
    def on_canvas_drag(self, event):
        """画布拖拽事件"""
        if self.selecting_area and self.selection_start and self.preview_frame is not None:
            # 转换画布坐标到图像坐标
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            if canvas_width > 1 and canvas_height > 1:
                img_height, img_width = self.preview_frame.shape[:2]
                scale_x = canvas_width / img_width
                scale_y = canvas_height / img_height
                scale = min(scale_x, scale_y)
                
                display_width = int(img_width * scale)
                display_height = int(img_height * scale)
                display_x = (canvas_width - display_width) // 2
                display_y = (canvas_height - display_height) // 2
                
                canvas_x = event.x - display_x
                canvas_y = event.y - display_y
                
                if 0 <= canvas_x <= display_width and 0 <= canvas_y <= display_height:
                    img_x = int(canvas_x / scale)
                    img_y = int(canvas_y / scale)
                    
                    if self.circle_center:
                        # 计算半径
                        dx = img_x - self.circle_center[0]
                        dy = img_y - self.circle_center[1]
                        self.circle_radius = int((dx**2 + dy**2)**0.5)
                    
                    # 重新显示带有选择框的图像
                    self.update_selection_display()
    
    def calculate_scale_from_detection_area(self):
        """根据选择的检测区域自动计算比例尺"""
        if not self.detection_area:
            print("错误: 未设置检测区域")
            return False
        
        try:
            x1, y1, x2, y2 = self.detection_area
            area_width_px = abs(x2 - x1)
            area_height_px = abs(y2 - y1)
            
            print(f"检测区域尺寸: {area_width_px} x {area_height_px} 像素")
            
            # 获取圆盘直径
            try:
                disk_diameter_cm = float(self.disk_diameter_var.get())
            except (ValueError, AttributeError):
                disk_diameter_cm = 75.0  # 默认值
                print(f"使用默认圆盘直径: {disk_diameter_cm} cm")
            
            if disk_diameter_cm <= 0:
                print("错误: 圆盘直径必须大于0")
                return False
            
            # 计算直径的像素数
            # 假设用户选择的区域包含整个圆盘，使用较小的边作为直径
            diameter_px = min(area_width_px, area_height_px)
            
            # 如果区域接近正方形，使用平均值
            aspect_ratio = area_width_px / area_height_px
            if 0.8 <= aspect_ratio <= 1.2:
                diameter_px = (area_width_px + area_height_px) / 2
                print(f"检测区域接近正方形，使用平均直径: {diameter_px:.1f} 像素")
            else:
                print(f"检测区域为矩形，使用较小边作为直径: {diameter_px:.1f} 像素")
            
            # 计算比例尺：cm/像素
            self.scale_cm_per_pixel = disk_diameter_cm / diameter_px
            
            # 验证比例尺合理性
            if self.scale_cm_per_pixel <= 0 or self.scale_cm_per_pixel > 1:
                print(f"警告: 计算出的比例尺可能不合理: {self.scale_cm_per_pixel:.6f} cm/px")
                print("请检查圆盘直径设置和检测区域选择是否正确")
            
            # 更新显示
            self.scale_display_var.set(f"{self.scale_cm_per_pixel:.6f}")
            
            # 记录到统计信息
            scale_info = f"=== 比例尺计算 ===\n"
            scale_info += f"检测区域: {area_width_px}x{area_height_px} 像素\n"
            scale_info += f"估算直径: {diameter_px:.1f} 像素\n"
            scale_info += f"实际直径: {disk_diameter_cm} cm\n"
            scale_info += f"计算比例尺: {self.scale_cm_per_pixel:.6f} cm/px\n"
            scale_info += f"验证: 1像素 = {self.scale_cm_per_pixel*10:.2f} mm\n\n"
            self.update_stats(scale_info)
            
            print(f"比例尺计算成功: {self.scale_cm_per_pixel:.6f} cm/px")
            return True
            
        except Exception as e:
            print(f"比例尺计算错误: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def on_canvas_release(self, event):
        """画布释放事件（圆形模式）"""
        if self.selecting_area and self.selection_start:
            if self.circle_center and self.circle_radius > 10:
                # 圆形选择处理
                cx, cy = self.circle_center
                r = self.circle_radius
                
                # 设置检测区域为圆形的外接矩形
                x1, y1 = max(0, cx - r), max(0, cy - r)
                x2, y2 = cx + r, cy + r
                self.detection_area = (x1, y1, x2, y2)
                self.selecting_area = False
                
                # 自动计算比例尺
                if self.calculate_scale_from_detection_area():
                    self.area_label.config(text=f"✓ 圆形区域: 半径{r} 像素", foreground="green")
                    messagebox.showinfo("成功", f"圆形检测区域已设置!\n圆心: ({cx}, {cy})\n半径: {r} 像素\n自动计算比例尺: {self.scale_cm_per_pixel:.4f} cm/像素")
                else:
                    messagebox.showwarning("警告", "比例尺计算失败，请检查圆盘直径设置!")
            else:
                messagebox.showwarning("警告", "选择区域太小，请重新选择!")
    
    def update_selection_display(self):
        """更新选择框显示（圆形模式）"""
        if self.preview_frame is not None and self.selection_start:
            # 复制原图
            display_frame = self.preview_frame.copy()
            
            if self.circle_center and self.circle_radius > 0:
                # 绘制圆形选择框
                cv2.circle(display_frame, self.circle_center, self.circle_radius, (0, 255, 0), 2)
                # 绘制圆心
                cv2.circle(display_frame, self.circle_center, 3, (0, 255, 0), -1)
                cv2.putText(display_frame, "Circle Detection Area", 
                           (self.circle_center[0] - 50, self.circle_center[1] - self.circle_radius - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 显示
            self.display_frame(display_frame)
    
    def crop_to_detection_area(self, frame):
        """将帧裁剪到选定的检测区域"""
        if self.detection_area is None:
            return frame
        
        try:
            x1, y1, x2, y2 = self.detection_area
            
            # 确保坐标在图像范围内
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)
            
            # 裁剪图像到外接矩形
            cropped = frame[y1:y2, x1:x2]
            
            # 如果是圆形模式，应用圆形蒙版
            if (self.selection_mode == "circle" and 
                hasattr(self, 'circle_center') and hasattr(self, 'circle_radius') and
                self.circle_center and self.circle_radius > 0):
                
                # 创建圆形蒙版
                mask = np.zeros(cropped.shape[:2], dtype=np.uint8)
                # 计算相对于裁剪区域的圆心坐标
                relative_center = (self.circle_center[0] - x1, self.circle_center[1] - y1)
                cv2.circle(mask, relative_center, self.circle_radius, (255,), -1)
                
                # 应用蒙版
                if len(cropped.shape) == 3:
                    cropped = cv2.bitwise_and(cropped, cropped, mask=mask)
                else:
                    cropped = cv2.bitwise_and(cropped, cropped, mask=mask)
            
            # 保存裁剪偏移量，用于后续坐标转换
            self.crop_offset_x = x1
            self.crop_offset_y = y1
            
            return cropped
            
        except Exception as e:
            print(f"区域裁剪错误: {e}")
            return frame
    
    def calculate_movement_metrics(self, current_pos, frame_time):
        """计算运动指标 - 重新编写以修复距离和速度始终为0的问题"""
        # 检查比例尺是否设置
        if not hasattr(self, 'scale_cm_per_pixel') or self.scale_cm_per_pixel <= 0:
            print(f"警告: 比例尺未设置 scale_cm_per_pixel={getattr(self, 'scale_cm_per_pixel', 'None')}")
            return {
                'distance_cm': 0,
                'velocity_cm_s': 0,
                'total_distance_cm': 0
            }
        
        # 如果这是第一个检测点，无法计算距离和速度
        if len(self.mouse_positions) == 0:
            print(f"帧 {self.current_frame}: 第一个检测点，无法计算运动指标")
            return {
                'distance_cm': 0,
                'velocity_cm_s': 0,
                'total_distance_cm': self.total_distance
            }
        
        # 获取上一个位置和时间
        prev_pos = self.mouse_positions[-1]['position']
        prev_time = self.mouse_positions[-1]['time']
        
        # 计算距离（像素）
        dist_px = math.sqrt((current_pos[0] - prev_pos[0])**2 + (current_pos[1] - prev_pos[1])**2)
        
        # 转换为厘米
        dist_cm = dist_px * self.scale_cm_per_pixel
        
        # 计算时间间隔（秒）
        time_diff = frame_time - prev_time
        
        # 计算速度 (cm/s)
        if time_diff > 0:
            velocity = dist_cm / time_diff
        else:
            velocity = 0
            print(f"警告: 时间间隔为0或负数: {time_diff}")
        
        # 累计总距离
        self.total_distance += dist_cm
        
        # 输出详细调试信息
        print(f"帧 {self.current_frame}: 当前位置({current_pos[0]:.1f}, {current_pos[1]:.1f}), "
              f"上一位置({prev_pos[0]:.1f}, {prev_pos[1]:.1f}), "
              f"像素距离={dist_px:.2f}px, 真实距离={dist_cm:.4f}cm, "
              f"时间差={time_diff:.4f}s, 速度={velocity:.2f}cm/s, "
              f"总距离={self.total_distance:.4f}cm")
        
        return {
            'distance_cm': dist_cm,
            'velocity_cm_s': velocity,
            'total_distance_cm': self.total_distance
        }
    
    def draw_trajectory(self, frame):
        """在帧上绘制轨迹"""
        if len(self.trajectory_points) > 1:
            # 绘制轨迹线
            for i in range(1, len(self.trajectory_points)):
                pt1 = tuple(map(int, self.trajectory_points[i-1]))
                pt2 = tuple(map(int, self.trajectory_points[i]))
                cv2.line(frame, pt1, pt2, (0, 0, 255), 2)  # 红色轨迹线
            
            # 标记起点和终点
            if self.trajectory_points:
                start_point = tuple(map(int, self.trajectory_points[0]))
                end_point = tuple(map(int, self.trajectory_points[-1]))
                
                cv2.circle(frame, start_point, 8, (0, 255, 0), -1)  # 绿色起点
                cv2.circle(frame, end_point, 8, (255, 0, 0), -1)    # 蓝色当前位置
        
        # 绘制检测区域边界
        if self.detection_area:
            x1, y1, x2, y2 = self.detection_area
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)  # 黄色检测区域
            cv2.putText(frame, "Detection Area", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        return frame
    
    def start_analysis(self):
        """开始视频分析（支持单个或多个视频）"""
        if not self.model:
            messagebox.showwarning("警告", "请先选择并加载模型!")
            return
        
        if not self.video_files:
            messagebox.showwarning("警告", "请先选择视频文件!")
            return
        
        if not self.detection_area:
            messagebox.showwarning("警告", "请先选择检测区域!\n点击'选择检测区域'按钮来框选分析范围")
            return
        
        if self.is_detecting:
            messagebox.showinfo("提示", "分析正在进行中...")
            return
        
        # 重置状态
        self.reset_analysis_state()
        
        # 根据视频数量选择处理方式
        if len(self.video_files) == 1:
            # 单个视频分析
            analysis_thread = threading.Thread(target=self.analysis_worker, args=(self.video_files[0],))
            analysis_thread.daemon = True
            analysis_thread.start()
        else:
            # 多个视频分析
            analysis_thread = threading.Thread(target=self.multi_video_analysis_worker)
            analysis_thread.daemon = True
            analysis_thread.start()
    
    def multi_video_analysis_worker(self):
        """多个视频分析工作线程"""
        total_videos = len(self.video_files)
        
        for i, video_file in enumerate(self.video_files):
            if not self.is_detecting:
                break
                
            self.current_video_index = i
            video_name = os.path.basename(video_file)
            status_msg = f"多视频分析进度: {i+1}/{total_videos} - {video_name}"
            self.root.after(0, lambda msg=status_msg: self.status_var.set(msg))
            
            # 重置单个视频的状态
            self.reset_analysis_state()
            
            # 分析单个视频
            self.analysis_worker(video_file)
            
            # 自动保存结果
            if self.trajectory_data:
                # 保存到视频文件同目录
                video_dir = os.path.dirname(video_file)
                output_name = os.path.splitext(os.path.basename(video_file))[0]
                output_path = os.path.join(video_dir, f"{output_name}_analysis.xlsx")
                self.save_excel_report(output_path)
                
                # 保存轨迹视频
                video_output_path = os.path.join(video_dir, f"{output_name}_trajectory.mp4")
                self.save_trajectory_video(video_output_path)
        
        completion_msg = f"多视频分析完成! 处理了 {total_videos} 个视频"
        detail_msg = f"多视频分析完成!\n处理了 {total_videos} 个视频\n结果已保存到各视频文件同目录中"
        
        self.root.after(0, lambda msg=completion_msg: self.status_var.set(msg))
        self.root.after(0, lambda msg=detail_msg: messagebox.showinfo("完成", msg))
    
    def reset_analysis_state(self):
        """重置分析状态"""
        self.is_detecting = True
        self.is_paused = False
        self.result_frames = []
        self.detection_results = []
        self.trajectory_data = []
        self.current_frame = 0
        self.total_distance = 0
        self.mouse_positions = []
        self.trajectory_points = []
        self.movement_data = []
        self.velocity_data = []
        self.crop_offset_x = 0
        self.crop_offset_y = 0
    
    def analysis_worker(self, video_path):
        """分析工作线程"""
        try:
            print(f"开始分析视频: {video_path}")
            self.status_var.set(f"正在分析: {os.path.basename(video_path)}")
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise Exception(f"无法打开视频文件: {video_path}")
            
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
            self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            print(f"视频信息: {self.frame_width}x{self.frame_height}, {self.fps}fps, {self.total_frames}帧")
            
            # 更新进度条
            self.root.after(0, lambda: self.progress.configure(maximum=self.total_frames))
            
            area_detected = False
            frame_buffer = []  # 帧缓冲区
            
            while cap.isOpened() and self.is_detecting:
                # 检查暂停状态
                while self.is_paused and self.is_detecting:
                    time.sleep(0.1)  # 减少CPU占用
                
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.current_frame += 1
                frame_time = self.current_frame / self.fps
                
                # 检查是否设置了检测区域
                if self.detection_area and not area_detected:
                    area_detected = True
                    x1, y1, x2, y2 = self.detection_area
                    area_info = f"检测区域设置成功\n区域: ({x1},{y1}) - ({x2},{y2})\n比例: {self.scale_cm_per_pixel:.3f} cm/px\n"
                    self.root.after(0, lambda info=area_info: self.update_stats(info))
                    print(f"检测区域: ({x1},{y1}) - ({x2},{y2})")
                
                # 裁剪到检测区域，排除区域外干扰
                if area_detected:
                    # 切割出检测区域用于YOLO检测
                    cropped_frame = self.crop_to_detection_area(frame)
                    print(f"帧{self.current_frame}: 原图{frame.shape}, 切割后{cropped_frame.shape}")
                else:
                    cropped_frame = frame
                    self.crop_offset_x = 0
                    self.crop_offset_y = 0
                
                # 在切割后的圆盘图像上进行YOLO检测
                if self.model is not None:
                    results = self.model(
                        cropped_frame, 
                        conf=self.conf_threshold,
                        iou=self.iou_threshold,
                        verbose=False
                    )
                else:
                    # 如果模型未加载，跳过检测
                    continue
                
                # 处理检测结果
                mouse_detected = False
                for box in results[0].boxes:
                    if box is not None and len(box.xyxy) > 0:
                        # 获取边界框中心点（在切割图像中的坐标）
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2
                        
                        # 转换回原图坐标（加上裁剪偏移量）
                        original_center_x = center_x + self.crop_offset_x
                        original_center_y = center_y + self.crop_offset_y
                        
                        print(f"检测结果: 切割图坐标({center_x:.1f}, {center_y:.1f}) -> 原图坐标({original_center_x:.1f}, {original_center_y:.1f})")
                        
                        # 先计算运动指标（在添加新位置之前）
                        movement_metrics = self.calculate_movement_metrics((original_center_x, original_center_y), frame_time)
                        
                        # 然后记录鼠标位置（使用原图坐标）
                        mouse_pos = {
                            'frame': self.current_frame,
                            'time': frame_time,
                            'position': (original_center_x, original_center_y),
                            'confidence': float(box.conf)
                        }
                        self.mouse_positions.append(mouse_pos)
                        self.trajectory_points.append((original_center_x, original_center_y))
                        
                        # 保存数据（使用原图坐标）
                        # 计算相对于检测区域中心的坐标
                        if self.detection_area:
                            x1, y1, x2, y2 = self.detection_area
                            area_center_x = (x1 + x2) / 2
                            area_center_y = (y1 + y2) / 2
                            rel_x_cm = (original_center_x - area_center_x) * self.scale_cm_per_pixel
                            rel_y_cm = (original_center_y - area_center_y) * self.scale_cm_per_pixel
                        else:
                            rel_x_cm = original_center_x * self.scale_cm_per_pixel
                            rel_y_cm = original_center_y * self.scale_cm_per_pixel
                        
                        data_point = {
                            'frame': self.current_frame,
                            'time_s': frame_time,
                            'x_px': original_center_x,
                            'y_px': original_center_y,
                            'x_cm': rel_x_cm,
                            'y_cm': rel_y_cm,
                            'confidence': float(box.conf),
                            'distance_cm': movement_metrics['distance_cm'],
                            'velocity_cm_s': movement_metrics['velocity_cm_s'],
                            'total_distance_cm': movement_metrics['total_distance_cm']
                        }
                        self.trajectory_data.append(data_point)
                        
                        mouse_detected = True
                        break
                
                # 绘制轨迹 - 只在需要显示时绘制
                should_display = (self.current_frame % self.frame_skip_for_display == 0) or self.current_frame == 1
                
                if should_display:
                    annotated_frame = self.draw_trajectory(frame.copy())
                    
                    # 绘制检测框（在原图上显示）
                    if results[0].boxes is not None:
                        for box in results[0].boxes:
                            if box is not None and len(box.xyxy) > 0:
                                # 获取切割图像中的检测框坐标
                                x1, y1, x2, y2 = box.xyxy[0].tolist()
                                
                                # 转换回原图坐标
                                orig_x1 = x1 + self.crop_offset_x
                                orig_y1 = y1 + self.crop_offset_y
                                orig_x2 = x2 + self.crop_offset_x
                                orig_y2 = y2 + self.crop_offset_y
                                
                                # 在原图上绘制检测框
                                cv2.rectangle(annotated_frame, (int(orig_x1), int(orig_y1)), (int(orig_x2), int(orig_y2)), (0, 255, 255), 2)
                                cv2.putText(annotated_frame, f"Mouse {float(box.conf):.2f}", 
                                          (int(orig_x1), int(orig_y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    
                    # 只保存需要显示的帧
                    self.result_frames.append(annotated_frame.copy())
                    
                    # 更新UI - 减少频率
                    self.root.after(0, self.update_analysis_ui, annotated_frame, mouse_detected)
                else:
                    # 不显示时，仍然保存原始帧用于最终的轨迹视频生成
                    self.result_frames.append(frame.copy())
                    
                    # 只更新进度，不更新显示
                    if self.current_frame % 30 == 0:  # 每30帧更新一次进度
                        self.root.after(0, self.update_progress_only)
                
            cap.release()
            print("视频处理完成")
            
            if self.is_detecting:  # 正常完成
                # 对于多视频模式，不显示完成对话框
                show_dialog = len(self.video_files) == 1
                self.root.after(0, lambda: self.analysis_completed(show_dialog))
                
        except Exception as e:
            print(f"分析过程中出错: {e}")
            import traceback
            traceback.print_exc()
            
            error_msg = f"分析过程中出错:\n{str(e)}"
            self.root.after(0, lambda msg=error_msg: messagebox.showerror("错误", msg))
            self.is_detecting = False
            
            # 确保释放资源
            try:
                if 'cap' in locals():
                    cap.release()
            except:
                pass
    
    def update_progress_only(self):
        """仅更新进度条，不更新显示"""
        self.progress['value'] = self.current_frame
        progress_text = f"进度: {self.current_frame}/{self.total_frames} ({self.current_frame/self.total_frames*100:.1f}%)"
        self.progress_label.config(text=progress_text)
        
        # 简化的状态更新
        self.status_var.set(f"分析中... 帧 {self.current_frame}")
    
    def update_analysis_ui(self, frame, mouse_detected):
        """更新分析UI - 优化版本"""
        # 显示当前帧
        self.display_frame(frame)
        
        # 更新进度
        self.progress['value'] = self.current_frame
        progress_text = f"进度: {self.current_frame}/{self.total_frames} ({self.current_frame/self.total_frames*100:.1f}%)"
        self.progress_label.config(text=progress_text)
        
        # 更新状态
        status_text = f"分析中... 帧 {self.current_frame}"
        if mouse_detected:
            status_text += " - 检测到鼠标"
        self.status_var.set(status_text)
        
        # 简化统计信息更新 - 只显示基本信息
        if self.trajectory_data and len(self.trajectory_data) > 0:
            latest_data = self.trajectory_data[-1]
            
            stats_text = f"=== 实时分析 ===\n"
            stats_text += f"当前帧: {self.current_frame}/{self.total_frames}\n"
            stats_text += f"轨迹点数: {len(self.trajectory_points)}\n"
            stats_text += f"总距离: {self.total_distance:.2f} cm\n"
            stats_text += f"比例尺: {self.scale_cm_per_pixel:.4f} cm/px\n"
            
            # 只在有足够数据时计算统计信息
            if len(self.trajectory_data) > 10:
                recent_velocities = [d['velocity_cm_s'] for d in self.trajectory_data[-10:] if d['velocity_cm_s'] > 0]
                if recent_velocities:
                    avg_recent_velocity = sum(recent_velocities) / len(recent_velocities)
                    stats_text += f"近期平均速度: {avg_recent_velocity:.2f} cm/s\n"
            
            self.update_stats(stats_text)
    
    def display_frame(self, frame):
        """在画布上显示帧 - 优化版本"""
        try:
            # 获取画布尺寸
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            if canvas_width <= 1 or canvas_height <= 1:
                return
            
            # 计算缩放比例
            img_height, img_width = frame.shape[:2]
            scale_x = canvas_width / img_width
            scale_y = canvas_height / img_height
            scale = min(scale_x, scale_y)
            
            # 如果缩放比例很小，进一步降低分辨率以提高性能
            if scale < 0.5:
                # 先降采样，再缩放
                small_frame = cv2.resize(frame, (img_width//2, img_height//2))
                img_height, img_width = small_frame.shape[:2]
                scale = min(canvas_width / img_width, canvas_height / img_height)
                frame = small_frame
            
            # 调整图像尺寸
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            
            # 使用更快的缩放方法
            resized_frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            
            # 转换颜色空间和格式
            frame_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # 转换为tkinter可用的格式
            self.photo = ImageTk.PhotoImage(pil_image)
            
            # 清除画布并显示新图像
            self.canvas.delete("all")
            
            # 居中显示
            x = (canvas_width - new_width) // 2
            y = (canvas_height - new_height) // 2
            
            self.canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
            
        except Exception as e:
            print(f"显示帧错误: {e}")
    
    def toggle_pause(self):
        """切换暂停状态"""
        if self.is_detecting:
            self.is_paused = not self.is_paused
            status = "已暂停" if self.is_paused else "继续分析"
            self.status_var.set(f"分析{status}")
    
    def stop_detection(self):
        """停止分析"""
        self.is_detecting = False
        self.is_paused = False
        self.status_var.set("分析已停止")
    
    def analysis_completed(self, show_dialog=True):
        """分析完成"""
        self.is_detecting = False
        self.is_paused = False
        
        total_points = len(self.trajectory_points)
        self.status_var.set(f"分析完成! 共处理 {self.current_frame} 帧, 追踪到 {total_points} 个轨迹点")
        
        # 显示完成统计
        path_efficiency, straight_distance = self.calculate_path_efficiency()
        
        completion_stats = f"\n=== 分析完成 ===\n"
        completion_stats += f"处理帧数: {self.current_frame}\n"
        completion_stats += f"轨迹点数: {total_points}\n"
        completion_stats += f"总距离: {self.total_distance:.4f} cm\n"
        completion_stats += f"直线距离: {straight_distance:.4f} cm\n"
        completion_stats += f"路径效率: {path_efficiency:.4f} ({path_efficiency*100:.2f}%)\n"
        
        if self.trajectory_data:
            velocities = [d['velocity_cm_s'] for d in self.trajectory_data]
            avg_velocity = np.mean(velocities)
            max_velocity = max(velocities)
            completion_stats += f"平均速度: {avg_velocity:.4f} cm/s\n"
            completion_stats += f"最高速度: {max_velocity:.4f} cm/s\n"
            
            # 计算活动区域
            if len(self.trajectory_data) > 1:
                x_positions = [d['x_cm'] for d in self.trajectory_data]
                y_positions = [d['y_cm'] for d in self.trajectory_data]
                activity_area = (max(x_positions) - min(x_positions)) * (max(y_positions) - min(y_positions))
                completion_stats += f"活动区域: {activity_area:.2f} cm²\n"
        
        self.update_stats(completion_stats)
        
        # 只有单个视频分析或明确要求显示对话框时才显示
        if show_dialog and len(self.video_files) == 1:
            messagebox.showinfo("完成", f"🎉 轨迹分析完成!\n\n"
                                f"📊 基本统计:\n"
                                f"• 处理帧数: {self.current_frame} 帧\n"
                                f"• 轨迹点数: {total_points} 个\n"
                                f"• 分析时长: {self.current_frame/self.fps:.1f} 秒\n\n"
                                f"🏃 运动指标:\n"
                                f"• 总移动距离: {self.total_distance:.4f} cm\n"
                                f"• 直线距离: {straight_distance:.4f} cm\n"
                                f"• 路径效率: {path_efficiency:.4f} ({path_efficiency*100:.2f}%)\n"
                                f"• 平均速度: {avg_velocity:.4f} cm/s\n"
                                f"• 最高速度: {max_velocity:.4f} cm/s\n\n"
                                f"💾 可导出Excel报告查看详细数据")
    
    def export_trajectory_video(self):
        """导出轨迹视频"""
        if not self.result_frames:
            messagebox.showwarning("警告", "没有分析结果可导出!")
            return
        
        # 选择保存路径
        file_path = filedialog.asksaveasfilename(
            title="保存轨迹视频",
            defaultextension=".mp4",
            filetypes=[("MP4文件", "*.mp4"), ("AVI文件", "*.avi")]
        )
        
        if file_path:
            self.save_trajectory_video(file_path)
    
    def save_trajectory_video(self, file_path):
        """保存轨迹视频 - 重新生成完整轨迹"""
        try:
            self.status_var.set("正在生成轨迹视频...")
            self.root.update()
            
            # 重新读取视频并绘制完整轨迹
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise Exception("无法打开原视频文件")
            
            # 创建视频写入器
            fourcc = 0x7634706d  # 'mp4v' 的整数表示
            out = cv2.VideoWriter(file_path, fourcc, self.fps, (self.frame_width, self.frame_height))
            
            frame_count = 0
            trajectory_index = 0
            current_trajectory = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # 收集到当前帧为止的轨迹点
                while (trajectory_index < len(self.trajectory_data) and 
                       self.trajectory_data[trajectory_index]['frame'] <= frame_count):
                    current_trajectory.append((
                        self.trajectory_data[trajectory_index]['x_px'],
                        self.trajectory_data[trajectory_index]['y_px']
                    ))
                    trajectory_index += 1
                
                # 绘制轨迹
                if len(current_trajectory) > 1:
                    for i in range(1, len(current_trajectory)):
                        pt1 = tuple(map(int, current_trajectory[i-1]))
                        pt2 = tuple(map(int, current_trajectory[i]))
                        cv2.line(frame, pt1, pt2, (0, 0, 255), 2)  # 红色轨迹线
                
                # 绘制当前位置
                if current_trajectory:
                    current_pos = tuple(map(int, current_trajectory[-1]))
                    cv2.circle(frame, current_pos, 8, (255, 0, 0), -1)  # 蓝色当前位置
                
                # 绘制检测区域
                if self.detection_area:
                    x1, y1, x2, y2 = self.detection_area
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                
                out.write(frame)
                
                # 更新进度
                if frame_count % 30 == 0:
                    progress = (frame_count / self.total_frames) * 100
                    self.status_var.set(f"生成轨迹视频: {progress:.1f}%")
                    self.root.update()
            
            cap.release()
            out.release()
            
            self.status_var.set(f"轨迹视频导出完成: {os.path.basename(file_path)}")
            if len(self.video_files) > 1:
                pass  # 多视频模式下不显示消息框
            else:
                messagebox.showinfo("成功", f"轨迹视频已保存到:\n{file_path}")
            
        except Exception as e:
            messagebox.showerror("错误", f"导出轨迹视频失败:\n{str(e)}")
            if 'cap' in locals():
                cap.release()
            if 'out' in locals():
                out.release()
    
    def export_excel_report(self):
        """导出Excel报告"""
        if not self.trajectory_data:
            messagebox.showwarning("警告", "没有轨迹数据可导出!")
            return
        
        # 选择保存路径
        file_path = filedialog.asksaveasfilename(
            title="保存Excel分析报告",
            defaultextension=".xlsx",
            filetypes=[("Excel文件", "*.xlsx"), ("CSV文件", "*.csv")]
        )
        
        if file_path:
            self.save_excel_report(file_path)
    
    def export_trajectory_image(self):
        """导出轨迹图"""
        if not self.trajectory_points:
            messagebox.showwarning("警告", "没有轨迹数据可导出!")
            return
        
        # 选择保存路径
        file_path = filedialog.asksaveasfilename(
            title="保存轨迹图",
            defaultextension=".jpg",
            filetypes=[("JPEG文件", "*.jpg"), ("PNG文件", "*.png"), ("所有图片", "*.jpg *.png")]
        )
        
        if file_path:
            self.save_trajectory_image(file_path)
    
    def export_white_background_trajectory(self):
        """导出白色背景轨迹图"""
        if not self.trajectory_points:
            messagebox.showwarning("警告", "没有轨迹数据可导出!")
            return
        
        # 选择保存路径
        file_path = filedialog.asksaveasfilename(
            title="保存白色背景轨迹图",
            defaultextension=".png",
            filetypes=[("PNG文件", "*.png"), ("JPEG文件", "*.jpg"), ("所有图片", "*.jpg *.png")]
        )
        
        if file_path:
            self.save_white_background_trajectory(file_path)
    
    def calculate_path_efficiency(self):
        """计算路径效率"""
        if len(self.trajectory_points) < 2:
            return 0, 0
        
        # 计算起点到终点的直线距离
        start_point = self.trajectory_points[0]
        end_point = self.trajectory_points[-1]
        
        straight_distance_px = math.sqrt(
            (end_point[0] - start_point[0])**2 + 
            (end_point[1] - start_point[1])**2
        )
        straight_distance_cm = straight_distance_px * self.scale_cm_per_pixel
        
        # 路径效率 = 直线距离 / 实际路径距离
        if self.total_distance > 0:
            efficiency = straight_distance_cm / self.total_distance
        else:
            efficiency = 0
        
        return efficiency, straight_distance_cm
    
    def save_trajectory_image(self, file_path):
        """保存轨迹图 - 使用视频第一帧作为背景"""
        try:
            self.status_var.set("正在生成轨迹图...")
            self.root.update()
            
            # 获取原始视频第一帧作为背景
            cap = cv2.VideoCapture(self.video_path)
            ret, background_frame = cap.read()
            cap.release()
            
            if not ret or background_frame is None:
                # 如果无法读取原图，使用白色背景
                img_width = self.frame_width
                img_height = self.frame_height
                trajectory_img = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255
            else:
                # 使用视频第一帧作为背景
                trajectory_img = background_frame.copy()
            
            # 绘制轨迹线
            if len(self.trajectory_points) > 1:
                # 轨迹线统一使用红色
                for i in range(1, len(self.trajectory_points)):
                    pt1 = tuple(map(int, self.trajectory_points[i-1]))
                    pt2 = tuple(map(int, self.trajectory_points[i]))
                    
                    # 使用红色绘制轨迹线 (BGR格式: 蓝, 绿, 红)
                    cv2.line(trajectory_img, pt1, pt2, (0, 0, 255), 3)  # 增加线条粗细
                
                # 标记起点和终点
                start_point = tuple(map(int, self.trajectory_points[0]))
                end_point = tuple(map(int, self.trajectory_points[-1]))
                
                # 绿色起点
                cv2.circle(trajectory_img, start_point, 10, (0, 255, 0), -1)
                cv2.putText(trajectory_img, "Start", (start_point[0] + 15, start_point[1] - 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # 蓝色终点
                cv2.circle(trajectory_img, end_point, 10, (255, 0, 0), -1)
                cv2.putText(trajectory_img, "End", (end_point[0] + 15, end_point[1] + 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            
            # 绘制检测区域边界
            if self.detection_area:
                x1, y1, x2, y2 = self.detection_area
                cv2.rectangle(trajectory_img, (x1, y1), (x2, y2), (255, 255, 0), 3)  # 黄色边框
                cv2.putText(trajectory_img, f"Detection Area", 
                           (x1, y1 - 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            # 添加统计信息到图像上（简化版）
            if self.trajectory_data:
                stats_y = 30
                line_height = 30
                
                # 创建半透明背景
                overlay = trajectory_img.copy()
                cv2.rectangle(overlay, (10, 10), (500, 180), (0, 0, 0), -1)  # 黑色背景
                trajectory_img = cv2.addWeighted(trajectory_img, 0.7, overlay, 0.3, 0)
                
                # 添加统计文本（白色字体）
                stats_info = [
                    f"Video: {os.path.basename(self.video_path)}",
                    f"Total Distance: {self.total_distance:.2f} cm",
                    f"Trajectory Points: {len(self.trajectory_points)}",
                    f"Duration: {self.total_frames / self.fps:.1f} seconds",
                ]
                
                if len(self.trajectory_data) > 1:
                    velocities = [d['velocity_cm_s'] for d in self.trajectory_data]
                    avg_velocity = np.mean(velocities)
                    max_velocity = max(velocities)
                    stats_info.extend([
                        f"Avg Speed: {avg_velocity:.2f} cm/s",
                        f"Max Speed: {max_velocity:.2f} cm/s"
                    ])
                
                for i, info in enumerate(stats_info):
                    cv2.putText(trajectory_img, info, (20, stats_y + i * line_height), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 添加比例尺
            if self.detection_area and self.scale_cm_per_pixel > 0:
                scale_length_cm = 10  # 10厘米比例尺
                scale_length_px = int(scale_length_cm / self.scale_cm_per_pixel)
                
                img_height, img_width = trajectory_img.shape[:2]
                scale_start = (img_width - 180, img_height - 60)
                scale_end = (scale_start[0] + scale_length_px, scale_start[1])
                
                # 绘制比例尺（白色）
                cv2.line(trajectory_img, scale_start, scale_end, (255, 255, 255), 4)
                cv2.line(trajectory_img, (scale_start[0], scale_start[1] - 8), 
                        (scale_start[0], scale_start[1] + 8), (255, 255, 255), 3)
                cv2.line(trajectory_img, (scale_end[0], scale_end[1] - 8), 
                        (scale_end[0], scale_end[1] + 8), (255, 255, 255), 3)
                
                cv2.putText(trajectory_img, f"{scale_length_cm} cm", 
                           (scale_start[0], scale_start[1] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # 保存图像
            cv2.imwrite(file_path, trajectory_img)
            
            self.status_var.set(f"轨迹图导出完成: {os.path.basename(file_path)}")
            if hasattr(self, 'video_files') and len(self.video_files) > 1:
                pass  # 多视频模式下不显示消息框
            else:
                messagebox.showinfo("成功", f"轨迹图已保存到:\n{file_path}")
            
        except Exception as e:
            error_msg = f"导出轨迹图失败: {str(e)}"
            self.status_var.set(error_msg)
            if hasattr(self, 'video_files') and len(self.video_files) <= 1:
                messagebox.showerror("错误", error_msg)
    
    def save_excel_report(self, file_path):
        """保存Excel报告 - 简化版，只保留关键指标"""
        try:
            # 计算路径效率
            path_efficiency, straight_distance = self.calculate_path_efficiency()
            
            # 计算平均速度
            avg_velocity = np.mean([d['velocity_cm_s'] for d in self.trajectory_data]) if self.trajectory_data else 0
            
            # 只保留4个关键指标
            summary_data = {
                '指标': [
                    '总距离(cm)',
                    '平均速度(cm/s)', 
                    '直线距离(cm)',
                    '相对路径'
                ],
                '数值': [
                    round(self.total_distance, 4),
                    round(avg_velocity, 4),
                    round(straight_distance, 4),
                    round(path_efficiency, 4)
                ]
            }
            
            summary_df = pd.DataFrame(summary_data)
            
            # 保存到Excel - 只保存简化的汇总数据
            if file_path.endswith('.xlsx'):
                with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
                    summary_df.to_excel(writer, sheet_name='关键指标', index=False)
            else:
                # CSV格式
                summary_df.to_csv(file_path, index=False, encoding='utf-8-sig')
            
            self.status_var.set(f"Excel报告导出完成: {os.path.basename(file_path)}")
            if len(self.video_files) > 1:
                pass  # 多视频模式下不显示消息框
            else:
                messagebox.showinfo("成功", f"Excel分析报告已保存到:\n{file_path}")
            
        except Exception as e:
            messagebox.showerror("错误", f"导出Excel报告失败:\n{str(e)}")
    
    # ...existing code...
    def select_all_export_options(self):
        """全选导出选项"""
        self.export_video.set(True)
        self.export_trajectory.set(True)
        self.export_white_trajectory.set(True)
        self.export_data.set(True)
    
    def deselect_all_export_options(self):
        """取消全选导出选项"""
        self.export_video.set(False)
        self.export_trajectory.set(False)
        self.export_white_trajectory.set(False)
        self.export_data.set(False)
    
    def select_images_data_only(self):
        """仅选择图片和数据"""
        self.export_video.set(False)
        self.export_trajectory.set(True)
        self.export_white_trajectory.set(True)
        self.export_data.set(True)
    
    def save_white_background_trajectory(self, file_path):
        """保存白色背景轨迹图 - 专门用于生成纯白背景的轨迹图"""
        try:
            self.status_var.set("正在生成白色背景轨迹图...")
            self.root.update()
            
            # 强制使用白色背景
            img_width = self.frame_width
            img_height = self.frame_height
            trajectory_img = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255  # 纯白背景
            
            # 绘制检测区域边界（如果有）
            if self.detection_area:
                x1, y1, x2, y2 = self.detection_area
                cv2.rectangle(trajectory_img, (x1, y1), (x2, y2), (200, 200, 200), 2)  # 浅灰色边框
                cv2.putText(trajectory_img, "Detection Area", 
                           (x1, y1 - 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)  # 灰色文字
            
            # 绘制轨迹线
            if len(self.trajectory_points) > 1:
                # 轨迹线使用鲜明的红色
                for i in range(1, len(self.trajectory_points)):
                    pt1 = tuple(map(int, self.trajectory_points[i-1]))
                    pt2 = tuple(map(int, self.trajectory_points[i]))
                    
                    # 使用红色绘制轨迹线 (BGR格式: 蓝, 绿, 红)
                    cv2.line(trajectory_img, pt1, pt2, (0, 0, 255), 4)  # 更粗的红色线条
                
                # 标记起点和终点
                start_point = tuple(map(int, self.trajectory_points[0]))
                end_point = tuple(map(int, self.trajectory_points[-1]))
                
                # 绿色起点
                cv2.circle(trajectory_img, start_point, 12, (0, 200, 0), -1)
                cv2.putText(trajectory_img, "START", (start_point[0] + 20, start_point[1] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 150, 0), 3)
                
                # 蓝色终点
                cv2.circle(trajectory_img, end_point, 12, (255, 100, 0), -1)
                cv2.putText(trajectory_img, "END", (end_point[0] + 20, end_point[1] + 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 50, 0), 3)
            
            # 添加标题和基本信息（简化版，黑色字体）
            if self.trajectory_data:
                # 添加标题
                title_text = f"Mouse Trajectory - {os.path.splitext(os.path.basename(self.video_path))[0]}"
                cv2.putText(trajectory_img, title_text, (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
                
                # 添加基本统计信息
                stats_info = [
                    f"Total Distance: {self.total_distance:.2f} cm",
                    f"Trajectory Points: {len(self.trajectory_points)}",
                    f"Duration: {self.total_frames / self.fps:.1f} seconds"
                ]
                
                if len(self.trajectory_data) > 1:
                    velocities = [d['velocity_cm_s'] for d in self.trajectory_data]
                    avg_velocity = np.mean(velocities)
                    max_velocity = max(velocities)
                    stats_info.extend([
                        f"Avg Speed: {avg_velocity:.2f} cm/s",
                        f"Max Speed: {max_velocity:.2f} cm/s"
                    ])
                
                # 在图像底部添加统计信息
                for i, info in enumerate(stats_info):
                    y_pos = img_height - 120 + i * 25
                    cv2.putText(trajectory_img, info, (50, y_pos), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            # 添加比例尺（如果有）
            if self.detection_area and self.scale_cm_per_pixel > 0:
                scale_length_cm = 10  # 10厘米比例尺
                scale_length_px = int(scale_length_cm / self.scale_cm_per_pixel)
                
                scale_start = (img_width - 200, img_height - 80)
                scale_end = (scale_start[0] + scale_length_px, scale_start[1])
                
                # 绘制比例尺（黑色）
                cv2.line(trajectory_img, scale_start, scale_end, (0, 0, 0), 4)
                cv2.line(trajectory_img, (scale_start[0], scale_start[1] - 10), 
                        (scale_start[0], scale_start[1] + 10), (0, 0, 0), 3)
                cv2.line(trajectory_img, (scale_end[0], scale_end[1] - 10), 
                        (scale_end[0], scale_end[1] + 10), (0, 0, 0), 3)
                
                cv2.putText(trajectory_img, f"{scale_length_cm} cm", 
                           (scale_start[0], scale_start[1] - 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            
            # 保存图像
            cv2.imwrite(file_path, trajectory_img)
            
            self.status_var.set(f"白色背景轨迹图导出完成: {os.path.basename(file_path)}")
            if hasattr(self, 'video_files') and len(self.video_files) > 1:
                pass  # 多视频模式下不显示消息框
            else:
                messagebox.showinfo("成功", f"白色背景轨迹图已保存到:\n{file_path}")
            
        except Exception as e:
            error_msg = f"导出白色背景轨迹图失败: {str(e)}"
            self.status_var.set(error_msg)
            if hasattr(self, 'video_files') and len(self.video_files) <= 1:
                messagebox.showerror("错误", error_msg)
    
    def smart_batch_export(self):
        """智能批量导出 - 根据选择的选项导出"""
        try:
            if not self.video_files:
                messagebox.showwarning("警告", "没有加载的视频文件")
                return
            
            # 检查是否至少选择了一个导出选项
            if not (self.export_video.get() or self.export_trajectory.get() or 
                    self.export_white_trajectory.get() or self.export_data.get()):
                messagebox.showwarning("警告", "请至少选择一种导出内容!")
                return
            
            # 检查必要条件
            if not self.model:
                messagebox.showwarning("警告", "请先选择并加载模型!")
                return
            
            if not self.detection_area:
                messagebox.showwarning("警告", "请先选择检测区域!\n点击'选择检测区域'按钮来框选分析范围")
                return
            
            # 选择导出目录
            export_dir = filedialog.askdirectory(title="选择批量导出目录")
            if not export_dir:
                return
            
            # 创建批量导出文件夹
            batch_dir = os.path.join(export_dir, f"smart_batch_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            os.makedirs(batch_dir, exist_ok=True)
            
            total_videos = len(self.video_files)
            exported_count = 0
            failed_videos = []
            per_video_summaries = []  # 收集每个视频的汇总信息
            
            # 保存原始状态
            original_video = self.video_path
            original_index = self.current_video_index
            
            # 生成导出选项说明
            export_types = []
            if self.export_video.get():
                export_types.append("轨迹视频")
            if self.export_trajectory.get():
                export_types.append("轨迹图片")
            if self.export_white_trajectory.get():
                export_types.append("白底轨迹图")
            if self.export_data.get():
                export_types.append("数据报告")
            
            export_description = " + ".join(export_types)
            
            self.status_var.set(f"开始智能批量导出: {export_description}")
            
            for i, video_file in enumerate(self.video_files):
                try:
                    # 设置当前视频
                    self.current_video_index = i
                    self.video_path = video_file
                    
                    self.status_var.set(f"正在分析 {i+1}/{total_videos}: {os.path.basename(video_file)}")
                    self.root.update()
                    
                    # 重置分析状态
                    self.reset_analysis_state()
                    
                    # 运行完整分析
                    self.analysis_worker(video_file)
                    
                    # 检查分析结果
                    if not hasattr(self, 'trajectory_data') or not self.trajectory_data or not hasattr(self, 'trajectory_points') or not self.trajectory_points:
                        failed_videos.append(f"{os.path.basename(video_file)} - 分析未产生有效数据")
                        continue
                    
                    # 根据选择导出相应内容
                    self.status_var.set(f"正在导出 {i+1}/{total_videos}: {os.path.basename(video_file)}")
                    self.root.update()
                    
                    # 生成文件名前缀
                    video_name = os.path.splitext(os.path.basename(video_file))[0]
                    
                    # 根据选择导出相应内容
                    if self.export_trajectory.get():
                        trajectory_img_path = os.path.join(batch_dir, f"{video_name}_trajectory.png")
                        self.save_trajectory_image(trajectory_img_path)
                    
                    if self.export_white_trajectory.get():
                        white_trajectory_path = os.path.join(batch_dir, f"{video_name}_white_trajectory.png")
                        self.save_white_background_trajectory(white_trajectory_path)
                    
                    if self.export_data.get():
                        excel_path = os.path.join(batch_dir, f"{video_name}_data.xlsx")
                        self.save_excel_report(excel_path)
                        # 读取该Excel的关键指标，加入汇总
                        try:
                            summary_row = self._extract_summary_from_excel(excel_path, video_name)
                            if summary_row:
                                per_video_summaries.append(summary_row)
                        except Exception as e:
                            failed_videos.append(f"{video_name} - 汇总读取失败: {str(e)}")
                    
                    if self.export_video.get():
                        video_output_path = os.path.join(batch_dir, f"{video_name}_trajectory.mp4")
                        self.save_trajectory_video(video_output_path)
                    
                    exported_count += 1
                    
                    # 更新进度
                    progress_msg = f"已完成 {exported_count}/{total_videos} 个视频的分析和导出"
                    self.status_var.set(progress_msg)
                    self.root.update()
                    
                except Exception as e:
                    failed_videos.append(f"{os.path.basename(video_file)} - {str(e)}")
                    print(f"处理视频 {video_file} 时出错: {e}")
                    continue
            
            # 恢复原来的视频状态
            if original_video:
                self.current_video_index = original_index
                self.video_path = original_video
            
            # 在批量结束后，若有数据报告，则生成汇总Excel
            try:
                if self.export_data.get() and per_video_summaries:
                    import pandas as pd
                    # 自然排序，确保包含数字的文件名按人类直觉排序
                    def _nat_key(s: str):
                        parts = re.split(r'(\d+)', s)
                        return [int(p) if p.isdigit() else p.lower() for p in parts]

                    per_video_summaries_sorted = sorted(
                        per_video_summaries,
                        key=lambda r: _nat_key(r.get('video_name', ''))
                    )

                    summary_df = pd.DataFrame(per_video_summaries_sorted)

                    # 强制关键数值列为数值类型，避免Excel中作为文本导致排序或显示异常
                    for col in ['total_distance_cm', 'avg_velocity_cm_s', 'straight_distance_cm', 'path_efficiency']:
                        if col in summary_df.columns:
                            summary_df[col] = pd.to_numeric(summary_df[col], errors='coerce')

                    # 显式生成稳定“序号”列（1..N），避免依赖Excel行号或索引
                    summary_df.insert(0, '序号', range(1, len(summary_df) + 1))
                    summary_path = os.path.join(batch_dir, "summary.xlsx")
                    with pd.ExcelWriter(summary_path, engine='openpyxl') as writer:
                        summary_df.to_excel(writer, sheet_name='汇总', index=False)
            except Exception as e:
                failed_videos.append(f"生成汇总失败: {str(e)}")

            # 显示最终结果
            result_msg = f"智能批量导出完成!\n\n导出内容: {export_description}\n成功处理: {exported_count} 个视频\n导出位置: {batch_dir}"
            if failed_videos:
                result_msg += f"\n\n失败的文件 ({len(failed_videos)} 个):\n" + "\n".join(failed_videos)
            
            self.status_var.set(f"智能批量处理完成: {exported_count}/{total_videos}")
            messagebox.showinfo("智能批量处理结果", result_msg)
            
            # 打开导出目录
            if messagebox.askyesno("打开目录", "是否打开导出目录查看结果?"):
                os.startfile(batch_dir)
                
        except Exception as e:
            error_msg = f"智能批量处理过程中发生错误: {str(e)}"
            self.status_var.set(error_msg)
            messagebox.showerror("错误", error_msg)

    def _extract_summary_from_excel(self, excel_path, video_name):
        """从单个视频的Excel报告中提取关键指标，返回字典行。"""
        try:
            import pandas as pd
            df = pd.read_excel(excel_path, sheet_name='关键指标')
            # 期望有两列：指标、数值
            kv = {row['指标']: row['数值'] for _, row in df.iterrows() if '指标' in df.columns and '数值' in df.columns}
            row = {
                'video_name': video_name,
                'total_distance_cm': kv.get('总距离(cm)', None),
                'avg_velocity_cm_s': kv.get('平均速度(cm/s)', None),
                'straight_distance_cm': kv.get('直线距离(cm)', None),
                'path_efficiency': kv.get('相对路径', None),
            }
            return row
        except Exception as e:
            print(f"读取Excel汇总失败: {excel_path}, 错误: {e}")
            return None

    def update_stats(self, text):
        """更新统计信息"""
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(1.0, text)

def main():
    """主函数"""
    root = tk.Tk()
    app = EnhancedMouseTracker(root)
    
    # 设置窗口图标和属性
    try:
        root.iconbitmap('icon.ico')  # 如果有图标文件
    except:
        pass
    
    # 居中显示窗口
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f"{width}x{height}+{x}+{y}")
    
    root.mainloop()

if __name__ == "__main__":
    main()
