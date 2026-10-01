
import os
import json
import shutil
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO
import yaml
from pathlib import Path
import torch

class MouseDetectionSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("小鼠鼻子检测系统 v2.0")
        self.root.geometry("1200x800")
        
        # 系统状态
        self.video_list = []  # 视频文件列表
        self.current_video = None
        self.current_dataset_path = None
        self.current_model_path = None
        
        # 标注相关变量
        self.current_image_index = 0
        self.images = []
        self.annotations = {}
        self.annotation_mode = "nose"  # 默认使用鼻子点标注模式
        self.current_bbox = None
        self.current_nose = None
        
        # 画布相关
        self.canvas_image = None
        self.photo_image = None
        
        self.setup_ui()
        self.bind_events()
        self.check_gpu_status()  # 检查GPU状态
        
    def check_gpu_status(self):
        """检查GPU状态"""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory // 1024**3
                print(f"✅ GPU可用: {gpu_name} ({gpu_memory}GB显存)")
            else:
                print("⚠️  GPU不可用，将使用CPU训练")
        except ImportError:
            print("⚠️  PyTorch未安装或版本不兼容")
        
    def setup_ui(self):
        """设置用户界面"""
        # 创建主选项卡
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 标签页1：视频管理和抽帧
        self.setup_video_tab()
        
        # 标签页2：数据标注
        self.setup_annotation_tab()
        
        # 标签页3：模型训练
        self.setup_training_tab()
        
        # 标签页4：视频推理
        self.setup_inference_tab()
        
    def setup_video_tab(self):
        """设置视频管理标签页"""
        video_frame = ttk.Frame(self.notebook)
        self.notebook.add(video_frame, text="📹 视频管理")
        
        # 视频列表区域
        list_frame = ttk.LabelFrame(video_frame, text="视频文件列表")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 视频列表
        self.video_listbox = tk.Listbox(list_frame, height=10)
        self.video_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 滚动条
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.video_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.video_listbox.config(yscrollcommand=scrollbar.set)
        
        # 视频操作按钮
        video_btn_frame = ttk.Frame(video_frame)
        video_btn_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Button(video_btn_frame, text="添加视频", command=self.add_videos).pack(side=tk.LEFT, padx=5)
        ttk.Button(video_btn_frame, text="移除视频", command=self.remove_video).pack(side=tk.LEFT, padx=5)
        ttk.Button(video_btn_frame, text="清空列表", command=self.clear_videos).pack(side=tk.LEFT, padx=5)
        
        # 抽帧设置区域
        extract_frame = ttk.LabelFrame(video_frame, text="抽帧设置")
        extract_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 抽帧间隔设置
        ttk.Label(extract_frame, text="抽帧间隔(帧):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.frame_interval_var = tk.StringVar(value="30")
        ttk.Entry(extract_frame, textvariable=self.frame_interval_var, width=10).grid(row=0, column=1, padx=5, pady=5)
        
        # 输出目录
        ttk.Label(extract_frame, text="输出目录:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.output_dir_var = tk.StringVar(value="./datasets")
        ttk.Entry(extract_frame, textvariable=self.output_dir_var, width=40).grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(extract_frame, text="浏览", command=self.browse_output_dir).grid(row=1, column=2, padx=5, pady=5)
        
        # 抽帧按钮
        ttk.Button(extract_frame, text="开始抽帧", command=self.extract_frames).grid(row=2, column=1, padx=5, pady=10)
        
        # 进度条
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(extract_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=3, column=0, columnspan=3, sticky=tk.EW, padx=5, pady=5)
        
        # 状态标签
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(extract_frame, textvariable=self.status_var).grid(row=4, column=0, columnspan=3, padx=5, pady=5)
        
    def setup_annotation_tab(self):
        """设置数据标注标签页"""
        annotation_frame = ttk.Frame(self.notebook)
        self.notebook.add(annotation_frame, text="🏷️ 数据标注")
        
        # 数据集选择区域
        dataset_frame = ttk.LabelFrame(annotation_frame, text="数据集管理")
        dataset_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Button(dataset_frame, text="新建数据集", command=self.create_new_dataset).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(dataset_frame, text="打开数据集", command=self.open_dataset).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(dataset_frame, text="添加图片到数据集", command=self.add_images_to_dataset).pack(side=tk.LEFT, padx=5, pady=5)
        
        # 当前数据集信息
        self.dataset_info_var = tk.StringVar(value="未选择数据集")
        ttk.Label(dataset_frame, textvariable=self.dataset_info_var).pack(side=tk.LEFT, padx=20)
        
        # 标注区域
        annotation_main_frame = ttk.Frame(annotation_frame)
        annotation_main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 左侧：图片列表和控制（添加滚动功能）
        left_frame_container = ttk.Frame(annotation_main_frame)
        left_frame_container.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        
        # 创建带滚动条的Canvas容器
        left_canvas = tk.Canvas(left_frame_container, width=320, highlightthickness=0)
        left_scrollbar = ttk.Scrollbar(left_frame_container, orient="vertical", command=left_canvas.yview)
        left_scrollable_frame = ttk.Frame(left_canvas)
        
        left_scrollable_frame.bind(
            "<Configure>",
            lambda e: left_canvas.configure(scrollregion=left_canvas.bbox("all"))
        )
        
        left_canvas.create_window((0, 0), window=left_scrollable_frame, anchor="nw")
        left_canvas.configure(yscrollcommand=left_scrollbar.set)
        
        left_canvas.pack(side="left", fill="both", expand=True)
        left_scrollbar.pack(side="right", fill="y")
        
        # 绑定鼠标滚轮事件
        def _on_mousewheel(event):
            left_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        left_canvas.bind("<MouseWheel>", _on_mousewheel)
        
        # 使用scrollable_frame作为父容器
        left_frame = left_scrollable_frame
        
        # 图片列表
        ttk.Label(left_frame, text="图片列表:").pack(anchor=tk.W)
        self.image_listbox = tk.Listbox(left_frame, width=30, height=15)
        self.image_listbox.pack(fill=tk.Y, expand=True, pady=5)
        self.image_listbox.bind('<<ListboxSelect>>', self.on_image_select)
        
        # 标注模式选择
        mode_frame = ttk.LabelFrame(left_frame, text="标注模式")
        mode_frame.pack(fill=tk.X, pady=5)
        
        self.mode_var = tk.StringVar(value="nose")  # 默认选择鼻子点标注
        ttk.Radiobutton(mode_frame, text="鼻子点标注 (1)", variable=self.mode_var, value="nose", command=self.change_annotation_mode).pack(anchor=tk.W)
        ttk.Radiobutton(mode_frame, text="边界框标注 (2)", variable=self.mode_var, value="bbox", command=self.change_annotation_mode).pack(anchor=tk.W)
        
        # 关键点大小设置
        size_frame = ttk.Frame(mode_frame)
        size_frame.pack(fill=tk.X, pady=2)
        ttk.Label(size_frame, text="关键点大小:").pack(side=tk.LEFT)
        self.keypoint_size_var = tk.StringVar(value="8")
        size_spinbox = ttk.Spinbox(size_frame, from_=3, to=20, width=5, textvariable=self.keypoint_size_var)
        size_spinbox.pack(side=tk.LEFT, padx=5)
        
        # 添加标注说明
        ttk.Label(mode_frame, text="需要手动标注边界框和关键点", 
                 font=("微软雅黑", 8), foreground="blue").pack(anchor=tk.W, pady=2)
        
        # 控制按钮
        control_frame = ttk.LabelFrame(left_frame, text="控制")
        control_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(control_frame, text="上一张 (A)", command=self.prev_image).pack(fill=tk.X, pady=2)
        ttk.Button(control_frame, text="下一张 (D)", command=self.next_image).pack(fill=tk.X, pady=2)
        ttk.Button(control_frame, text="保存标注 (S)", command=self.save_annotations).pack(fill=tk.X, pady=2)
        ttk.Button(control_frame, text="清除标注 (C)", command=self.clear_current_annotation).pack(fill=tk.X, pady=2)
        
        # 数据集生成
        generate_frame = ttk.LabelFrame(left_frame, text="数据集生成")
        generate_frame.pack(fill=tk.X, pady=5)
        
        # 边界框生成选项
        self.auto_bbox_var = tk.BooleanVar(value=False)  # 默认不自动生成边界框
        ttk.Checkbutton(generate_frame, text="自动生成边界框", variable=self.auto_bbox_var).pack(anchor=tk.W, pady=2)
        
        # 说明文字
        info_label = ttk.Label(generate_frame, text="✓ 不勾选：手动标注边界框和关键点\n✗ 勾选：围绕关键点生成80x80边界框", 
                              font=("微软雅黑", 8), foreground="gray")
        info_label.pack(anchor=tk.W, pady=2)
        
        ttk.Button(generate_frame, text="生成YOLO数据集", command=self.generate_yolo_dataset).pack(fill=tk.X, pady=2)
        
        # 右侧：图片显示和标注
        right_frame = ttk.Frame(annotation_main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        # 图片显示区域
        canvas_frame = ttk.LabelFrame(right_frame, text="图片标注区域")
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.annotation_canvas = tk.Canvas(canvas_frame, bg='white', width=800, height=600)
        self.annotation_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 绑定鼠标事件
        self.annotation_canvas.bind("<Button-1>", self.on_canvas_click)
        self.annotation_canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.annotation_canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        
    def setup_training_tab(self):
        """设置模型训练标签页"""
        training_frame = ttk.Frame(self.notebook)
        self.notebook.add(training_frame, text="🚀 模型训练")
        
        # 训练设置区域
        settings_frame = ttk.LabelFrame(training_frame, text="训练设置")
        settings_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 数据集路径
        ttk.Label(settings_frame, text="数据集路径:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.train_dataset_var = tk.StringVar()
        ttk.Entry(settings_frame, textvariable=self.train_dataset_var, width=50).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(settings_frame, text="浏览", command=self.browse_training_dataset).grid(row=0, column=2, padx=5, pady=5)
        
        # 模型选择
        ttk.Label(settings_frame, text="基础模型:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.model_choice_var = tk.StringVar(value="yolo11n-pose.pt")
        model_combo = ttk.Combobox(settings_frame, textvariable=self.model_choice_var, width=20)
        model_combo['values'] = ("yolo11n-pose.pt", "yolo11s-pose.pt", "yolo11m-pose.pt", "yolo11l-pose.pt")
        model_combo.grid(row=1, column=1, padx=5, pady=5, sticky=tk.W)
        
        # 训练参数
        params_frame = ttk.LabelFrame(settings_frame, text="训练参数")
        params_frame.grid(row=2, column=0, columnspan=3, sticky=tk.EW, padx=5, pady=5)
        
        # Epochs
        ttk.Label(params_frame, text="训练轮数:").grid(row=0, column=0, padx=5, pady=2, sticky=tk.W)
        self.epochs_var = tk.StringVar(value="100")
        ttk.Entry(params_frame, textvariable=self.epochs_var, width=10).grid(row=0, column=1, padx=5, pady=2)
        
        # Batch size
        ttk.Label(params_frame, text="批次大小:").grid(row=0, column=2, padx=5, pady=2, sticky=tk.W)
        self.batch_var = tk.StringVar(value="16")
        ttk.Entry(params_frame, textvariable=self.batch_var, width=10).grid(row=0, column=3, padx=5, pady=2)
        
        # Image size
        ttk.Label(params_frame, text="图像尺寸:").grid(row=1, column=0, padx=5, pady=2, sticky=tk.W)
        self.imgsz_var = tk.StringVar(value="640")
        ttk.Entry(params_frame, textvariable=self.imgsz_var, width=10).grid(row=1, column=1, padx=5, pady=2)
        
        # Learning rate
        ttk.Label(params_frame, text="学习率:").grid(row=1, column=2, padx=5, pady=2, sticky=tk.W)
        self.lr_var = tk.StringVar(value="0.01")
        ttk.Entry(params_frame, textvariable=self.lr_var, width=10).grid(row=1, column=3, padx=5, pady=2)
        
        # 设备选择
        ttk.Label(params_frame, text="计算设备:").grid(row=2, column=0, padx=5, pady=2, sticky=tk.W)
        self.device_var = tk.StringVar(value="auto")
        device_combo = ttk.Combobox(params_frame, textvariable=self.device_var, width=10)
        device_combo['values'] = ("auto", "0", "cpu")  # 修改device选项，使用"0"代替"cuda:0"
        device_combo.grid(row=2, column=1, padx=5, pady=2)
        
        # 训练控制
        control_frame = ttk.Frame(training_frame)
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.train_button = ttk.Button(control_frame, text="开始训练", command=self.start_training)
        self.train_button.pack(side=tk.LEFT, padx=5)
        
        self.stop_button = ttk.Button(control_frame, text="停止训练", command=self.stop_training, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=5)
        
        # 训练日志
        log_frame = ttk.LabelFrame(training_frame, text="训练日志")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.training_log = tk.Text(log_frame, height=15)
        self.training_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 日志滚动条
        log_scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.training_log.yview)
        log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.training_log.config(yscrollcommand=log_scrollbar.set)
        
    def setup_inference_tab(self):
        """设置视频推理标签页"""
        inference_frame = ttk.Frame(self.notebook)
        self.notebook.add(inference_frame, text="🎬 视频推理")
        
        # 模型和视频选择区域
        selection_frame = ttk.LabelFrame(inference_frame, text="模型和视频选择")
        selection_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 模型路径
        ttk.Label(selection_frame, text="模型路径:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.inference_model_var = tk.StringVar()
        ttk.Entry(selection_frame, textvariable=self.inference_model_var, width=50).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(selection_frame, text="浏览", command=self.browse_inference_model).grid(row=0, column=2, padx=5, pady=5)
        
        # 输入视频
        ttk.Label(selection_frame, text="输入视频:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.inference_video_var = tk.StringVar()
        ttk.Entry(selection_frame, textvariable=self.inference_video_var, width=50).grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(selection_frame, text="浏览", command=self.browse_inference_video).grid(row=1, column=2, padx=5, pady=5)
        
        # 输出设置
        ttk.Label(selection_frame, text="输出路径:").grid(row=2, column=0, padx=5, pady=5, sticky=tk.W)
        self.inference_output_var = tk.StringVar()
        ttk.Entry(selection_frame, textvariable=self.inference_output_var, width=50).grid(row=2, column=1, padx=5, pady=5)
        ttk.Button(selection_frame, text="浏览", command=self.browse_inference_output).grid(row=2, column=2, padx=5, pady=5)
        
        # 推理设置
        inference_settings_frame = ttk.LabelFrame(inference_frame, text="推理设置")
        inference_settings_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 置信度阈值
        ttk.Label(inference_settings_frame, text="置信度阈值:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.conf_threshold_var = tk.StringVar(value="0.08")
        ttk.Entry(inference_settings_frame, textvariable=self.conf_threshold_var, width=10).grid(row=0, column=1, padx=5, pady=5)
        
        # 显示设置 - 边界框
        self.show_boxes_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(inference_settings_frame, text="显示边界框", variable=self.show_boxes_var).grid(row=0, column=2, padx=5, pady=5)
        
        # 显示设置 - 关键点
        self.show_keypoints_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(inference_settings_frame, text="显示关键点", variable=self.show_keypoints_var).grid(row=0, column=3, padx=5, pady=5)
        
        # 关键点设置
        ttk.Label(inference_settings_frame, text="关键点半径:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.kpt_radius_var = tk.StringVar(value="8")
        ttk.Entry(inference_settings_frame, textvariable=self.kpt_radius_var, width=5).grid(row=1, column=1, padx=5, pady=5)
        
        # 置信度显示
        self.show_conf_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(inference_settings_frame, text="显示置信度", variable=self.show_conf_var).grid(row=1, column=2, padx=5, pady=5)
        
        # 推理控制
        inference_control_frame = ttk.Frame(inference_frame)
        inference_control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.inference_button = ttk.Button(inference_control_frame, text="开始推理", command=self.start_inference)
        self.inference_button.pack(side=tk.LEFT, padx=5)
        
        self.preview_button = ttk.Button(inference_control_frame, text="预览结果", command=self.preview_inference)
        self.preview_button.pack(side=tk.LEFT, padx=5)
        
        # 推理进度
        inference_progress_frame = ttk.LabelFrame(inference_frame, text="推理进度")
        inference_progress_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.inference_progress_var = tk.DoubleVar()
        self.inference_progress_bar = ttk.Progressbar(inference_progress_frame, variable=self.inference_progress_var, maximum=100)
        self.inference_progress_bar.pack(fill=tk.X, padx=5, pady=5)
        
        self.inference_status_var = tk.StringVar(value="就绪")
        ttk.Label(inference_progress_frame, textvariable=self.inference_status_var).pack(padx=5, pady=5)
        
        # 结果预览
        preview_frame = ttk.LabelFrame(inference_frame, text="结果预览")
        preview_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.preview_canvas = tk.Canvas(preview_frame, bg='black', width=640, height=480)
        self.preview_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
    def bind_events(self):
        """绑定键盘事件"""
        self.root.bind('<KeyPress-a>', lambda e: self.prev_image())
        self.root.bind('<KeyPress-d>', lambda e: self.next_image())
        self.root.bind('<KeyPress-s>', lambda e: self.save_annotations())
        self.root.bind('<KeyPress-c>', lambda e: self.clear_current_annotation())
        self.root.bind('<KeyPress-1>', lambda e: self.set_annotation_mode('nose'))
        self.root.bind('<KeyPress-2>', lambda e: self.set_annotation_mode('bbox'))
        self.root.focus_set()  # 确保窗口可以接收键盘事件
        
    # 视频管理相关方法
    def add_videos(self):
        """添加视频文件"""
        file_paths = filedialog.askopenfilenames(
            title="选择视频文件",
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("所有文件", "*.*")]
        )
        
        for file_path in file_paths:
            if file_path not in self.video_list:
                self.video_list.append(file_path)
                self.video_listbox.insert(tk.END, os.path.basename(file_path))
                
    def remove_video(self):
        """移除选中的视频"""
        selection = self.video_listbox.curselection()
        if selection:
            index = selection[0]
            self.video_list.pop(index)
            self.video_listbox.delete(index)
            
    def clear_videos(self):
        """清空视频列表"""
        self.video_list.clear()
        self.video_listbox.delete(0, tk.END)
        
    def browse_output_dir(self):
        """浏览输出目录"""
        directory = filedialog.askdirectory(title="选择输出目录")
        if directory:
            self.output_dir_var.set(directory)
            
    def extract_frames(self):
        """抽取视频帧"""
        selection = self.video_listbox.curselection()
        if not selection:
            messagebox.showwarning("警告", "请先选择一个视频文件！")
            return
            
        video_index = selection[0]
        video_path = self.video_list[video_index]
        
        try:
            interval = int(self.frame_interval_var.get())
            output_dir = self.output_dir_var.get()
            
            # 创建输出目录
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            frames_dir = os.path.join(output_dir, f"frames_{video_name}")
            os.makedirs(frames_dir, exist_ok=True)
            
            # 在新线程中进行抽帧
            threading.Thread(target=self._extract_frames_thread, 
                           args=(video_path, frames_dir, interval), 
                           daemon=True).start()
            
        except ValueError:
            messagebox.showerror("错误", "请输入有效的抽帧间隔！")
            
    def _extract_frames_thread(self, video_path, output_dir, interval):
        """抽帧线程函数"""
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            frame_count = 0
            saved_count = 0
            
            self.status_var.set("正在抽取帧...")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                if frame_count % interval == 0:
                    frame_path = os.path.join(output_dir, f"frame_{saved_count:06d}.jpg")
                    cv2.imwrite(frame_path, frame)
                    saved_count += 1
                    
                frame_count += 1
                progress = (frame_count / total_frames) * 100
                self.progress_var.set(progress)
                
            cap.release()
            self.status_var.set(f"抽帧完成！共提取 {saved_count} 帧")
            self.progress_var.set(100)
            
        except Exception as e:
            self.status_var.set(f"抽帧失败: {str(e)}")
            
    # 数据标注相关方法
    def create_new_dataset(self):
        """创建新数据集"""
        directory = filedialog.askdirectory(title="选择数据集目录")
        if directory:
            self.current_dataset_path = directory
            self.load_dataset_images()
            
    def open_dataset(self):
        """打开现有数据集"""
        directory = filedialog.askdirectory(title="选择数据集目录")
        if directory:
            self.current_dataset_path = directory
            self.load_dataset_images()
            self.load_existing_annotations()
            
    def add_images_to_dataset(self):
        """添加图片到数据集"""
        if not self.current_dataset_path:
            messagebox.showwarning("警告", "请先选择或创建数据集！")
            return
            
        source_dir = filedialog.askdirectory(title="选择图片目录")
        if source_dir:
            # 将图片复制到数据集目录
            for filename in os.listdir(source_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    src_path = os.path.join(source_dir, filename)
                    dst_path = os.path.join(self.current_dataset_path, filename)
                    if not os.path.exists(dst_path):
                        shutil.copy2(src_path, dst_path)
                        
            self.load_dataset_images()
            
    def load_dataset_images(self):
        """加载数据集图片"""
        if not self.current_dataset_path:
            return
            
        self.images = []
        self.image_listbox.delete(0, tk.END)
        
        for filename in os.listdir(self.current_dataset_path):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                self.images.append(filename)
                self.image_listbox.insert(tk.END, filename)
                
        self.dataset_info_var.set(f"数据集: {os.path.basename(self.current_dataset_path)} ({len(self.images)} 张图片)")
        
        if self.images:
            self.current_image_index = 0
            self.image_listbox.selection_set(0)
            self.load_current_image()
            
    def load_existing_annotations(self):
        """加载现有标注"""
        annotations_file = os.path.join(self.current_dataset_path, "annotations.json")
        if os.path.exists(annotations_file):
            try:
                with open(annotations_file, 'r', encoding='utf-8') as f:
                    self.annotations = json.load(f)
            except Exception as e:
                print(f"加载标注文件失败: {e}")
                self.annotations = {}
        else:
            self.annotations = {}
            
    def on_image_select(self, event):
        """图片列表选择事件"""
        selection = self.image_listbox.curselection()
        if selection:
            self.current_image_index = selection[0]
            self.load_current_image()
            
    def load_current_image(self):
        """加载当前图片"""
        if not self.images or self.current_image_index >= len(self.images):
            return
            
        image_name = self.images[self.current_image_index]
        image_path = os.path.join(self.current_dataset_path, image_name)
        
        # 加载图片
        self.original_image = Image.open(image_path)
        self.original_width, self.original_height = self.original_image.size
        
        # 调整图片大小以适应画布
        canvas_width = self.annotation_canvas.winfo_width()
        canvas_height = self.annotation_canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            # 计算缩放比例
            scale_x = canvas_width / self.original_width
            scale_y = canvas_height / self.original_height
            self.scale_factor = min(scale_x, scale_y, 1.0)  # 不放大图片
            
            self.display_width = int(self.original_width * self.scale_factor)
            self.display_height = int(self.original_height * self.scale_factor)
            
            display_image = self.original_image.resize((self.display_width, self.display_height), Image.Resampling.LANCZOS)
            
            # 计算图片在画布中的偏移
            self.offset_x = (canvas_width - self.display_width) // 2
            self.offset_y = (canvas_height - self.display_height) // 2
        else:
            self.scale_factor = 1.0
            self.display_width = self.original_width
            self.display_height = self.original_height
            self.offset_x = 0
            self.offset_y = 0
            display_image = self.original_image
            
        self.photo_image = ImageTk.PhotoImage(display_image)
        
        # 清空画布并显示图片
        self.annotation_canvas.delete("all")
        self.canvas_image = self.annotation_canvas.create_image(
            self.offset_x + self.display_width//2, 
            self.offset_y + self.display_height//2, 
            image=self.photo_image
        )
        
        # 显示现有标注
        self.display_annotations(image_name)
        
    def display_annotations(self, image_name):
        """显示现有标注"""
        if image_name in self.annotations:
            annotation = self.annotations[image_name]
            
            # 显示边界框
            if 'bbox' in annotation:
                bbox = annotation['bbox']
                # 将原始坐标转换为显示坐标
                x1 = self.offset_x + bbox[0] * self.scale_factor
                y1 = self.offset_y + bbox[1] * self.scale_factor
                x2 = self.offset_x + bbox[2] * self.scale_factor
                y2 = self.offset_y + bbox[3] * self.scale_factor
                
                self.annotation_canvas.create_rectangle(
                    x1, y1, x2, y2,
                    outline='green', width=2, tags='bbox'
                )
                
            # 显示鼻子点
            if 'nose' in annotation:
                nose = annotation['nose']
                # 将原始坐标转换为显示坐标
                x = self.offset_x + nose[0] * self.scale_factor
                y = self.offset_y + nose[1] * self.scale_factor
                
                # 获取关键点大小
                try:
                    keypoint_size = int(self.keypoint_size_var.get())
                except ValueError:
                    keypoint_size = 8  # 默认大小
                
                self.annotation_canvas.create_oval(
                    x-keypoint_size, y-keypoint_size, x+keypoint_size, y+keypoint_size,
                    fill='red', outline='red', width=2, tags='nose'
                )
                
    def change_annotation_mode(self):
        """改变标注模式"""
        self.annotation_mode = self.mode_var.get()
        
    def set_annotation_mode(self, mode):
        """设置标注模式"""
        self.mode_var.set(mode)
        self.annotation_mode = mode
        
    def canvas_to_original_coords(self, canvas_x, canvas_y):
        """将画布坐标转换为原始图片坐标"""
        original_x = (canvas_x - self.offset_x) / self.scale_factor
        original_y = (canvas_y - self.offset_y) / self.scale_factor
        
        # 限制在图片范围内
        original_x = max(0, min(self.original_width, original_x))
        original_y = max(0, min(self.original_height, original_y))
        
        return original_x, original_y
    
    def original_to_canvas_coords(self, original_x, original_y):
        """将原始图片坐标转换为画布坐标"""
        canvas_x = self.offset_x + original_x * self.scale_factor
        canvas_y = self.offset_y + original_y * self.scale_factor
        return canvas_x, canvas_y
    
    def on_canvas_click(self, event):
        """画布点击事件"""
        if self.annotation_mode == "nose":
            # 鼻子点标注
            image_name = self.images[self.current_image_index]
            
            # 将画布坐标转换为原始图片坐标
            original_x, original_y = self.canvas_to_original_coords(event.x, event.y)
            
            # 清除之前的鼻子点
            self.annotation_canvas.delete('nose')
            
            # 获取关键点大小
            try:
                keypoint_size = int(self.keypoint_size_var.get())
            except ValueError:
                keypoint_size = 8  # 默认大小
            
            # 在画布上显示鼻子点
            self.annotation_canvas.create_oval(
                event.x-keypoint_size, event.y-keypoint_size, 
                event.x+keypoint_size, event.y+keypoint_size,
                fill='red', outline='red', width=2, tags='nose'
            )
            
            # 保存原始坐标到标注
            if image_name not in self.annotations:
                self.annotations[image_name] = {}
            self.annotations[image_name]['nose'] = [original_x, original_y]
            
        elif self.annotation_mode == "bbox":
            # 边界框标注开始
            original_x, original_y = self.canvas_to_original_coords(event.x, event.y)
            self.current_bbox = [original_x, original_y, original_x, original_y]
            self.bbox_start_canvas = [event.x, event.y]
            
    def on_canvas_drag(self, event):
        """画布拖拽事件"""
        if self.annotation_mode == "bbox" and self.current_bbox:
            # 更新边界框原始坐标
            original_x, original_y = self.canvas_to_original_coords(event.x, event.y)
            self.current_bbox[2] = original_x
            self.current_bbox[3] = original_y
            
            # 重绘边界框（使用画布坐标）
            self.annotation_canvas.delete('temp_bbox')
            self.annotation_canvas.create_rectangle(
                self.bbox_start_canvas[0], self.bbox_start_canvas[1],
                event.x, event.y,
                outline='green', width=2, tags='temp_bbox'
            )
            
    def on_canvas_release(self, event):
        """画布释放事件"""
        if self.annotation_mode == "bbox" and self.current_bbox:
            # 完成边界框标注
            image_name = self.images[self.current_image_index]
            
            # 确保坐标顺序正确
            x1, y1, x2, y2 = self.current_bbox
            x1, x2 = sorted([x1, x2])
            y1, y2 = sorted([y1, y2])
            self.current_bbox = [x1, y1, x2, y2]
            
            # 清除临时边界框
            self.annotation_canvas.delete('temp_bbox')
            self.annotation_canvas.delete('bbox')
            
            # 添加最终边界框（转换回画布坐标显示）
            canvas_x1, canvas_y1 = self.original_to_canvas_coords(x1, y1)
            canvas_x2, canvas_y2 = self.original_to_canvas_coords(x2, y2)
            
            self.annotation_canvas.create_rectangle(
                canvas_x1, canvas_y1, canvas_x2, canvas_y2,
                outline='green', width=2, tags='bbox'
            )
            
            # 保存原始坐标到标注
            if image_name not in self.annotations:
                self.annotations[image_name] = {}
            self.annotations[image_name]['bbox'] = self.current_bbox.copy()
            
            self.current_bbox = None
            self.bbox_start_canvas = None
            
    def prev_image(self):
        """上一张图片"""
        if self.images and self.current_image_index > 0:
            self.current_image_index -= 1
            self.image_listbox.selection_clear(0, tk.END)
            self.image_listbox.selection_set(self.current_image_index)
            self.image_listbox.see(self.current_image_index)
            self.load_current_image()
            
    def next_image(self):
        """下一张图片"""
        if self.images and self.current_image_index < len(self.images) - 1:
            self.current_image_index += 1
            self.image_listbox.selection_clear(0, tk.END)
            self.image_listbox.selection_set(self.current_image_index)
            self.image_listbox.see(self.current_image_index)
            self.load_current_image()
            
    def save_annotations(self):
        """保存标注"""
        if not self.current_dataset_path:
            return
            
        annotations_file = os.path.join(self.current_dataset_path, "annotations.json")
        try:
            with open(annotations_file, 'w', encoding='utf-8') as f:
                json.dump(self.annotations, f, ensure_ascii=False, indent=2)
            messagebox.showinfo("成功", "标注已保存！")
        except Exception as e:
            messagebox.showerror("错误", f"保存标注失败: {str(e)}")
            
    def clear_current_annotation(self):
        """清除当前图片标注"""
        if self.images:
            image_name = self.images[self.current_image_index]
            if image_name in self.annotations:
                del self.annotations[image_name]
                
            # 清除画布上的标注
            self.annotation_canvas.delete('bbox')
            self.annotation_canvas.delete('nose')
            
    def generate_yolo_dataset(self):
        """生成YOLO格式数据集"""
        if not self.current_dataset_path or not self.annotations:
            messagebox.showwarning("警告", "请先完成图片标注！")
            return
            
        output_dir = filedialog.askdirectory(title="选择YOLO数据集输出目录")
        if not output_dir:
            return
            
        try:
            self._generate_yolo_files(output_dir)
            messagebox.showinfo("成功", f"YOLO数据集已生成到: {output_dir}")
        except Exception as e:
            messagebox.showerror("错误", f"生成数据集失败: {str(e)}")
            
    def _generate_yolo_files(self, output_dir):
        """生成YOLO文件"""
        # 创建目录结构
        images_dir = os.path.join(output_dir, "images")
        labels_dir = os.path.join(output_dir, "labels")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)
        
        # 获取边界框生成设置
        auto_generate_bbox = self.auto_bbox_var.get()
        
        # 复制图片和生成标签
        for image_name, annotation in self.annotations.items():
            # 复制图片
            src_image = os.path.join(self.current_dataset_path, image_name)
            dst_image = os.path.join(images_dir, image_name)
            shutil.copy2(src_image, dst_image)
            
            # 生成标签文件
            label_name = os.path.splitext(image_name)[0] + ".txt"
            label_path = os.path.join(labels_dir, label_name)
            
            # 获取图片尺寸
            image = Image.open(src_image)
            img_width, img_height = image.size
            
            with open(label_path, 'w') as f:
                # 处理不同的标注情况
                has_bbox = 'bbox' in annotation
                has_nose = 'nose' in annotation
                
                if has_bbox and has_nose:
                    # 情况1: 同时有边界框和鼻子点
                    bbox = annotation['bbox']
                    nose = annotation['nose']
                    
                elif has_nose and not has_bbox and auto_generate_bbox:
                    # 情况2: 只有鼻子点，自动生成边界框（如果启用）
                    nose = annotation['nose']
                    # 围绕鼻子点生成80x80像素的边界框（改进后的大小）
                    box_size = 80
                    bbox = [
                        max(0, nose[0] - box_size//2),  # x1
                        max(0, nose[1] - box_size//2),  # y1
                        min(img_width, nose[0] + box_size//2),   # x2
                        min(img_height, nose[1] + box_size//2)   # y2
                    ]
                    
                elif has_nose and not has_bbox and not auto_generate_bbox:
                    # 情况2b: 只有鼻子点，不生成边界框（只输出关键点）
                    nose = annotation['nose']
                    # 使用最小的有效边界框（1x1像素）
                    bbox = [nose[0], nose[1], nose[0]+1, nose[1]+1]
                    
                elif has_bbox and not has_nose:
                    # 情况3: 只有边界框，鼻子点设为边界框中心
                    bbox = annotation['bbox']
                    nose = [
                        (bbox[0] + bbox[2]) // 2,  # 中心x
                        (bbox[1] + bbox[3]) // 2   # 中心y
                    ]
                    
                else:
                    # 没有标注，跳过
                    continue
                
                # 转换为YOLO格式
                x_center = (bbox[0] + bbox[2]) / 2 / img_width
                y_center = (bbox[1] + bbox[3]) / 2 / img_height
                width = abs(bbox[2] - bbox[0]) / img_width
                height = abs(bbox[3] - bbox[1]) / img_height
                
                kpt_x = nose[0] / img_width
                kpt_y = nose[1] / img_height
                
                # YOLO pose格式: class x_center y_center width height kpt_x kpt_y visibility
                f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f} {kpt_x:.6f} {kpt_y:.6f} 2\n")
                    
        # 生成数据配置文件
        yaml_content = {
            'path': output_dir,
            'train': 'images',
            'val': 'images',
            'names': {0: 'mouse'},
            'kpt_shape': [1, 3],
            'flip_idx': []
        }
        
        yaml_path = os.path.join(output_dir, "mouse_nose.yaml")
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(yaml_content, f, default_flow_style=False)
            
        # 生成训练脚本
        train_script = f'''"""
小鼠鼻子检测模型训练脚本
"""

from ultralytics import YOLO

def train_mouse_nose_model():
    # 加载预训练模型
    model = YOLO("{self.model_choice_var.get()}")
    
    # 开始训练
    results = model.train(
        data="mouse_nose.yaml",
        epochs={self.epochs_var.get()},
        imgsz={self.imgsz_var.get()},
        batch={self.batch_var.get()},
        lr0={self.lr_var.get()},
        device="{self.device_var.get()}",
        project="mouse_nose_training",
        name="mouse_nose_v1",
        save_period=10,
        patience=20,
        workers=4
    )
    
    print("训练完成！")
    print(f"最佳模型保存在: {{results.save_dir}}/weights/best.pt")

if __name__ == "__main__":
    train_mouse_nose_model()
'''
        
        script_path = os.path.join(output_dir, "train_mouse_nose.py")
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(train_script)
            
    # 训练相关方法
    def browse_training_dataset(self):
        """浏览训练数据集"""
        directory = filedialog.askdirectory(title="选择训练数据集目录")
        if directory:
            self.train_dataset_var.set(directory)
            
    def start_training(self):
        """开始模型训练"""
        dataset_path = self.train_dataset_var.get()
        if not dataset_path:
            messagebox.showwarning("警告", "请先选择训练数据集！")
            return
            
        yaml_file = os.path.join(dataset_path, "mouse_nose.yaml")
        if not os.path.exists(yaml_file):
            messagebox.showerror("错误", "数据集配置文件 mouse_nose.yaml 不存在！")
            return
            
        # 禁用训练按钮，启用停止按钮
        self.train_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        
        # 清空日志
        self.training_log.delete(1.0, tk.END)
        
        # 在新线程中训练
        threading.Thread(target=self._training_thread, args=(yaml_file,), daemon=True).start()
        
    def _training_thread(self, yaml_file):
        """训练线程"""
        try:
            # 加载模型
            model = YOLO(self.model_choice_var.get())
            
            # 训练参数
            epochs = int(self.epochs_var.get())
            batch = int(self.batch_var.get())
            imgsz = int(self.imgsz_var.get())
            lr0 = float(self.lr_var.get())
            device_setting = self.device_var.get()
            
            # 智能设备选择
            import torch
            if device_setting == "auto":
                if torch.cuda.is_available():
                    device = "0"  # 使用第一个GPU
                    self._log_message(f"检测到CUDA可用，自动选择GPU: {torch.cuda.get_device_name(0)}")
                else:
                    device = "cpu"
                    self._log_message("CUDA不可用，使用CPU训练")
            else:
                device = device_setting
                
            self._log_message(f"开始训练，使用模型: {self.model_choice_var.get()}")
            self._log_message(f"训练参数: epochs={epochs}, batch={batch}, imgsz={imgsz}, lr0={lr0}, device={device}")
            
            # 显示GPU信息
            if torch.cuda.is_available() and device != "cpu":
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory // 1024**3
                self._log_message(f"GPU信息: {gpu_name} ({gpu_memory}GB显存)")
            
            # 开始训练
            results = model.train(
                data=yaml_file,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                lr0=lr0,
                device=device,
                project="mouse_nose_training",
                name="mouse_nose_v1",
                save_period=10,
                patience=20,
                workers=4,
                verbose=True
            )
            
            self._log_message("训练完成！")
            self._log_message(f"最佳模型保存在: {results.save_dir}/weights/best.pt")
            
            # 保存模型路径
            self.current_model_path = f"{results.save_dir}/weights/best.pt"
            self.inference_model_var.set(self.current_model_path)
            
        except Exception as e:
            self._log_message(f"训练失败: {str(e)}")
        finally:
            # 重新启用按钮
            self.train_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
            
    def _log_message(self, message):
        """添加日志消息"""
        self.training_log.insert(tk.END, f"{message}\n")
        self.training_log.see(tk.END)
        self.root.update_idletasks()
        
    def stop_training(self):
        """停止训练"""
        # 这里可以添加停止训练的逻辑
        self._log_message("用户请求停止训练...")
        
    # 推理相关方法
    def browse_inference_model(self):
        """浏览推理模型"""
        file_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[("模型文件", "*.pt"), ("所有文件", "*.*")]
        )
        if file_path:
            self.inference_model_var.set(file_path)
            
    def browse_inference_video(self):
        """浏览推理视频"""
        file_path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("所有文件", "*.*")]
        )
        if file_path:
            self.inference_video_var.set(file_path)
            
    def browse_inference_output(self):
        """浏览推理输出路径"""
        file_path = filedialog.asksaveasfilename(
            title="保存推理结果",
            defaultextension=".mp4",
            filetypes=[("视频文件", "*.mp4"), ("所有文件", "*.*")]
        )
        if file_path:
            self.inference_output_var.set(file_path)
            
    def start_inference(self):
        """开始视频推理"""
        model_path = self.inference_model_var.get()
        video_path = self.inference_video_var.get()
        output_path = self.inference_output_var.get()
        
        if not all([model_path, video_path, output_path]):
            messagebox.showwarning("警告", "请填写所有必需的路径！")
            return
            
        # 禁用推理按钮
        self.inference_button.config(state=tk.DISABLED)
        
        # 在新线程中进行推理
        threading.Thread(target=self._inference_thread, 
                        args=(model_path, video_path, output_path), 
                        daemon=True).start()
        
    def _inference_thread(self, model_path, video_path, output_path):
        """推理线程"""
        try:
            # 加载模型
            model = YOLO(model_path)
            
            # 自动使用GPU（如果可用）
            if torch.cuda.is_available():
                model.to('cuda')
                self._log_message(f"推理使用GPU: {torch.cuda.get_device_name(0)}")
            else:
                self._log_message("推理使用CPU")
            
            # 获取置信度阈值
            conf_threshold = float(self.conf_threshold_var.get())
            
            self.inference_status_var.set("正在处理视频...")
            
            # 处理视频
            results = model(
                video_path,
                conf=conf_threshold,
                save=True,
                project=os.path.dirname(output_path),
                name=os.path.splitext(os.path.basename(output_path))[0],
                show_boxes=self.show_boxes_var.get(),
                show_labels=True,
                save_txt=False,
                save_conf=True
            )
            
            self.inference_status_var.set("推理完成！")
            self.inference_progress_var.set(100)
            
            messagebox.showinfo("成功", f"推理完成！结果保存到: {output_path}")
            
        except Exception as e:
            self.inference_status_var.set(f"推理失败: {str(e)}")
            messagebox.showerror("错误", f"推理失败: {str(e)}")
        finally:
            self.inference_button.config(state=tk.NORMAL)
            
    def preview_inference(self):
        """预览推理结果"""
        model_path = self.inference_model_var.get()
        video_path = self.inference_video_var.get()
        
        if not model_path or not video_path:
            messagebox.showwarning("警告", "请先选择模型和视频文件！")
            return
            
        try:
            # 加载模型
            model = YOLO(model_path)
            
            # 自动使用GPU（如果可用）
            if torch.cuda.is_available():
                model.to('cuda')
                print(f"预览推理使用GPU: {torch.cuda.get_device_name(0)}")
            else:
                print("预览推理使用CPU")
            
            # 读取视频第一帧进行预览
            cap = cv2.VideoCapture(video_path)
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                # 进行推理
                results = model(frame, conf=float(self.conf_threshold_var.get()))
                
                # 绘制结果
                kpt_radius = int(self.kpt_radius_var.get()) if self.kpt_radius_var.get().isdigit() else 8
                annotated_frame = results[0].plot(
                    boxes=self.show_boxes_var.get(),      # 用户设置的边界框显示
                    labels=True,                          # 显示标签
                    kpt_radius=kpt_radius,               # 使用用户设置的关键点半径
                    kpt_line=False,                      # 不绘制关键点连接线（单点检测）
                    conf=self.show_conf_var.get()       # 用户设置的置信度显示
                )
                
                # 转换为PIL图像并显示
                annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(annotated_frame_rgb)
                
                # 调整图像大小以适应画布
                canvas_width = self.preview_canvas.winfo_width()
                canvas_height = self.preview_canvas.winfo_height()
                
                if canvas_width > 1 and canvas_height > 1:
                    scale_x = canvas_width / image.width
                    scale_y = canvas_height / image.height
                    scale = min(scale_x, scale_y, 1.0)
                    
                    new_width = int(image.width * scale)
                    new_height = int(image.height * scale)
                    
                    image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    
                # 显示图像
                self.preview_photo = ImageTk.PhotoImage(image)
                self.preview_canvas.delete("all")
                self.preview_canvas.create_image(
                    canvas_width//2, canvas_height//2, 
                    image=self.preview_photo
                )
                
        except Exception as e:
            messagebox.showerror("错误", f"预览失败: {str(e)}")

def main():
    root = tk.Tk()
    app = MouseDetectionSystem(root)
    root.mainloop()

if __name__ == "__main__":
    main()
