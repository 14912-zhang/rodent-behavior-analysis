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

from auto_roi import detect_open_field
from oft_heatmap import generate_heatmap

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class AnalysisFunctions:

    def start_analysis(self):
            """开始分析"""
            if not self.model:
                messagebox.showwarning("警告", "请先加载模型!")
                return

            if not self.video_path:
                messagebox.showwarning("警告", "请先选择视频文件!")
                return

            if not self.square_area:
                messagebox.showwarning("警告", "请先检测正方形区域!")
                return

            if self.is_detecting:
                messagebox.showinfo("提示", "分析正在进行中...")
                return

            # 重置数据
            self.reset_analysis_data()

            # 启动分析线程
            self.is_detecting = True
            self.is_paused = False
            thread = threading.Thread(target=self.process_video)
            thread.daemon = True
            thread.start()

    def reset_analysis_data(self):
            """重置分析数据"""
            self.mouse_positions = []
            self.trajectory_points = []
            self.total_distance = 0
            self.center_distance = 0
            self.center_time = 0
            self.frame_data = []
            self.current_frame = 0

            # 每个视频开始前会重新计算
            self.analysis_start_sec = 0.0
            self.analysis_end_sec = None

            self._heatmap_positions = None
            self._heatmap_arena_size = None

    def _parse_time_value_to_seconds(self, value_text):
            """解析时间输入为秒。

            支持：
            - 空/0 -> 0
            - 纯数字 -> 视为“分钟”（兼容旧的分析时长输入习惯）
            - 带后缀：10s / 2m
            - mm:ss 或 hh:mm:ss
            """
            if value_text is None:
                return 0.0
            text = str(value_text).strip().lower()
            if text == "" or text == "0" or text == "0.0":
                return 0.0

            # 带单位后缀
            if text.endswith("s"):
                return max(0.0, float(text[:-1].strip() or 0.0))
            if text.endswith("m"):
                return max(0.0, float(text[:-1].strip() or 0.0) * 60.0)

            # 时间格式
            if ":" in text:
                parts = [p.strip() for p in text.split(":")]
                if len(parts) == 2:
                    mm = float(parts[0] or 0.0)
                    ss = float(parts[1] or 0.0)
                    return max(0.0, mm * 60.0 + ss)
                if len(parts) == 3:
                    hh = float(parts[0] or 0.0)
                    mm = float(parts[1] or 0.0)
                    ss = float(parts[2] or 0.0)
                    return max(0.0, hh * 3600.0 + mm * 60.0 + ss)
                raise ValueError(f"Invalid time format: {value_text}")

            # 纯数字（默认分钟）
            return max(0.0, float(text) * 60.0)

    def _parse_duration_seconds(self, value_text, default_seconds):
            """解析分段时长，并在输入无效或非正数时回退到默认值。"""
            if value_text is None:
                return float(default_seconds)
            text = str(value_text).strip().lower()
            if text == "" or text == "0" or text == "0.0":
                return float(default_seconds)
            try:
                if text.endswith("s"):
                    seconds = float(text[:-1].strip() or 0.0)
                elif text.endswith("m"):
                    seconds = float(text[:-1].strip() or 0.0) * 60.0
                elif ":" in text:
                    seconds = self._parse_time_value_to_seconds(text)
                else:
                    seconds = float(text)
            except Exception:
                seconds = 0.0
            return float(default_seconds) if seconds <= 0 else float(seconds)

    def _get_anchor_sample_before(self, frame_data, cutoff_value, value_key):
            """返回指定时间点之前最近的一条采样记录。"""
            anchor = None
            if not frame_data:
                return None

            for data in frame_data:
                raw_value = data.get(value_key)
                if raw_value is None:
                    continue
                try:
                    current_value = float(raw_value)
                except Exception:
                    continue
                if current_value < cutoff_value:
                    anchor = data
                else:
                    break

            return anchor

    def process_video(self):
            """批量处理所有视频"""
            # 确定待处理列表
            video_list = self.video_files if self.video_files else ([self.video_path] if self.video_path else [])
            if not video_list:
                self.is_detecting = False
                return

            # 0. 选择保存结果的文件夹
            output_dir = filedialog.askdirectory(title="选择保存分析结果的文件夹")
            if not output_dir:
                self.is_detecting = False
                return

            total_videos = len(video_list)
            all_summaries = []
            all_interval_rows = []
            generated_result_paths = []
            all_event_segment_rows = []
            all_event_type_rows = []
            last_trajectory_path = None

            for v_idx, video_file in enumerate(video_list):
                if not self.is_detecting:
                    break

                try:
                    self.video_path = video_file
                    self.reset_analysis_data()

                    # 更新状态
                    video_name = os.path.basename(video_file)
                    self.root.after(0, lambda v=video_name, i=v_idx: self.status_var.set(f"正在分析 ({i + 1}/{total_videos}): {v}"))
                    self.root.after(0, lambda v=video_file: self.file_label.config(text=f"▶ {os.path.basename(v)}", foreground="blue"))

                    # ---------------- ROI 加载逻辑 ----------------
                    if video_file in self.video_rois:
                         roi_data = self.video_rois[video_file]
                         if isinstance(roi_data, dict):
                             self.square_area = roi_data['square_area']
                             corners = roi_data.get('arena_corners')
                             if corners is not None:
                                 from oft_auto_detect import ArenaHoughCalibrator
                                 cal = ArenaHoughCalibrator(arena_size=roi_data.get('arena_size', 650))
                                 cal.corners = np.array(corners, dtype=np.float32)
                                 dst = np.array([[0, 0], [cal.arena_size, 0],
                                                 [cal.arena_size, cal.arena_size],
                                                 [0, cal.arena_size]], dtype=np.float32)
                                 cal.M = cv2.getPerspectiveTransform(cal.corners, dst)
                                 cal.M_inv = np.linalg.inv(cal.M)
                                 self.arena_calibrator = cal
                                 self.arena_corners = cal.corners.copy()
                             else:
                                 self.arena_calibrator = None
                                 self.arena_corners = None
                         elif isinstance(roi_data, tuple):
                             self.square_area = roi_data
                             self.arena_calibrator = None
                             self.arena_corners = None
                         self.create_grid_cells()
                         self.root.after(0, lambda: self.square_label.config(text=f"Using Saved ROI ({self.square_area[2]}px)", foreground="green"))
                    elif not self.square_area:
                         print(f"No ROI for {video_file}, attempting projection auto-detect...")
                         cap_temp = cv2.VideoCapture(video_file)
                         ret_temp, frame_temp = cap_temp.read()
                         cap_temp.release()
                         if ret_temp:
                             proj_params = getattr(self, 'auto_detect_projection_params', {
                                 'edge_ratio': 0.25,
                                 'margin': 3,
                                 'sigma': 5,
                             })
                             result = detect_open_field(
                                 frame_temp,
                                 edge_ratio=proj_params.get('edge_ratio', 0.25),
                                 margin=proj_params.get('margin', 3),
                                 sigma=proj_params.get('sigma', 5),
                             )
                             if result is not None:
                                 x, y, w, h = result['bbox']
                                 self.square_area = (x, y, min(w, h))
                                 self.arena_calibrator = None
                                 self.arena_corners = None
                                 self.create_grid_cells()
                                 print(f"Projection auto-detect succeeded: {self.square_area}")
                             else:
                                 print("Projection auto-detect failed")

                    if not self.square_area:
                         # 为了防止崩溃，如果没有检测到正方形，就沿用上一个，或者给个全屏
                         print(f"Skipping set ROI for {video_file}: No ROI defined. Will attempt to proceed if previous exists.")
                         if not self.square_area:
                             print("Skipping video due to missing ROI")
                             continue

                    cap = cv2.VideoCapture(video_file)
                    if not cap.isOpened():
                        print(f"Skipping {video_file}: Cannot open")
                        continue

                    # 获取第一帧作为轨迹背景 (绘制网格)
                    ret_bg, bg_frame = cap.read()
                    if ret_bg:
                        bg_frame = self.draw_grid_on_frame(bg_frame)
                    else:
                        bg_frame = None

                    # 重置 cap 位置
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                    # 更新当前视频信息
                    current_fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
                    self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    self.fps = current_fps

                    # 更新状态栏
                    self.root.after(0, lambda n=video_name: (
                        self.status_video_label.config(text=f"视频: {n}")
                        if hasattr(self, 'status_video_label') and self.status_video_label else None
                    ))
                    self.root.after(0, lambda f=current_fps: (
                        self.status_fps_label.config(text=f"FPS: {f}")
                        if hasattr(self, 'status_fps_label') and self.status_fps_label else None
                    ))

                    # 解析分析时间段（每个视频固定一次）
                    try:
                        start_sec = self._parse_time_value_to_seconds(getattr(self, 'analyze_start_var', tk.StringVar(value='0')).get())
                    except Exception:
                        start_sec = 0.0
                    try:
                        end_sec = self._parse_time_value_to_seconds(getattr(self, 'analyze_end_var', tk.StringVar(value='0')).get())
                    except Exception:
                        end_sec = 0.0

                    if end_sec <= 0:
                        end_sec = None
                    if end_sec is not None and end_sec < start_sec:
                        # 容错：用户填反则交换
                        start_sec, end_sec = end_sec, start_sec

                    self.analysis_start_sec = float(start_sec)
                    self.analysis_end_sec = (float(end_sec) if end_sec is not None else None)

                    interval_duration_sec = self._parse_duration_seconds(
                        getattr(self, 'interval_duration_var', tk.StringVar(value='30')).get(),
                        30.0,
                    )

                    # Event分段分析：尝试加载当前视频对应的events/cam时间戳
                    event_csv_path = None
                    cam_ts_csv_path = None
                    frame_to_timestamp = {}
                    frame_to_rel_time = {}
                    cam_first_timestamp = None

                    if self.enable_event_segment_analysis.get():
                        event_csv_path, cam_ts_csv_path = self.resolve_event_files_for_video(video_file)
                        if event_csv_path and cam_ts_csv_path:
                            try:
                                cam_df = self.load_cam_timestamp_data(cam_ts_csv_path)
                                if not cam_df.empty:
                                    frame_to_timestamp = {
                                        int(row['frame_index']): float(row['timestamp'])
                                        for _, row in cam_df.iterrows()
                                    }
                                    frame_to_rel_time = {
                                        int(row['frame_index']): float(row['relative_time'])
                                        for _, row in cam_df.iterrows()
                                        if not pd.isna(row.get('relative_time'))
                                    }
                                    cam_first_timestamp = float(cam_df['timestamp'].iloc[0])
                                    print(
                                        f"Event segmentation enabled: {os.path.basename(event_csv_path)} + {os.path.basename(cam_ts_csv_path)}"
                                    )
                                else:
                                    print(f"Cam timestamp CSV empty for {video_name}: {cam_ts_csv_path}")
                                    event_csv_path = None
                                    cam_ts_csv_path = None
                            except Exception as e:
                                print(f"Failed to load event/timestamps for {video_name}: {e}")
                                event_csv_path = None
                                cam_ts_csv_path = None
                        else:
                            print(f"Event segmentation skipped for {video_name}: missing valid Event/CamTS CSV")

                    frame_count = 0
                    last_position = None
                    last_raw = None
                    in_center = False
                    center_frame_count = 0

                    # 历史位置记录
                    position_history = [] 

                    # 初始化卡尔曼滤波
                    kf = self.init_kalman()
                    is_first_detection = True

                    while self.is_detecting:
                        # 检查暂停
                        while self.is_paused and self.is_detecting:
                            time.sleep(0.1)

                        ret, frame = cap.read()
                        if not ret:
                            break

                        frame_count += 1
                        self.current_frame = frame_count

                        # 时间段筛选：小于起始时间跳过；超过结束时间停止
                        current_time_sec = frame_count / self.fps
                        if self.analysis_start_sec > 0 and current_time_sec < self.analysis_start_sec:
                            continue
                        if self.analysis_end_sec is not None and current_time_sec >= self.analysis_end_sec:
                            print(
                                f"Time range end reached ({self.analysis_end_sec:.2f}s) for {os.path.basename(video_file)}"
                            )
                            break


                        if frame_count % 5 != 0:
                            continue

                        # YOLO检测
                        results = self.model(frame, conf=self.conf_threshold, 
                                           iou=self.iou_threshold, verbose=False)

                        annotated_frame = self.draw_grid_on_frame(frame.copy())

                        current_position = None
                        is_resting = False
                        step_dist_cm = 0.0
                        step_center_dist_cm = 0.0
                        step_center_time_sec = 0.0
                        current_in_center = False

                        if len(results) > 0 and len(results[0].boxes) > 0:
                            box = results[0].boxes[0]
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            conf = box.conf[0].cpu().numpy()
                            center_x = int((x1 + x2) / 2)
                            center_y = int((y1 + y2) / 2)

                            # 卡尔曼滤波处理
                            measured = np.array([[np.float32(center_x)], [np.float32(center_y)]])
                            if is_first_detection:
                                kf.statePre = np.array([[np.float32(center_x)], [np.float32(center_y)], [0], [0]], np.float32)
                                kf.statePost = np.array([[np.float32(center_x)], [np.float32(center_y)], [0], [0]], np.float32)
                                kf.predict()
                                kf.correct(measured)
                                is_first_detection = False
                            else:
                                kf.predict()
                                kf.correct(measured)

                            # 获取平滑后的坐标
                            smooth_x = int(kf.statePost[0, 0])
                            smooth_y = int(kf.statePost[1, 0])
                            raw_position = (smooth_x, smooth_y)

                            # 透视矫正坐标
                            corrected_position = self.get_corrected_position(raw_position)

                            # 需求3：正方形外的轨迹丢弃
                            if not self.is_in_square_area(raw_position):
                                pass  # 不处理
                            else:
                                cv2.rectangle(annotated_frame, (int(x1), int(y1)),
                                            (int(x2), int(y2)), (0, 255, 255), 2)
                                cv2.putText(annotated_frame, f"Mouse {conf:.2f}",
                                          (int(x1), int(y1) - 10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                                # 静止判定（使用矫正坐标计算物理距离）
                                position_history.append(corrected_position)

                                if len(position_history) >= 4:
                                    ref_pos = position_history[-4]
                                    dx = corrected_position[0] - ref_pos[0]
                                    dy = corrected_position[1] - ref_pos[1]
                                    move_dist_cm = np.sqrt(dx*dx + dy*dy) * self.scale_cm_per_pixel

                                    if move_dist_cm < 0.8:
                                        is_resting = True
                                        cv2.putText(annotated_frame, "RESTING", (15, 30),
                                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                                # 确定当前点（静止时用上一位置）
                                if is_resting and last_position is not None:
                                    current_position = last_position
                                    current_raw = last_raw
                                else:
                                    current_position = corrected_position
                                    current_raw = raw_position

                                self.trajectory_points.append(current_raw)

                                # 计算距离（使用矫正坐标）
                                if last_position:
                                    dist_px = np.sqrt((current_position[0] - last_position[0])**2 +
                                                    (current_position[1] - last_position[1])**2)
                                    dist_cm = dist_px * self.scale_cm_per_pixel
                                    self.total_distance += dist_cm
                                    step_dist_cm = float(dist_cm)

                                    if self.is_in_center_area(raw_position):
                                        current_in_center = True
                                        self.center_distance += dist_cm
                                        step_center_dist_cm = float(dist_cm)
                                        step_center_time_sec = 3.0 / self.fps if self.fps else 0.0
                                        if not in_center:
                                            in_center = True
                                        center_frame_count += 3
                                    else:
                                        in_center = False

                                last_position = current_position
                                last_raw = current_raw


                        # 绘制轨迹
                        if len(self.trajectory_points) > 1:
                            # 只绘制最近的轨迹以免过于杂乱
                            points_to_draw = self.trajectory_points
                            if len(points_to_draw) > 1:
                                pts = np.array(points_to_draw, np.int32)
                                pts = pts.reshape((-1, 1, 2))
                                cv2.polylines(annotated_frame, [pts], False, (0, 0, 255), 2)

                        # 记录数据
                        frame_idx_zero_based = frame_count - 1
                        timestamp = frame_to_timestamp.get(frame_idx_zero_based)
                        if timestamp is None:
                            if cam_first_timestamp is not None:
                                timestamp = cam_first_timestamp + (frame_idx_zero_based / self.fps)
                            else:
                                timestamp = frame_count / self.fps

                        relative_time = frame_to_rel_time.get(frame_idx_zero_based, frame_count / self.fps)

                        self.frame_data.append({
                            'frame': frame_count,
                            'frame_index': frame_idx_zero_based,
                            'time_sec': frame_count / self.fps,
                            'timestamp': float(timestamp),
                            'relative_time': float(relative_time),
                            'position': current_position,
                            'in_center': (current_in_center if current_position else False),
                            'is_resting': is_resting,
                            # per-step contributions (assigned to this sample/frame)
                            'step_dist_cm': step_dist_cm,
                            'step_center_dist_cm': step_center_dist_cm,
                            'step_center_time_sec': step_center_time_sec
                        })

                        # 更新UI
                        now = time.time()
                        if now - self.last_ui_update_time > self.ui_update_interval:
                            self.display_frame(annotated_frame)
                            self.update_progress(frame_count)
                            self.last_ui_update_time = now

                            # 更新内存显示
                            if HAS_PSUTIL:
                                mem = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
                                self.root.after(0, lambda m=mem: (
                                    self.status_mem_label.config(text=f"内存: {m:.0f}MB")
                                    if hasattr(self, 'status_mem_label') and self.status_mem_label else None
                                ))

                        # 更新统计
                        self.center_time = center_frame_count / self.fps
                        self.update_real_time_stats()

                    cap.release()

                    # 一个视频结束，保存结果
                    if self.is_detecting: 
                        summary_dict, result_xlsx_path = self.save_individual_excel(video_file, output_dir)
                        if summary_dict:
                            all_summaries.append(summary_dict)
                        if result_xlsx_path:
                            generated_result_paths.append(result_xlsx_path)

                        # 1. 保存轨迹图
                        if bg_frame is not None:
                            last_trajectory_path = self.save_trajectory_image(
                                bg_frame.copy(), self.trajectory_points, video_file, output_dir
                            )
                            if last_trajectory_path:
                                generated_result_paths.append(last_trajectory_path)

                        if self.enable_speed_histogram.get():
                            speed_hist_result = self.save_speed_histogram(video_file, output_dir)
                            if speed_hist_result:
                                speed_hist_path, speed_xlsx_path = speed_hist_result
                                if speed_hist_path:
                                    generated_result_paths.append(speed_hist_path)
                                if speed_xlsx_path:
                                    generated_result_paths.append(speed_xlsx_path)

                        if self.enable_heatmap.get():
                            heatmap_path = self.save_heatmap(video_file, output_dir)
                            if heatmap_path:
                                generated_result_paths.append(heatmap_path)

                        if self.enable_interval_analysis.get():
                            interval_rows = self.build_interval_summary_rows(
                                video_file_path=video_file,
                                frame_data=self.frame_data,
                                fps=self.fps,
                                analysis_start=self.analysis_start_sec,
                                analysis_end=self.analysis_end_sec,
                                video_len_sec=self.total_frames / self.fps if self.fps else 0,
                                interval_duration_sec=interval_duration_sec,
                            )
                            if interval_rows:
                                all_interval_rows.extend(interval_rows)
                                interval_path = self.save_interval_summary(interval_rows, output_dir)
                                if interval_path:
                                    generated_result_paths.append(interval_path)

                        # 2. 可选：按Event CSV分段分析（仅汇总到批量Excel）
                        if self.enable_event_segment_analysis.get():
                            if event_csv_path and cam_ts_csv_path:
                                event_rows = self.build_event_segment_summary_rows(
                                    video_file_path=video_file,
                                    frame_data=self.frame_data,
                                    event_csv_path=event_csv_path
                                )
                                event_type_rows = self.build_event_type_summary_rows(event_rows)
                                if event_rows:
                                    all_event_segment_rows.extend(event_rows)
                                    all_event_type_rows.extend(event_type_rows)
                            else:
                                print(f"Event segmentation skipped for {video_name}: no valid event/cam mapping")

                except Exception as e:
                    print(f"Error in video {v_idx}: {e}")
                    continue

            # 仅保存Event分段分析批量汇总（如果启用）
            batch_event_xlsx_path = None
            if self.is_detecting and self.enable_event_segment_analysis.get():
                if all_event_segment_rows:
                    batch_event_xlsx_path = self.save_event_batch_summary(
                        all_event_segment_rows,
                        all_event_type_rows,
                        output_dir
                    )
                    if batch_event_xlsx_path:
                        generated_result_paths.append(batch_event_xlsx_path)

            if all_summaries:
                batch_summary_path = self.save_batch_summary(all_summaries, all_interval_rows, output_dir)
                if batch_summary_path:
                    generated_result_paths.append(batch_summary_path)

            # 精简输出：仅保留批量Event汇总Excel + 最后一个轨迹图
            keep_paths = [
                p for p in (generated_result_paths + [batch_event_xlsx_path, last_trajectory_path])
                if p and os.path.exists(p)
            ]
            self.cleanup_analysis_outputs(output_dir, keep_paths)

            self.is_detecting = False

            # 填充数据表和轨迹标签页
            self.root.after(0, lambda: self._populate_analysis_tabs())

            messagebox.showinfo("完成", f"所有视频分析完成!\n结果保存在: {output_dir}")
            if hasattr(self, 'progress_canvas') and self.progress_canvas:
                w = self.progress_canvas.winfo_width()
                self.progress_canvas.coords(self.progress_bar_id, 0, 0, w, 14)
            elif hasattr(self, 'progress'):
                self.progress['value'] = 100
            self.status_var.set("分析全部完成")

    def save_trajectory_image(self, bg_frame, points, video_path, output_dir):
            if not points:
                return

            # 延迟导入，避免对主程序启动造成额外依赖压力
            try:
                import matplotlib
                try:
                    # 尽量使用无界面后端，避免在某些环境下弹窗/报错
                    matplotlib.use("Agg", force=True)
                except Exception:
                    pass
                import matplotlib.pyplot as plt
                from matplotlib.patches import Rectangle
            except Exception as e:
                raise RuntimeError(
                    "导出 PDF 轨迹图需要 matplotlib（建议在 yolo 环境中安装 matplotlib）。"
                ) from e

            if self.arena_calibrator is not None and self.arena_calibrator.M is not None:
                # 透视模式：轨迹映射到矫正正方形空间
                corrected_points = []
                for p in points:
                    corrected_points.append(self.arena_calibrator.transform_point(p))

                points_to_draw = corrected_points
                if len(corrected_points) > 5:
                    try:
                        df = pd.DataFrame(corrected_points, columns=['x', 'y'])
                        df_smooth = df.rolling(window=5, center=True, min_periods=1).mean()
                        points_to_draw = df_smooth.values.astype(np.int32).tolist()
                        points_to_draw = [tuple(map(int, p)) for p in points_to_draw]
                    except Exception as e:
                        print(f"Smoothing failed: {e}")
                        points_to_draw = corrected_points

                S = self.arena_size_px
                dpi = 100
                fig = plt.figure(figsize=(S / dpi, S / dpi), dpi=dpi)
                ax = fig.add_axes([0, 0, 1, 1])
                fig.patch.set_facecolor('white')
                ax.set_facecolor('white')
                ax.set_xlim(0, S)
                ax.set_ylim(S, 0)
                ax.set_aspect('equal', adjustable='box')
                ax.axis('off')

                ax.add_patch(Rectangle((0, 0), S, S, fill=False, edgecolor='black', linewidth=1.0))

                cell = S / 4
                ax.add_patch(
                    Rectangle((cell, cell), cell * 2, cell * 2, fill=False, edgecolor='black', linewidth=1.0)
                )

                if len(points_to_draw) > 1:
                    xs = [p[0] for p in points_to_draw]
                    ys = [p[1] for p in points_to_draw]
                    ax.plot(xs, ys, color='red', linewidth=1.2)

                start_pt = points_to_draw[0] if points_to_draw else None
                end_pt = points_to_draw[-1] if points_to_draw else None
                if start_pt:
                    ax.scatter([start_pt[0]], [start_pt[1]], s=30, c='green', zorder=3)
                    ax.text(start_pt[0] + 10, start_pt[1], 'Start', color='green', fontsize=10, va='center')
                if end_pt:
                    ax.scatter([end_pt[0]], [end_pt[1]], s=30, c='blue', zorder=3)
                    ax.text(end_pt[0] + 10, end_pt[1], 'End', color='blue', fontsize=10, va='center')

                video_name = os.path.splitext(os.path.basename(video_path))[0]
                save_path = os.path.join(output_dir, f"{video_name}_trajectory.pdf")
                fig.savefig(save_path, format='pdf')
                plt.close(fig)
                return save_path

            # 传统模式（无标定器）
            # 仅使用尺寸信息；不再用 OpenCV 画网格
            h, w = bg_frame.shape[:2]

            points_to_draw = points
            # 轨迹平滑处理
            if len(points) > 5:
                try:
                    df = pd.DataFrame(points, columns=['x', 'y'])
                    df_smooth = df.rolling(window=5, center=True, min_periods=1).mean()
                    points_to_draw = df_smooth.values.astype(np.int32).tolist()
                    points_to_draw = [tuple(map(int, p)) for p in points_to_draw]
                except Exception as e:
                    print(f"Smoothing failed: {e}")
                    points_to_draw = points

            # 画布：坐标系按像素 1:1 映射，保证中心区域尺寸不变
            dpi = 100
            fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
            ax = fig.add_axes([0, 0, 1, 1])
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')

            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.set_aspect('equal', adjustable='box')
            ax.axis('off')

            if self.square_area:
                x, y, side_length = self.square_area
                ax.add_patch(Rectangle((x, y), side_length, side_length, fill=False, edgecolor='black', linewidth=1.0))

                cell_size = side_length // 4
                center_x = x + cell_size
                center_y = y + cell_size
                center_side = cell_size * 2
                ax.add_patch(
                    Rectangle((center_x, center_y), center_side, center_side, fill=False, edgecolor='black', linewidth=1.0)
                )

            # 绘制轨迹（矢量）
            if len(points_to_draw) > 1:
                xs = [p[0] for p in points_to_draw]
                ys = [p[1] for p in points_to_draw]
                ax.plot(xs, ys, color='red', linewidth=1.2)

            # 标记起点/终点
            start_pt = points_to_draw[0] if points_to_draw else None
            end_pt = points_to_draw[-1] if points_to_draw else None
            if start_pt:
                ax.scatter([start_pt[0]], [start_pt[1]], s=30, c='green', zorder=3)
                ax.text(start_pt[0] + 10, start_pt[1], 'Start', color='green', fontsize=10, va='center')
            if end_pt:
                ax.scatter([end_pt[0]], [end_pt[1]], s=30, c='blue', zorder=3)
                ax.text(end_pt[0] + 10, end_pt[1], 'End', color='blue', fontsize=10, va='center')

            video_name = os.path.splitext(os.path.basename(video_path))[0]
            save_path = os.path.join(output_dir, f"{video_name}_trajectory.pdf")
            fig.savefig(save_path, format='pdf')
            plt.close(fig)
            return save_path

    def _get_speed_distribution_config(self):
            def _read_float(var_name, default_value):
                try:
                    raw_value = getattr(self, var_name).get()
                except Exception:
                    return float(default_value)
                try:
                    return float(str(raw_value).strip())
                except Exception:
                    return float(default_value)

            min_speed = _read_float('speed_hist_min_var', 0.0)
            max_speed = _read_float('speed_hist_max_var', 30.0)
            bin_width = _read_float('speed_hist_bin_var', 5.0)

            if bin_width <= 0:
                bin_width = 5.0
            if max_speed <= min_speed:
                max_speed = min_speed + bin_width

            return float(min_speed), float(max_speed), float(bin_width)

    def _build_speed_distribution_table(self, speeds, min_speed, max_speed, bin_width):
            if not speeds:
                return pd.DataFrame(columns=['速度区间(cm/s)', '频数', '频率(%)'])

            speed_array = np.asarray([float(s) for s in speeds], dtype=np.float64)
            lower_count = int(np.sum(speed_array < min_speed))
            upper_count = int(np.sum(speed_array >= max_speed))
            in_range = speed_array[(speed_array >= min_speed) & (speed_array < max_speed)]

            edges = list(np.arange(min_speed, max_speed + bin_width, bin_width))
            if len(edges) < 2:
                edges = [min_speed, max_speed]

            counts, edges = np.histogram(in_range, bins=edges)

            rows = []
            if lower_count > 0:
                rows.append({'速度区间(cm/s)': f'<{min_speed:g}', '频数': lower_count})

            for left, right, count in zip(edges[:-1], edges[1:], counts):
                rows.append({
                    '速度区间(cm/s)': f'{left:g}-{right:g}',
                    '频数': int(count)
                })

            if upper_count > 0:
                rows.append({'速度区间(cm/s)': f'>={max_speed:g}', '频数': upper_count})

            total_count = len(speed_array)
            for row in rows:
                row['频率(%)'] = round((row['频数'] / total_count) * 100.0, 4) if total_count > 0 else 0.0

            return pd.DataFrame(rows)

    def save_speed_histogram(self, video_path, output_dir):
            """保存速度频率分布图，并可选导出Excel。"""
            if not self.frame_data or not self.fps:
                return None

            try:
                import matplotlib
                try:
                    matplotlib.use("Agg", force=True)
                except Exception:
                    pass
                import matplotlib.pyplot as plt
            except Exception as e:
                raise RuntimeError(
                    "导出速度频率分布需要 matplotlib（建议在 yolo 环境中安装 matplotlib）。"
                ) from e

            step_dt_sec = 5.0 / self.fps
            if step_dt_sec <= 0:
                return None

            analyzed_start = float(getattr(self, 'analysis_start_sec', 0.0) or 0.0)
            analyzed_end = getattr(self, 'analysis_end_sec', None)
            if analyzed_end is None:
                analyzed_end = float(self.frame_data[-1].get('time_sec', 0.0) or 0.0)
            analyzed_end = float(analyzed_end)

            filtered_frame_data = [
                data for data in self.frame_data
                if analyzed_start <= float(data.get('time_sec', 0.0) or 0.0) < analyzed_end
            ]
            if not filtered_frame_data:
                return None

            speeds = [float(data.get('step_dist_cm', 0.0) or 0.0) / step_dt_sec for data in filtered_frame_data]
            if not speeds:
                return None

            min_speed, max_speed, bin_width = self._get_speed_distribution_config()
            speed_table = self._build_speed_distribution_table(speeds, min_speed, max_speed, bin_width)
            if speed_table.empty:
                return None

            video_name = os.path.splitext(os.path.basename(video_path))[0]
            hist_path = os.path.join(output_dir, f"{video_name}_speed_histogram.pdf")

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(speed_table['速度区间(cm/s)'], speed_table['频数'], color="#18C02E", edgecolor='white', alpha=0.9)
            ax.set_title('Speed Distribution')
            ax.set_xlabel('Speed (cm/s)')
            ax.set_ylabel('Frequency')
            ax.grid(True, axis='y', linestyle='--', alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
            fig.tight_layout()
            fig.savefig(hist_path, format='pdf')
            plt.close(fig)

            excel_path = None
            if self.export_speed_distribution_excel.get():
                excel_path = os.path.join(output_dir, f"{video_name}_speed_distribution.xlsx")
                total_samples = len(speeds)
                summary_df = pd.DataFrame({
                    '参数': ['视频文件', '分析起始秒', '分析结束秒', '最小速度', '最大速度', '分箱宽度', '采样点数'],
                    '值': [
                        os.path.basename(video_path),
                        float(f"{analyzed_start:.4f}"),
                        float(f"{analyzed_end:.4f}"),
                        float(f"{min_speed:.4f}"),
                        float(f"{max_speed:.4f}"),
                        float(f"{bin_width:.4f}"),
                        int(total_samples)
                    ]
                })
                with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                    summary_df.to_excel(writer, sheet_name='参数', index=False)
                    speed_table.to_excel(writer, sheet_name='速度分布', index=False)

            return hist_path, excel_path

    def save_heatmap(self, video_file_path, output_dir):
            """保存空间密度热力图 PDF 并更新 Tab 预览。"""
            if not self.frame_data:
                return None

            try:
                positions = [d['position'] for d in self.frame_data if d.get('position')]

                if self.arena_calibrator is not None and self.arena_calibrator.M is not None:
                    positions = [self.arena_calibrator.transform_point(p) for p in positions]
                    arena_size = self.arena_size_px
                elif self.square_area:
                    arena_size = self.square_area[2]
                    offset_x = self.square_area[0]
                    offset_y = self.square_area[1]
                    positions = [(p[0] - offset_x, p[1] - offset_y) for p in positions]
                else:
                    return None

                colormap = self.heatmap_colormap_var.get()
                try:
                    sigma = float(self.heatmap_sigma_var.get())
                except Exception:
                    sigma = 5.0

                self._heatmap_positions = positions
                self._heatmap_arena_size = arena_size

                fig = generate_heatmap(positions, arena_size, colormap=colormap, sigma=sigma)

                video_name = os.path.splitext(os.path.basename(video_file_path))[0]
                save_path = os.path.join(output_dir, f"{video_name}_heatmap.pdf")
                fig.savefig(save_path, format='pdf')

                self.root.after(0, lambda f=fig: self._update_heatmap_tab(f))

                return save_path
            except Exception as e:
                print(f"Heatmap save failed for {video_file_path}: {e}")
                return None

    def refresh_heatmap(self):
            """当 colormap/sigma 变更时重新生成热力图（主线程安全）。"""
            if not getattr(self, '_heatmap_positions', None):
                return
            colormap = self.heatmap_colormap_var.get()
            try:
                sigma = float(self.heatmap_sigma_var.get())
            except Exception:
                sigma = 5.0
            fig = generate_heatmap(self._heatmap_positions, self._heatmap_arena_size,
                                   colormap=colormap, sigma=sigma)
            self._update_heatmap_tab(fig)

    def cleanup_analysis_outputs(self, output_dir, keep_paths):
            """清理分析产物，仅保留指定输出文件。"""
            keep_set = {
                os.path.normcase(os.path.normpath(os.path.abspath(p)))
                for p in (keep_paths or [])
            }

            patterns = [  
                "*_Result.xlsx",
                "All_Videos_Summary_*.xlsx",
                "Interval_Analysis_*.xlsx",
                "*_event_segment_analysis.csv",
                "*_event_type_summary.csv",
                "*_Event_Segment_Analysis.xlsx",
                "All_Videos_Event_Segment_*.csv",
                "All_Videos_Event_Type_Summary_*.csv",
                "*_tracking_sampled.csv",
                "*_roi_preview.png",
                "*_trajectory.png",
                "*_trajectory.pdf",
                "*_heatmap.pdf",
                "All_Videos_Event_Segment_*.xlsx",
                "*_speed_histogram.pdf",
                "*_speed_distribution.xlsx",
            ]

            removed = 0
            for pattern in patterns:
                for path in glob.glob(os.path.join(output_dir, pattern)):
                    norm_path = os.path.normcase(os.path.normpath(os.path.abspath(path)))
                    if norm_path in keep_set:
                        continue
                    try:
                        os.remove(path)
                        removed += 1
                    except Exception as e:
                        print(f"Skip delete file ({path}): {e}")

            if removed > 0:
                print(f"Minimal output mode: removed {removed} extra result files.")

    def save_individual_excel(self, video_file_path, output_dir):
            """保存单个视频的Excel结果并返回 summary dict"""
            if not self.frame_data:
                return None, None

            summary_dict = {}
            try:
                video_name = os.path.splitext(os.path.basename(video_file_path))[0]
                save_name = f"{video_name}_Result.xlsx"
                save_path = os.path.join(output_dir, save_name)


                video_len_sec = self.total_frames / self.fps
                analyzed_start = float(getattr(self, 'analysis_start_sec', 0.0) or 0.0)
                analyzed_end = getattr(self, 'analysis_end_sec', None)
                effective_end = float(analyzed_end) if analyzed_end is not None else float(video_len_sec)
                analyzed_len_sec = max(0.0, effective_end - analyzed_start)
                center_dist_pct = (self.center_distance / self.total_distance * 100) if self.total_distance > 0 else 0
                center_time_pct = (self.center_time / analyzed_len_sec * 100) if analyzed_len_sec > 0 else 0

                summary_dict = {
                    '视频文件': os.path.basename(video_file_path),
                    '视频时长(秒)': float(f"{video_len_sec:.2f}"),
                    '分析开始时间(秒)': float(f"{analyzed_start:.2f}"),
                    '分析结束时间(秒)': float(f"{effective_end:.2f}"),
                    '分析时长(秒)': float(f"{analyzed_len_sec:.2f}"),
                    '旷场箱尺寸(cm)': self.oft_size_cm,
                    '总运动距离(cm)': float(f"{self.total_distance:.2f}"),
                    '中心区域距离(cm)': float(f"{self.center_distance:.2f}"),
                    '中心区域时间(秒)': float(f"{self.center_time:.2f}"),
                    '中心距离占比(%)': float(f"{center_dist_pct:.2f}"),
                    '中心时间占比(%)': float(f"{center_time_pct:.2f}")
                }

                with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                    # 汇总数据 Sheet
                    df_summary = pd.DataFrame({
                        '指标': list(summary_dict.keys()),
                        '值': list(summary_dict.values())
                    })
                    df_summary.to_excel(writer, sheet_name='汇总数据', index=False)

                    # 轨迹数据 Sheet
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

                return summary_dict, save_path

            except Exception as e:
                print(f"Save failed for {video_file_path}: {e}")
                return None, None

    def save_batch_summary(self, all_summaries, all_interval_rows, output_dir):
            """保存批量汇总Excel，sheet2写入所有视频的分段分析结果。"""
            try:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                save_path = os.path.join(output_dir, f"All_Videos_Summary_{timestamp}.xlsx")

                df = pd.DataFrame(all_summaries)
                # 重新排列列顺序（如果需要与 summary_dict key 顺序一致）
                cols = list(all_summaries[0].keys())
                df = df[cols]

                df_interval = pd.DataFrame(all_interval_rows or [])
                if not df_interval.empty and '视频文件' in df_interval.columns and '片段开始(秒)' in df_interval.columns:
                    df_interval = df_interval.sort_values(['视频文件', '片段开始(秒)']).reset_index(drop=True)

                if df_interval.empty:
                    df_interval = pd.DataFrame(columns=[
                        '视频文件',
                        '片段开始(秒)',
                        '片段结束(秒)',
                        '片段时长(秒)',
                        '总运动距离(cm)',
                        '中心区域距离(cm)',
                        '中心区域时间(秒)',
                        '中心距离占比(%)',
                        '中心时间占比(%)'
                    ])

                with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                    df.to_excel(writer, sheet_name='汇总数据', index=False)
                    df_interval.to_excel(writer, sheet_name='分段分析汇总', index=False)

                print(f"Batch summary saved to: {save_path}")
                return save_path
            except Exception as e:
                print(f"Failed to save batch summary: {e}")
                return None

    def build_interval_summary_rows(self, video_file_path, frame_data, fps, analysis_start, analysis_end, video_len_sec, interval_duration_sec):
            """构建分段分析结果行（按自定义固定时长切分）"""
            if not frame_data:
                return []

            # 计算有效分析时间范围
            start_sec = float(analysis_start or 0.0)
            end_sec = float(analysis_end) if analysis_end is not None else float(video_len_sec)
            if end_sec <= start_sec:
                end_sec = max(start_sec, frame_data[-1].get('time_sec', start_sec))

            rows = []
            segment_duration = float(interval_duration_sec)

            # 按固定时长连续切分整个分析区间
            seg_start = start_sec
            while seg_start < end_sec:
                seg_end = min(seg_start + segment_duration, end_sec)
                if seg_end > seg_start:
                    anchor = self._get_anchor_sample_before(frame_data, seg_start, 'time_sec')
                    rows.append(self._calc_segment_row(video_file_path, frame_data, seg_start, seg_end, anchor_point=anchor))
                seg_start = seg_end

            return rows

    def _calc_segment_row(self, video_file_path, frame_data, seg_start, seg_end, anchor_point=None):
            """计算单个片段统计"""
            # 过滤片段内数据
            segment = [d for d in frame_data if seg_start <= d.get('time_sec', 0) < seg_end]
            if not segment:
                return {
                    '视频文件': os.path.basename(video_file_path),
                    '片段开始(秒)': float(f"{seg_start:.2f}"),
                    '片段结束(秒)': float(f"{seg_end:.2f}"),
                    '片段时长(秒)': float(f"{max(0.0, seg_end - seg_start):.2f}"),
                    '总运动距离(cm)': 0.0,
                    '中心区域距离(cm)': 0.0,
                    '中心区域时间(秒)': 0.0,
                    '中心距离占比(%)': 0.0,
                    '中心时间占比(%)': 0.0,
                    '轨迹点数': 0
                }

            total_dist = float(np.nansum([float(d.get('step_dist_cm', 0.0) or 0.0) for d in segment]))
            center_dist = float(np.nansum([float(d.get('step_center_dist_cm', 0.0) or 0.0) for d in segment]))
            center_time = float(np.nansum([float(d.get('step_center_time_sec', 0.0) or 0.0) for d in segment]))

            seg_len = max(0.0, seg_end - seg_start)
            center_dist_pct = (center_dist / total_dist * 100) if total_dist > 0 else 0.0
            center_time_pct = (center_time / seg_len * 100) if seg_len > 0 else 0.0

            return {
                '视频文件': os.path.basename(video_file_path),
                '片段开始(秒)': float(f"{seg_start:.2f}"),
                '片段结束(秒)': float(f"{seg_end:.2f}"),
                '片段时长(秒)': float(f"{seg_len:.2f}"),
                '总运动距离(cm)': float(f"{total_dist:.2f}"),
                '中心区域距离(cm)': float(f"{center_dist:.2f}"),
                '中心区域时间(秒)': float(f"{center_time:.2f}"),
                '中心距离占比(%)': float(f"{center_dist_pct:.2f}"),
                '中心时间占比(%)': float(f"{center_time_pct:.2f}")
            }

    def save_interval_summary(self, rows, output_dir):
            """保存分段分析Excel"""
            try:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                save_path = os.path.join(output_dir, f"Interval_Analysis_{timestamp}.xlsx")
                df = pd.DataFrame(rows)
                df.to_excel(save_path, index=False)
                print(f"Interval analysis saved to: {save_path}")
                return save_path
            except Exception as e:
                print(f"Failed to save interval analysis: {e}")
                return None

    def load_event_data(self, event_csv_path):
            """读取并标准化events CSV（start_time/end_time/event_type）"""
            df = pd.read_csv(event_csv_path)
            col_map = {c: str(c).strip().lower().replace(" ", "_") for c in df.columns}
            df = df.rename(columns=col_map)

            required = {"start_time", "end_time", "event_type"}
            if not required.issubset(set(df.columns)):
                raise ValueError(f"Invalid events CSV columns: {list(df.columns)}")

            out = df[["start_time", "end_time", "event_type"]].copy()
            out["start_time"] = pd.to_numeric(out["start_time"], errors="coerce")
            out["end_time"] = pd.to_numeric(out["end_time"], errors="coerce")
            out["event_type"] = pd.to_numeric(out["event_type"], errors="coerce")
            out = out.dropna(subset=["start_time", "end_time", "event_type"]).copy()
            out = out[out["end_time"] > out["start_time"]].copy()
            out["event_type"] = out["event_type"].astype(int)
            out = out.sort_values("start_time").reset_index(drop=True)
            out["event_index"] = np.arange(1, len(out) + 1)
            return out

    def load_cam_timestamp_data(self, cam_ts_csv_path):
            """读取并标准化相机时间戳CSV（frame_index/timestamp/relative_time）"""
            df = pd.read_csv(cam_ts_csv_path)
            col_map = {c: str(c).strip().lower().replace(" ", "_") for c in df.columns}
            df = df.rename(columns=col_map)

            required = {"frame_index", "timestamp"}
            if not required.issubset(set(df.columns)):
                raise ValueError(f"Invalid cam timestamp CSV columns: {list(df.columns)}")

            out = df[["frame_index", "timestamp"]].copy()
            if "relative_time" in df.columns:
                out["relative_time"] = df["relative_time"]
            else:
                out["relative_time"] = np.nan

            out["frame_index"] = pd.to_numeric(out["frame_index"], errors="coerce")
            out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
            out["relative_time"] = pd.to_numeric(out["relative_time"], errors="coerce")
            out = out.dropna(subset=["frame_index", "timestamp"]).copy()
            out["frame_index"] = out["frame_index"].astype(int)
            out = out.sort_values("frame_index").drop_duplicates("frame_index", keep="first").reset_index(drop=True)
            return out

    def _calc_event_segment_row(self, video_file_path, segment_data, event_index, event_type, seg_start, seg_end, anchor_point=None):
            seg_len = max(0.0, float(seg_end - seg_start))
            if not segment_data:
                return {
                    '视频文件': os.path.basename(video_file_path),
                    'Event序号': int(event_index),
                    'Event类型': int(event_type),
                    '开始时间戳': float(seg_start),
                    '结束时间戳': float(seg_end),
                    '片段时长(秒)': float(f"{seg_len:.4f}"),
                    '采样帧数': 0,
                    '轨迹点数': 0,
                    '总运动距离(cm)': 0.0,
                    '中心区域距离(cm)': 0.0,
                    '中心区域时间(秒)': 0.0,
                    '中心距离占比(%)': 0.0,
                    '中心时间占比(%)': 0.0,
                }

            # For event segments we also aggregate the per-step contributions so sums match overall totals
            total_dist = float(np.nansum([float(d.get('step_dist_cm', 0.0) or 0.0) for d in segment_data]))
            center_dist = float(np.nansum([float(d.get('step_center_dist_cm', 0.0) or 0.0) for d in segment_data]))
            center_time = float(np.nansum([float(d.get('step_center_time_sec', 0.0) or 0.0) for d in segment_data]))

            center_dist_pct = (center_dist / total_dist * 100.0) if total_dist > 0 else 0.0
            center_time_pct = (center_time / seg_len * 100.0) if seg_len > 0 else 0.0

            return {
                '视频文件': os.path.basename(video_file_path),
                'Event序号': int(event_index),
                'Event类型': int(event_type),
                '开始时间戳': float(seg_start),
                '结束时间戳': float(seg_end),
                '片段时长(秒)': float(f"{seg_len:.4f}"),
                '采样帧数': int(len(segment_data)),
                '轨迹点数': int(len([d for d in segment_data if d.get('position')])),
                '总运动距离(cm)': float(f"{total_dist:.4f}"),
                '中心区域距离(cm)': float(f"{center_dist:.4f}"),
                '中心区域时间(秒)': float(f"{center_time:.4f}"),
                '中心距离占比(%)': float(f"{center_dist_pct:.4f}"),
                '中心时间占比(%)': float(f"{center_time_pct:.4f}"),
            }

    def build_event_segment_summary_rows(self, video_file_path, frame_data, event_csv_path):
            """根据events.csv时间窗构建分段统计"""
            if not frame_data:
                return []

            try:
                events_df = self.load_event_data(event_csv_path)
            except Exception as e:
                print(f"Failed to parse events CSV ({event_csv_path}): {e}")
                return []

            rows = []
            for row in events_df.itertuples(index=False):
                anchor = self._get_anchor_sample_before(frame_data, row.start_time, 'timestamp')
                seg = [
                    d for d in frame_data
                    if float(d.get('timestamp', d.get('time_sec', 0.0))) >= float(row.start_time)
                    and float(d.get('timestamp', d.get('time_sec', 0.0))) < float(row.end_time)
                ]
                rows.append(
                    self._calc_event_segment_row(
                        video_file_path=video_file_path,
                        segment_data=seg,
                        event_index=row.event_index,
                        event_type=row.event_type,
                        seg_start=row.start_time,
                        seg_end=row.end_time,
                        anchor_point=anchor,
                    )
                )
            return rows

    def build_event_type_summary_rows(self, event_rows):
            """按Event类型聚合分段结果"""
            if not event_rows:
                return []

            df = pd.DataFrame(event_rows)
            if df.empty:
                return []

            grouped = (
                df.groupby('Event类型', as_index=False)
                .agg(
                    视频文件=('视频文件', 'first'),
                    片段数=('Event序号', 'count'),
                    片段时长秒=('片段时长(秒)', 'sum'),
                    采样帧数=('采样帧数', 'sum'),
                    轨迹点数=('轨迹点数', 'sum'),
                    总运动距离cm=('总运动距离(cm)', 'sum'),
                    中心区域距离cm=('中心区域距离(cm)', 'sum'),
                    中心区域时间秒=('中心区域时间(秒)', 'sum')
                )
                .sort_values('Event类型')
                .reset_index(drop=True)
            )

            grouped['中心距离占比(%)'] = np.where(
                grouped['总运动距离cm'] > 0,
                grouped['中心区域距离cm'] / grouped['总运动距离cm'] * 100.0,
                0.0,
            )
            grouped['中心时间占比(%)'] = np.where(
                grouped['片段时长秒'] > 0,
                grouped['中心区域时间秒'] / grouped['片段时长秒'] * 100.0,
                0.0,
            )

            for c in ['片段时长秒', '总运动距离cm', '中心区域距离cm', '中心区域时间秒', '中心距离占比(%)', '中心时间占比(%)']:
                grouped[c] = grouped[c].round(4)

            return grouped.to_dict('records')

    def save_event_segment_summary(self, video_file_path, event_rows, event_type_rows, output_dir):
            """保存单个视频的Event分段结果"""
            if not event_rows:
                return

            try:
                video_name = os.path.splitext(os.path.basename(video_file_path))[0]
                seg_csv_path = os.path.join(output_dir, f"{video_name}_event_segment_analysis.csv")
                type_csv_path = os.path.join(output_dir, f"{video_name}_event_type_summary.csv")
                xlsx_path = os.path.join(output_dir, f"{video_name}_Event_Segment_Analysis.xlsx")

                df_seg = pd.DataFrame(event_rows)
                df_type = pd.DataFrame(event_type_rows)

                df_seg.to_csv(seg_csv_path, index=False)
                df_type.to_csv(type_csv_path, index=False)

                with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
                    df_seg.to_excel(writer, sheet_name='Event分段明细', index=False)
                    df_type.to_excel(writer, sheet_name='Event类型汇总', index=False)

                print(f"Event segment saved: {seg_csv_path}")
                print(f"Event type summary saved: {type_csv_path}")
            except Exception as e:
                print(f"Failed to save event segment summary for {video_file_path}: {e}")

    def save_event_batch_summary(self, all_event_rows, all_event_type_rows, output_dir):
            """保存批量Event分段汇总"""
            if not all_event_rows:
                return None

            try:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                xlsx_path = os.path.join(output_dir, f"All_Videos_Event_Segment_{timestamp}.xlsx")

                df_detail = pd.DataFrame(all_event_rows)
                df_type = pd.DataFrame(all_event_type_rows)

                with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
                    df_detail.to_excel(writer, sheet_name='Event分段明细', index=False)
                    df_type.to_excel(writer, sheet_name='Event类型汇总', index=False)

                print(f"Batch event summary saved: {xlsx_path}")
                return xlsx_path
            except Exception as e:
                print(f"Failed to save batch event segment summary: {e}")
                return None

    def _populate_analysis_tabs(self):
            """分析完成后填充标签页视图。"""
            # 填充数据表
            if hasattr(self, 'data_tree') and self.data_tree and self.frame_data:
                for item in self.data_tree.get_children():
                    self.data_tree.delete(item)
                for data in self.frame_data[:500]:  # 限制行数以保持性能
                    pos = data.get('position')
                    self.data_tree.insert("", tk.END, values=(
                        data.get('frame', ''),
                        f"{data.get('time_sec', 0):.1f}",
                        pos[0] if pos else '',
                        pos[1] if pos else '',
                        'Y' if data.get('in_center') else 'N',
                        'Y' if data.get('is_resting') else 'N'
                    ))

            # 轨迹图标签页更新提示
            if hasattr(self, 'traj_canvas') and self.traj_canvas:
                self.traj_canvas.delete("all")
                if self.trajectory_points:
                    self.traj_canvas.create_text(
                        200, 80,
                        text=f"轨迹图已生成\n({len(self.trajectory_points)} 个轨迹点)",
                        fill="#10B981", font=("Microsoft YaHei", 11), justify=tk.CENTER
                    )
                else:
                    self.traj_canvas.create_text(
                        200, 80, text="无轨迹数据",
                        fill="#EF4444", font=("Microsoft YaHei", 11)
                    )

            # 统计图标签页更新
            if hasattr(self, 'stats_chart_canvas') and self.stats_chart_canvas:
                self.stats_chart_canvas.delete("all")
                self.stats_chart_canvas.create_text(
                    200, 80,
                    text=f"总距离: {self.total_distance:.2f} cm\n"
                         f"中心距离: {self.center_distance:.2f} cm\n"
                         f"中心时间: {self.center_time:.2f} s",
                    fill="#CDD6F4", font=("Microsoft YaHei", 10), justify=tk.CENTER
                )

    def auto_save_results(self, video_file_path):
            """自动保存结果到视频同目录下，不弹窗"""
            if not self.frame_data:
                return

            try:
                video_dir = os.path.dirname(video_file_path)
                video_name = os.path.splitext(os.path.basename(video_file_path))[0]
                # 生成带时间戳的文件名，或者仅仅是 [VideoName]_Result.xlsx
                save_name = f"OFT_Result_{video_name}.xlsx"
                save_path = os.path.join(video_dir, save_name)

                # 如果文件已存在，可能覆盖或添加时间戳。这里简化为覆盖。

                with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                    # 汇总数据
                    summary_data = {
                        '指标': [
                            '视频文件',
                            '视频时长(秒)',
                            '总帧数',
                            '帧率(FPS)',
                            '旷场箱尺寸(cm)',
                            '总运动距离(cm)',
                            '中心区域距离(cm)',
                            '中心区域时间(秒)',
                            '中心距离占比(%)',
                            '中心时间占比(%)',
                            '轨迹点数'
                        ],
                        '值': [
                            os.path.basename(video_file_path),
                            f"{self.total_frames / self.fps:.2f}",
                            self.total_frames,
                            self.fps,
                            self.oft_size_cm,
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

                    # 详细轨迹数据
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

                print(f"Results auto-saved to: {save_path}")

            except Exception as e:
                print(f"Auto save failed for {video_file_path}: {e}")
