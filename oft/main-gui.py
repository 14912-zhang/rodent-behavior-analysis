import tkinter as tk
import cv2
import os
import sys
import pathlib

CURRENT_DIR = pathlib.Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from oft_gui_functions import GUIFunctions
from oft_roi_functions import ROIFunctions
from oft_analysis_functions import AnalysisFunctions


class OFTAnalyzer(GUIFunctions, ROIFunctions, AnalysisFunctions):

    def __init__(self, root):
            self.root = root
            self.root.title("Open Field Test")
            self.root.geometry("1600x980")
            self.root.configure(bg="#1E1E2E")

            # 状态变量
            self.model_path = r"D:\code\behavior_test\version2\oft\MODEL\best.pt"
            self.video_path = ""
            self.video_files = []
            self.video_rois = {}  # 存储每个视频的ROI配置 {video_path: (x, y, side_length)}
            self.current_video_index = 0
            self.model = None
            self.cap = None
            self.is_detecting = False
            self.is_paused = False

            # 手动绘制状态
            self.is_drawing_mode = False
            self.draw_start_x = 0
            self.draw_start_y = 0
            self.draw_rect_id = None
            self.display_scale = 1.0
            self.offset_x = 0
            self.offset_y = 0

            # 视频信息
            self.total_frames = 0
            self.current_frame = 0
            self.fps = 30
            self.frame_width = 640
            self.frame_height = 480

            # 检测参数
            self.conf_threshold = 0.25
            self.iou_threshold = 0.45
            self.square_sample_frames = 30  # 采样前N帧尝试检测

            # 标定器相关参数
            self.arena_calibrator = None      # ArenaHoughCalibrator 实例 (用于透视矫正)
            self.arena_corners = None         # 四边形角点 (np.float32, 4x2)
            self.auto_detect_projection_params = {
                'edge_ratio': 0.25,
                'margin': 3,
                'sigma': 5,
            }
            self.arena_size_px = 650          # 矫正空间边长(px)
            self.grid_cells_corrected = []    # 矫正空间中的4x4网格坐标

            # Dark theme GUI references (populated during setup_ui)
            self.model_indicator_canvas = None
            self.model_name_label = None
            self.start_analysis_btn = None
            self.roi_thumbnail_label = None
            self.stats_value_labels = {}
            self.stats_bar_canvases = {}
            self.tab_trajectory = None
            self.tab_stats = None
            self.tab_data = None
            self.data_tree = None
            self.traj_canvas = None
            self.stats_chart_canvas = None
            self.pulse_circle = None
            self.status_indicator = None
            self.status_text = None
            self.status_video_label = None
            self.status_fps_label = None
            self.status_progress_label = None
            self.status_mem_label = None
            self.progress_canvas = None
            self.progress_bar_id = None
            self.pulse_phase = 0
            self.pulse_job_id = None
            self.analysis_pending_count = 0

            # 旷场测试相关参数
            self.square_area = None  # 检测到的正方形区域 (x, y, side_length)
            self.grid_cells = []  # 16个小格的坐标信息
            self.center_cells = []  # 中心4个小格的索引
            self.mouse_positions = []  # 小鼠位置历史
            self.trajectory_points = []  # 轨迹点

            # 运动分析数据
            self.total_distance = 0  # 总距离
            self.center_distance = 0  # 中心区域距离
            self.center_time = 0  # 中心区域时间
            self.frame_data = []  # 每帧数据记录

            # 比例尺（像素到厘米的转换）
            self.scale_cm_per_pixel = 1.0  # 默认值，可以根据实际尺寸调整
            self.oft_size_cm = 40.0  # 旷场箱尺寸（厘米）

            # UI更新参数
            self.ui_update_interval = 0.1  # UI更新间隔（秒）
            self.last_ui_update_time = 0

            # 分析时间段（秒）
            self.analysis_start_sec = 0.0
            self.analysis_end_sec = None

            # 分段分析设置（可选）
            self.enable_interval_analysis = tk.BooleanVar(value=False)
            self.interval_duration_var = tk.StringVar(value="30")

            # 速度频率分布设置（可选）
            self.enable_speed_histogram = tk.BooleanVar(value=False)
            self.export_speed_distribution_excel = tk.BooleanVar(value=False)
            self.speed_hist_min_var = tk.StringVar(value="0")
            self.speed_hist_max_var = tk.StringVar(value="30")
            self.speed_hist_bin_var = tk.StringVar(value="5")

            # 热力图设置
            self.enable_heatmap = tk.BooleanVar(value=False)
            self.heatmap_colormap_var = tk.StringVar(value="viridis")
            self.heatmap_sigma_var = tk.StringVar(value="5")

            # Event分段分析（按events.csv）
            self.enable_event_segment_analysis = tk.BooleanVar(value=False)
            self.video_event_files = {}  # {video_path: event_csv_path}
            self.video_cam_timestamp_files = {}  # {video_path: cam_timestamps_csv_path}

            self.setup_ui()
            self.load_model()



def main():
    # ??????????python main-gui.py --detect-square <video_path> [--save d:\path\preview.jpg]
    if len(sys.argv) >= 3 and sys.argv[1] == '--detect-square':
        video_path = sys.argv[2]
        save_path = None
        if len(sys.argv) >= 5 and sys.argv[3] == '--save':
            save_path = sys.argv[4]
        try:
            cap = cv2.VideoCapture(video_path)
            frames = []
            for _ in range(5):
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
            cap.release()
            if not frames:
                print(f'[ERROR] 无法读取视频: {video_path}')
                return
            from auto_roi import detect_open_field, draw_detection
            analyzer = OFTAnalyzer(tk.Tk())
            analyzer.root.withdraw()
            result = None
            preview = None

            for frame in frames:
                detection = detect_open_field(frame)
                if detection:
                    x, y, w, h = detection['bbox']
                    s = min(w, h)
                    result = (x, y, s)
                    preview = draw_detection(frame, detection)
                    break

            if result:
                x, y, s = result
                print(f'[OK] Projection detected: x={x}, y={y}, side={s}px')
                if save_path is None:
                    out_dir = os.path.join(os.path.dirname(__file__), 'output')
                    os.makedirs(out_dir, exist_ok=True)
                    save_path = os.path.join(out_dir, 'preview.jpg')
                cv2.imwrite(save_path, preview if preview is not None else frames[0])
                print(f'[OK] 预览已保存: {save_path}')
            else:
                print('[FAIL] 未检测到旷场区域')
            analyzer.root.destroy()
        except Exception as e:
            print(f'[ERROR] 检测出错: {e}')
        return

    root = tk.Tk()
    app = OFTAnalyzer(root)
    root.mainloop()


if __name__ == '__main__':
    main()
