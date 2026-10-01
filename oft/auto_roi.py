import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt


def detect_open_field(img, edge_ratio=0.25, margin=3, sigma=5):
    """
    旷场区域自动检测 - 基于亮度梯度投影法

    适用于：白色/灰色底面 + 灰色墙壁的旷场装置
    优势：不受光照不均影响，检测的是底面与墙壁的交界线（边缘）

    参数:
        img: 输入图像 (BGR格式，OpenCV默认读取)
        edge_ratio: 边缘搜索比例 (0.0~0.5)，默认0.25表示只在图像边缘1/4区域搜索边界
        margin: 边界收缩像素数，向内微调确保在底面内部
        sigma: 高斯平滑核大小，越大越平滑但可能丢失细节

    返回:
        dict: 包含以下字段
            - bbox: (x, y, w, h) 正外接矩形
            - center: (cx, cy) 中心点
            - area: 旷场面积（像素）
            - corners: 四个角点 [(TL), (TR), (BR), (BL)]
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # 1. 计算 Sobel 梯度（检测底面与墙壁的交界线）
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    # 2. X/Y 方向梯度投影
    x_proj = np.sum(grad_mag, axis=0)
    y_proj = np.sum(grad_mag, axis=1)

    # 3. 高斯平滑去噪
    x_smooth = gaussian_filter1d(x_proj, sigma=sigma)
    y_smooth = gaussian_filter1d(y_proj, sigma=sigma)

    # 4. 在边缘区域找最大梯度峰值（边界位置）
    edge_w = int(w * edge_ratio)
    edge_h = int(h * edge_ratio)

    # 左边界：在图像左侧 edge_w 范围内找最大梯度
    left_peak = int(np.argmax(x_smooth[:edge_w]))
    # 右边界：在图像右侧 edge_w 范围内找最大梯度
    right_peak = int(w - edge_w + np.argmax(x_smooth[-edge_w:]))
    # 上边界：在图像顶部 edge_h 范围内找最大梯度
    top_peak = int(np.argmax(y_smooth[:edge_h]))
    # 下边界：在图像底部 edge_h 范围内找最大梯度
    bottom_peak = int(h - edge_h + np.argmax(y_smooth[-edge_h:]))

    # 5. 边界微调：向内收缩 margin 像素，确保在底面内部
    left = left_peak + margin
    top = top_peak + margin
    right = right_peak - margin
    bottom = bottom_peak - margin

    bw = right - left
    bh = bottom - top

    if bw <= 0 or bh <= 0:
        return None

    return {
        'bbox': (left, top, bw, bh),
        'center': ((left + right) // 2, (top + bottom) // 2),
        'area': bw * bh,
        'corners': [(left, top), (right, top), (right, bottom), (left, bottom)]
    }


def draw_detection(img, result, color=(0, 255, 0), thickness=3, show_info=True):
    """
    在图像上绘制旷场检测框

    参数:
        img: 输入图像 (BGR格式)
        result: detect_open_field() 的返回值
        color: 框线颜色 (B, G, R)
        thickness: 线宽
        show_info: 是否显示文字信息

    返回:
        绘制后的图像 (BGR格式)
    """
    if result is None:
        return img

    vis = img.copy()
    x, y, w, h = result['bbox']
    cx, cy = result['center']

    # 画矩形框
    cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)

    # 画中心点
    cv2.circle(vis, (cx, cy), 8, (255, 255, 0), -1)
    cv2.circle(vis, (cx, cy), 8, (0, 0, 0), 2)

    # 标注四个角点
    corner_names = ['TL', 'TR', 'BR', 'BL']
    for (px, py), name in zip(result['corners'], corner_names):
        cv2.circle(vis, (px, py), 6, (255, 0, 255), -1)
        cv2.putText(vis, name, (px - 12, py - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # 显示信息
    if show_info:
        info = f"Box: ({x},{y},{w},{h})  Center:({cx},{cy})  Area:{result['area']:,}"
        cv2.putText(vis, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return vis


def detect_open_field_with_debug(img, save_path=None):
    """
    带调试信息的旷场检测，可视化中间过程

    参数:
        img: 输入图像
        save_path: 调试图保存路径（可选）

    返回:
        dict: 检测结果
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # 计算梯度
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    # 投影
    x_proj = np.sum(grad_mag, axis=0)
    y_proj = np.sum(grad_mag, axis=1)
    x_smooth = gaussian_filter1d(x_proj, sigma=5)
    y_smooth = gaussian_filter1d(y_proj, sigma=5)

    # 检测
    result = detect_open_field(img)

    # 可视化调试
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 原图
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    # 灰度图
    axes[0, 1].imshow(gray, cmap='gray')
    axes[0, 1].set_title('Grayscale')
    axes[0, 1].axis('off')

    # 梯度幅值
    axes[0, 2].imshow(grad_mag, cmap='hot')
    axes[0, 2].set_title('Gradient Magnitude')
    axes[0, 2].axis('off')

    # X投影
    axes[1, 0].plot(x_proj, alpha=0.5, label='raw')
    axes[1, 0].plot(x_smooth, linewidth=2, label='smoothed')
    if result:
        axes[1, 0].axvline(x=result['bbox'][0], color='r', linestyle='--', label='left')
        axes[1, 0].axvline(x=result['bbox'][0] + result['bbox'][2], color='g', linestyle='--', label='right')
    axes[1, 0].set_title('X Projection')
    axes[1, 0].legend()

    # Y投影
    axes[1, 1].plot(y_proj, alpha=0.5, label='raw')
    axes[1, 1].plot(y_smooth, linewidth=2, label='smoothed')
    if result:
        axes[1, 1].axvline(x=result['bbox'][1], color='r', linestyle='--', label='top')
        axes[1, 1].axvline(x=result['bbox'][1] + result['bbox'][3], color='g', linestyle='--', label='bottom')
    axes[1, 1].set_title('Y Projection')
    axes[1, 1].legend()

    # 检测结果
    vis = draw_detection(img, result)
    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    axes[1, 2].imshow(vis_rgb)
    axes[1, 2].set_title('Detection Result')
    axes[1, 2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.show()

    return result


# ========== 使用示例 ==========
if __name__ == "__main__":

    # 示例1：单张图片检测
    img = cv2.imread("your_image.jpg")
    result = detect_open_field(img)

    if result:
        print(f"检测成功!")
        print(f"  检测框: {result['bbox']}")
        print(f"  中心点: {result['center']}")
        print(f"  面积: {result['area']:,} 像素")

        # 绘制结果
        vis = draw_detection(img, result)
        cv2.imwrite("result.jpg", vis)
    else:
        print("检测失败")

    # 示例2：带调试信息
    # result = detect_open_field_with_debug(img, save_path="debug.png")

    # 示例3：批量处理视频
    # cap = cv2.VideoCapture("video.mp4")
    # while True:
    #     ret, frame = cap.read()
    #     if not ret:
    #         break
    #     result = detect_open_field(frame)
    #     vis = draw_detection(frame, result)
    #     cv2.imshow("Open Field", vis)
    #     if cv2.waitKey(1) & 0xFF == ord('q'):
    #         break
    # cap.release()
    # cv2.destroyAllWindows()