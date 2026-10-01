import cv2
import numpy as np


class ArenaHoughCalibrator:
    """
    旷场自动标定 - Canny边缘 + 霍夫线变换
    无需阈值，不受光照变化影响
    """

    def __init__(self, arena_size=650, canny_low=50, canny_high=150,
                 hough_threshold=30, min_line_length=100, max_line_gap=50):
        self.arena_size = arena_size
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.hough_threshold = hough_threshold
        self.min_line_length = min_line_length
        self.max_line_gap = max_line_gap
        self.M = None
        self.M_inv = None
        self.corners = None

    def detect_arena(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        return self.detect_arena_from_frame(img)

    def detect_arena_from_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)

        lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                threshold=self.hough_threshold,
                                minLineLength=self.min_line_length,
                                maxLineGap=self.max_line_gap)

        if lines is None or len(lines) < 4:
            raise ValueError("未检测到足够线段，尝试放宽参数")

        horizontal = []
        vertical = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
            if angle < 20 or angle > 160:
                horizontal.append((x1, y1, x2, y2))
            elif 70 < angle < 110:
                vertical.append((x1, y1, x2, y2))

        if len(horizontal) < 2 or len(vertical) < 2:
            raise ValueError("未检测到足够边界线")

        top = min(horizontal, key=lambda l: (l[1] + l[3]) / 2)
        bottom = max(horizontal, key=lambda l: (l[1] + l[3]) / 2)
        left = min(vertical, key=lambda l: (l[0] + l[2]) / 2)
        right = max(vertical, key=lambda l: (l[0] + l[2]) / 2)

        def intersect(l1, l2):
            x1, y1, x2, y2 = l1
            x3, y3, x4, y4 = l2
            d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if d == 0:
                return None
            px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / d
            py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / d
            return (px, py)

        corners = [
            intersect(top, left),
            intersect(top, right),
            intersect(bottom, right),
            intersect(bottom, left),
        ]
        if any(c is None for c in corners):
            raise ValueError("线段交点计算失败")

        self.corners = np.array(corners, dtype=np.float32)
        return self.corners

    def calibrate(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        return self.calibrate_from_frame(img)

    def calibrate_from_frame(self, frame):
        self.detect_arena_from_frame(frame)
        dst = np.array([
            [0, 0],
            [self.arena_size, 0],
            [self.arena_size, self.arena_size],
            [0, self.arena_size]
        ], dtype=np.float32)
        self.M = cv2.getPerspectiveTransform(self.corners, dst)
        self.M_inv = np.linalg.inv(self.M)
        return self.M

    def correct_image(self, image):
        return cv2.warpPerspective(image, self.M, (self.arena_size, self.arena_size))

    def transform_point(self, point):
        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        r = cv2.perspectiveTransform(pt, self.M)
        return (float(r[0][0][0]), float(r[0][0][1]))

    def is_inside_arena(self, point):
        return 0 <= point[0] <= self.arena_size and 0 <= point[1] <= self.arena_size

    def get_zone(self, point, grid_size=5):
        if not self.is_inside_arena(point):
            return None
        cell = self.arena_size / grid_size
        col = min(int(point[0] / cell), grid_size - 1)
        row = min(int(point[1] / cell), grid_size - 1)
        return (row, col, row * grid_size + col + 1)

    def compute_bounding_square(self):
        if self.corners is None:
            return None
        x_min = int(min(self.corners[i][0] for i in range(4)))
        x_max = int(max(self.corners[i][0] for i in range(4)))
        y_min = int(min(self.corners[i][1] for i in range(4)))
        y_max = int(max(self.corners[i][1] for i in range(4)))
        side_length = int(min(x_max - x_min, y_max - y_min))
        return (x_min, y_min, side_length)

    def draw_overlay(self, frame, grid_divisions=4):
        overlay = frame.copy()
        if self.corners is None:
            return overlay

        pts = self.corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts], True, (0, 255, 0), 2)

        if self.M is not None and self.M_inv is not None:
            cell_size = self.arena_size / grid_divisions
            for i in range(1, grid_divisions):
                h_start = self._inv_transform_line(
                    (0, i * cell_size), (self.arena_size, i * cell_size))
                if h_start:
                    cv2.line(overlay, h_start[0], h_start[1], (100, 100, 100), 1)

                v_start = self._inv_transform_line(
                    (i * cell_size, 0), (i * cell_size, self.arena_size))
                if v_start:
                    cv2.line(overlay, v_start[0], v_start[1], (100, 100, 100), 1)

            center_cell_start = self.arena_size / 4
            center_cell_end = 3 * self.arena_size / 4
            center_corners = [
                self._inv_transform_point((center_cell_start, center_cell_start)),
                self._inv_transform_point((center_cell_end, center_cell_start)),
                self._inv_transform_point((center_cell_end, center_cell_end)),
                self._inv_transform_point((center_cell_start, center_cell_end)),
            ]
            if all(p is not None for p in center_corners):
                center_pts = np.array(center_corners, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(overlay, [center_pts], True, (255, 0, 0), 2)

        return overlay

    def _inv_transform_point(self, pt):
        if self.M_inv is None:
            return None
        p = np.array([[[pt[0], pt[1]]]], dtype=np.float32)
        r = cv2.perspectiveTransform(p, self.M_inv)
        return (int(r[0][0][0]), int(r[0][0][1]))

    def _inv_transform_line(self, pt1, pt2):
        p1 = self._inv_transform_point(pt1)
        p2 = self._inv_transform_point(pt2)
        if p1 is None or p2 is None:
            return None
        return (p1, p2)


if __name__ == '__main__':
    calibrator = ArenaHoughCalibrator(arena_size=650)
    calibrator.calibrate('your_image.png')

    for frame in []:
        mouse_box = None
        if mouse_box is not None:
            cx, cy = (mouse_box[0] + mouse_box[2]) / 2, (mouse_box[1] + mouse_box[3]) / 2
            corrected_pos = calibrator.transform_point((cx, cy))
            if calibrator.is_inside_arena(corrected_pos):
                zone = calibrator.get_zone(corrected_pos)
                print(f"Zone: {zone}")
