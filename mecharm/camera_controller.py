from dataclasses import dataclass, replace
from time import monotonic

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

import config


HSV_RANGES = {
    "red": (((0, 80, 50), (10, 255, 255)), ((170, 80, 50), (180, 255, 255))),
    "blue": (
        ((95, 80, 50), (135, 255, 255)),
        ((94, 150, 18), (135, 255, 49)),
    ),
    "yellow": (((20, 80, 80), (40, 255, 255)),),
    "green": (((40, 60, 40), (90, 255, 255)),),
}
@dataclass(frozen=True)
class Target:
    pixel: tuple[int, int]
    camera_mm: np.ndarray
    edge_rays: np.ndarray
    contour: np.ndarray | None = None
    thickness_mm: float | None = None
    measured_size_mm: tuple[float, float] | None = None


def object_depth_m(frame, contour, u, v):
    x0, y0 = max(0, u - 5), max(0, v - 5)
    x1, y1 = min(frame.get_width(), u + 6), min(frame.get_height(), v + 6)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.drawContours(mask, [contour - (x0, y0)], 0, 255, cv2.FILLED)
    depths = [frame.get_distance(int(x + x0), int(y + y0)) for y, x in np.argwhere(mask)]
    valid = np.asarray([d for d in depths if np.isfinite(d) and d > 0])
    if len(valid) < 7:
        return None
    median = np.median(valid)
    inliers = valid[np.abs(valid - median) <= 0.008]
    if len(inliers) < max(7, 0.7 * len(valid)):
        return None
    return float(np.median(inliers))


def target_from_contour(frame, contour):
    moments = cv2.moments(contour)
    u = round(moments["m10"] / moments["m00"])
    v = round(moments["m01"] / moments["m00"])
    depth = object_depth_m(frame, contour, u, v)
    if depth is None:
        return None

    intrinsics = frame.profile.as_video_stream_profile().get_intrinsics()
    center = rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], depth)
    corners = cv2.boxPoints(cv2.minAreaRect(contour))
    edges = np.roll(corners, -1, axis=0) - corners
    longest = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    rays = [
        rs.rs2_deproject_pixel_to_point(intrinsics, pixel.tolist(), 1.0)
        for pixel in (np.array([u, v]) - longest / 4, np.array([u, v]) + longest / 4)
    ]
    if not np.isfinite(center).all() or not np.isfinite(rays).all():
        return None
    return Target((u, v), np.asarray(center) * 1000, np.asarray(rays), contour)


class CameraController:
    def __init__(self, color, shape):
        if len(rs.context().query_devices()) == 0:
            raise RuntimeError("RealSense が認識されていません")
        self.color = color
        self.shape = shape
        self.model = YOLO(str(config.YOLO_MODEL))
        if shape not in self.model.names.values():
            raise ValueError(f"YOLO モデルにクラス {shape} がありません")
        self.pipeline = rs.pipeline()
        self.streams = rs.config()
        self.streams.enable_stream(
            rs.stream.color, config.IMAGE_WIDTH, config.IMAGE_HEIGHT, rs.format.bgr8, 30
        )
        self.streams.enable_stream(
            rs.stream.depth, config.IMAGE_WIDTH, config.IMAGE_HEIGHT, rs.format.z16, 30
        )
        self.align = rs.align(rs.stream.color)

    def __enter__(self):
        self.pipeline.start(self.streams)
        return self

    def __exit__(self, *_):
        self.pipeline.stop()

    def detect(self, image, depth):
        result = self.model.predict(
            source=image, conf=config.YOLO_CONFIDENCE, iou=config.YOLO_IOU, verbose=False
        )[0]
        if result.boxes is None:
            return None, False
        candidates = []
        for box in result.boxes:
            if self.model.names[int(box.cls.item())] != self.shape:
                continue
            x1, y1, x2, y2 = np.rint(box.xyxy[0].cpu().numpy()).astype(int)
            height, width = image.shape[:2]
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)
            if x2 <= x1 or y2 <= y1:
                continue
            hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in HSV_RANGES[self.color]:
                mask |= cv2.inRange(hsv, low, high)
            kernel = np.ones((5, 5), dtype=np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(contour)
                if area >= 200:
                    candidates.append((area, contour + (x1, y1)))

        for _, contour in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
            target = target_from_contour(depth, contour.astype(np.int32))
            if target is not None:
                return target, True
        return None, bool(candidates)

    def locate(self, *, refine=None, stability_mm=8., sample_count=3, combine=None, on_frame=None):
        for _ in range(8):
            self.pipeline.wait_for_frames(1500)

        deadline = monotonic() + config.SEARCH_TIMEOUT_S
        observations = []
        saw_color_match = False
        saw_depth = False
        refinement_error = None
        while monotonic() < deadline:
            frames = self.pipeline.wait_for_frames(1500)
            aligned = self.align.process(frames)
            color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
            if not color or not depth:
                observations.clear()
                continue
            target, color_match = self.detect(np.asanyarray(color.get_data()), depth)
            saw_color_match |= color_match
            if target is None:
                if on_frame is not None:
                    on_frame(color, depth, None, "no_target_or_depth")
                observations.clear()
                continue
            saw_depth = True
            if refine is not None:
                try:
                    target = refine(target, depth)
                except ValueError as error:
                    if hasattr(error, "measured_size_mm"):
                        target = replace(target, measured_size_mm=error.measured_size_mm)
                    if on_frame is not None:
                        on_frame(color, depth, target, str(error))
                    refinement_error = error
                    observations.clear()
                    continue
            if on_frame is not None:
                on_frame(color, depth, target, None)
            if any(np.linalg.norm(target.camera_mm - other.camera_mm) > stability_mm for other in observations):
                observations.clear()
            observations.append(target)
            if len(observations) == sample_count:
                if combine is not None:
                    try:
                        return combine(observations)
                    except ValueError as error:
                        refinement_error = error
                        observations.clear()
                        continue
                center = np.median([item.camera_mm for item in observations], axis=0)
                return min(observations, key=lambda item: np.linalg.norm(item.camera_mm - center))

        if refinement_error is not None:
            raise RuntimeError(f"サーチ画像で LEGO の中心と作業面を確定できません。{refinement_error}")
        if saw_depth:
            raise RuntimeError(f"LEGO の三次元位置が連続 {sample_count} フレームで安定しませんでした")
        if saw_color_match:
            raise RuntimeError("LEGO は検出されましたが、有効な深度が得られませんでした")
        raise RuntimeError(f"{self.color} の {self.shape} が見つかりませんでした")
