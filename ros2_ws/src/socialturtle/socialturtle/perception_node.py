import math
import os
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String
import message_filters
from ament_index_python.packages import get_package_share_directory

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


def imgmsg_to_bgr(msg: Image) -> np.ndarray:
    """Manual sensor_msgs/Image -> BGR numpy conversion (no cv_bridge, so
    there's no dependency on its NumPy-1.x-compiled C extension)."""
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    if msg.encoding == "rgb8":
        arr = arr[:, :, ::-1]
    elif msg.encoding == "bgr8":
        pass
    elif msg.encoding == "mono8":
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError(f"Unsupported color encoding: {msg.encoding}")
    return np.ascontiguousarray(arr)


def imgmsg_to_depth(msg: Image) -> np.ndarray:
    """Manual sensor_msgs/Image -> raw depth numpy conversion."""
    if msg.encoding in ("16UC1", "mono16"):
        dtype = np.uint16
    elif msg.encoding == "32FC1":
        dtype = np.float32
    else:
        raise ValueError(f"Unsupported depth encoding: {msg.encoding}")
    arr = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, msg.width)
    return np.ascontiguousarray(arr)


def bgr_to_imgmsg(img: np.ndarray, header) -> Image:
    """Manual BGR numpy -> sensor_msgs/Image conversion."""
    msg = Image()
    msg.header = header
    msg.height, msg.width = img.shape[:2]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(img).tobytes()
    return msg


class SimpleKalman2D:
    """Constant-velocity 2D Kalman filter (mirrors Paper 2, Eqs. 4-8)."""

    def __init__(self, x, y, process_noise=2.0, meas_noise=15.0):
        self.x = np.array([x, y, 0.0, 0.0], dtype=float)
        self.P = np.eye(4) * 100.0
        self.q = process_noise
        self.R = np.eye(2) * meas_noise
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)

    def predict(self, dt):
        F = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
        )
        Q = np.eye(4) * self.q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[0], self.x[1]

    def update(self, zx, zy):
        z = np.array([zx, zy], dtype=float)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def center(self):
        return float(self.x[0]), float(self.x[1])


def upper_body_hist(bgr_crop):
    """HSV histogram of the top 40% of a person crop — mirrors Paper 2's
    'shirt' signature used for cosine-similarity reacquisition."""
    if bgr_crop is None or bgr_crop.size == 0:
        return None
    h = bgr_crop.shape[0]
    upper = bgr_crop[0 : max(1, int(h * 0.4)), :]
    if upper.size == 0:
        return None
    hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 16, 16], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def cosine_similarity(a, b):
    if a is None or b is None:
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception_node")

        self.declare_parameter("color_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("model_path", "")
        self.declare_parameter("score_threshold", 0.5)
        self.declare_parameter("max_coast_frames", 15)
        self.declare_parameter("max_lost_frames", 60)
        self.declare_parameter("reacquire_threshold", 0.80)
        self.declare_parameter("gate_pixels", 150.0)
        self.declare_parameter("process_every_n", 1)

        color_topic: str = (
            self.get_parameter("color_topic").get_parameter_value().string_value
        )
        depth_topic: str = (
            self.get_parameter("depth_topic").get_parameter_value().string_value
        )
        info_topic: str = (
            self.get_parameter("camera_info_topic").get_parameter_value().string_value
        )
        model_path: str = (
            self.get_parameter("model_path").get_parameter_value().string_value
        )
        self.score_threshold: float = (
            self.get_parameter("score_threshold").get_parameter_value().double_value
        )
        self.max_coast: int = (
            self.get_parameter("max_coast_frames").get_parameter_value().integer_value
        )
        self.max_lost: int = (
            self.get_parameter("max_lost_frames").get_parameter_value().integer_value
        )
        self.reacquire_threshold: float = (
            self.get_parameter("reacquire_threshold").get_parameter_value().double_value
        )
        self.gate_pixels: float = (
            self.get_parameter("gate_pixels").get_parameter_value().double_value
        )
        self.process_every_n: int = max(
            1, self.get_parameter("process_every_n").get_parameter_value().integer_value
        )

        if not model_path:
            model_path = os.path.join(
                get_package_share_directory("socialturtle"),
                "models",
                "efficientdet_lite0.tflite",
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.ObjectDetectorOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            max_results=8,
            score_threshold=self.score_threshold,
            category_allowlist=["person"],
        )
        self.detector = mp_vision.ObjectDetector.create_from_options(options)

        self.fx = None
        self.cx = None

        self.create_subscription(CameraInfo, info_topic, self.info_cb, 10)

        color_sub = message_filters.Subscriber(self, Image, color_topic)
        depth_sub = message_filters.Subscriber(self, Image, depth_topic)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub], queue_size=10, slop=0.1
        )
        self.sync.registerCallback(self.frame_cb)

        self.pub_state = self.create_publisher(String, "/socialturtle/state", 10)
        self.pub_target = self.create_publisher(
            PointStamped, "/socialturtle/target", 10
        )
        self.pub_debug = self.create_publisher(Image, "/socialturtle/debug_image", 10)

        self.kf = None
        self.signature = None
        self.age_lost = 0
        self.state = "SEARCHING"
        self.last_time = self.get_clock().now().nanoseconds / 1e9
        self.frame_count = 0

        self.get_logger().info(f"Loaded person detector model: {model_path}")

    def info_cb(self, msg: CameraInfo):
        self.fx = msg.k[0]
        self.cx = msg.k[2]

    def get_depth_at(self, depth_img, cx_px, cy_px, encoding):
        h, w = depth_img.shape[:2]
        x0, x1 = max(0, int(cx_px) - 3), min(w, int(cx_px) + 4)
        y0, y1 = max(0, int(cy_px) - 3), min(h, int(cy_px) + 4)
        if x1 <= x0 or y1 <= y0:
            return -1.0
        patch = depth_img[y0:y1, x0:x1].astype(np.float32)
        patch = patch[np.isfinite(patch)]
        patch = patch[patch > 0]
        if patch.size == 0:
            return -1.0
        d = float(np.median(patch))
        if encoding in ("16UC1", "mono16"):
            d = d / 1000.0  # mm -> m
        return d

    def frame_cb(self, color_msg: Image, depth_msg: Image):
        self.frame_count += 1
        if self.frame_count % self.process_every_n != 0:
            return

        now = self.get_clock().now().nanoseconds / 1e9
        dt = max(now - self.last_time, 1e-3)
        self.last_time = now

        bgr = imgmsg_to_bgr(color_msg)
        depth = imgmsg_to_depth(depth_msg)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self.detector.detect(mp_image)
        boxes = []
        for det in result.detections:
            bb = det.bounding_box
            x1, y1 = bb.origin_x, bb.origin_y
            x2, y2 = bb.origin_x + bb.width, bb.origin_y + bb.height
            score = det.categories[0].score if det.categories else 0.0
            boxes.append((x1, y1, x2, y2, score))

        locked_box = None

        if self.kf is not None:
            pred_x, pred_y = self.kf.predict(dt)
            best, best_d = None, None
            for b in boxes:
                cx = (b[0] + b[2]) / 2.0
                cy = (b[1] + b[3]) / 2.0
                d = math.hypot(cx - pred_x, cy - pred_y)
                if d < self.gate_pixels and (best_d is None or d < best_d):
                    best, best_d = b, d
            if best is not None:
                cx = (best[0] + best[2]) / 2.0
                cy = (best[1] + best[3]) / 2.0
                self.kf.update(cx, cy)
                self.age_lost = 0
                self.state = "LOCKED"
                locked_box = best
                crop = bgr[best[1] : best[3], best[0] : best[2]]
                new_hist = upper_body_hist(crop)
                if new_hist is not None:
                    self.signature = new_hist
            else:
                self.age_lost += 1
                if self.age_lost <= self.max_coast:
                    self.state = "COASTING"
                else:
                    self.state = "LOST"
                    if self.age_lost > self.max_lost:
                        self.kf = (
                            None  # give up; fall through to full reacquire search below
                        )

        if self.kf is None and boxes:
            best_sim, best_box = -1.0, None
            if self.signature is not None:
                for b in boxes:
                    crop = bgr[b[1] : b[3], b[0] : b[2]]
                    h = upper_body_hist(crop)
                    sim = cosine_similarity(self.signature, h)
                    if sim > best_sim:
                        best_sim, best_box = sim, b

            if (
                best_box is not None
                and self.signature is not None
                and best_sim >= self.reacquire_threshold
            ):
                best = best_box
            else:
                # No prior signature, or no good match: lock onto the largest
                # (closest / most prominent) person, as in Paper 2's initial lock.
                best = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

            cx = (best[0] + best[2]) / 2.0
            cy = (best[1] + best[3]) / 2.0
            self.kf = SimpleKalman2D(cx, cy)
            self.age_lost = 0
            self.state = "LOCKED"
            locked_box = best
            crop = bgr[best[1] : best[3], best[0] : best[2]]
            self.signature = upper_body_hist(crop)

        if self.kf is None:
            self.state = "SEARCHING"

        state_msg = String()
        state_msg.data = self.state
        self.pub_state.publish(state_msg)

        if self.kf is not None and self.fx is not None and self.cx is not None:
            px, py = self.kf.center
            bearing = math.atan2(self.cx - px, self.fx)  # + = target left of center
            distance = -1.0
            if locked_box is not None:
                distance = self.get_depth_at(depth, px, py, depth_msg.encoding)

            target_msg = PointStamped()
            target_msg.header = color_msg.header
            target_msg.point.x = bearing
            target_msg.point.y = distance
            target_msg.point.z = 1.0
            self.pub_target.publish(target_msg)

        self.publish_debug(bgr, boxes, locked_box, color_msg.header)

    def publish_debug(self, bgr, boxes, locked_box, header):
        vis = bgr.copy()
        for b in boxes:
            color = (0, 255, 0) if b is locked_box else (128, 128, 128)
            cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), color, 2)
        cv2.putText(
            vis,
            f"state: {self.state}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        img_msg = bgr_to_imgmsg(vis, header)
        self.pub_debug.publish(img_msg)


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
