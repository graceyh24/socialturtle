import math
import os
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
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


class PerceptionNode(Node):
    """
    Simplified static-target version: no Kalman filter / velocity model, no
    HSV-histogram re-identification. Assumes the tracked human does not move
    significantly between frames, so a brief detection dropout is handled by
    simply freezing the last known bbox rather than predicting motion -- for
    a stationary target this is more correct than a motion model anyway.
    Re-enable SimpleKalman2D + histogram reacquisition (see version history)
    once dynamic-target support is needed again.
    """

    def __init__(self):
        super().__init__("perception_node")

        self.declare_parameter("color_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("model_path", "")
        self.declare_parameter("score_threshold", 0.5)
        self.declare_parameter("max_coast_frames", 30)
        self.declare_parameter("max_lost_frames", 60)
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

        self.create_subscription(
            CameraInfo, info_topic, self.info_cb, qos_profile_sensor_data
        )

        color_sub = message_filters.Subscriber(
            self, Image, color_topic, qos_profile=qos_profile_sensor_data
        )
        depth_sub = message_filters.Subscriber(
            self, Image, depth_topic, qos_profile=qos_profile_sensor_data
        )
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub], queue_size=10, slop=0.1
        )
        self.sync.registerCallback(self.frame_cb)

        self.pub_state = self.create_publisher(String, "/socialturtle/state", 10)
        self.pub_target = self.create_publisher(
            PointStamped, "/socialturtle/target", 10
        )
        self.pub_debug = self.create_publisher(Image, "/socialturtle/debug_image", 10)

        self.locked_box = None  # (x1, y1, x2, y2, score) or None
        self.age_lost = 0
        self.state = "SEARCHING"
        self.last_valid_distance = -1.0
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
        self.get_logger().info("DEBUG: frame_cb fired", throttle_duration_sec=2.0)
        self.frame_count += 1
        if self.frame_count % self.process_every_n != 0:
            return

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

        if self.locked_box is not None:
            lx1, ly1, lx2, ly2 = self.locked_box[:4]
            lcx, lcy = (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0
            best, best_d = None, None
            for b in boxes:
                cx = (b[0] + b[2]) / 2.0
                cy = (b[1] + b[3]) / 2.0
                d = math.hypot(cx - lcx, cy - lcy)
                if d < self.gate_pixels and (best_d is None or d < best_d):
                    best, best_d = b, d

            if best is not None:
                self.locked_box = best
                self.age_lost = 0
                self.state = "LOCKED"
            else:
                # No matching detection this frame: freeze the last known
                # box in place rather than predicting motion, since the
                # target is assumed static. self.locked_box is left as-is.
                self.age_lost += 1
                if self.age_lost <= self.max_coast:
                    self.state = "COASTING"
                else:
                    self.state = "LOST"
                    if self.age_lost > self.max_lost:
                        self.locked_box = (
                            None  # give up, fall through to fresh lock below
                        )
                        self.last_valid_distance = -1.0

        if self.locked_box is None and boxes:
            # No re-identification: with a single static human assumed,
            # just lock onto the largest (closest / most prominent) person.
            self.locked_box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            self.age_lost = 0
            self.state = "LOCKED"

        if self.locked_box is None:
            self.state = "SEARCHING"

        state_msg = String()
        state_msg.data = self.state
        self.pub_state.publish(state_msg)

        published_distance = -1.0
        if self.locked_box is not None and self.fx is not None and self.cx is not None:
            lx1, ly1, lx2, ly2 = self.locked_box[:4]
            px, py = (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0
            bearing = math.atan2(self.cx - px, self.fx)  # + = target left of center

            distance = self.get_depth_at(depth, px, py, depth_msg.encoding)
            if distance <= 0.0:
                distance = self.last_valid_distance  # fall back through brief gaps
            else:
                self.last_valid_distance = distance
            published_distance = distance

            target_msg = PointStamped()
            target_msg.header = color_msg.header
            target_msg.point.x = bearing
            target_msg.point.y = distance
            target_msg.point.z = 1.0
            self.pub_target.publish(target_msg)

        self.publish_debug(
            bgr,
            boxes,
            self.locked_box,
            color_msg.header,
            depth,
            depth_msg.encoding,
            published_distance,
        )

    def publish_debug(
        self, bgr, boxes, locked_box, header, depth, encoding, published_distance
    ):
        vis = bgr.copy()
        for b in boxes:
            is_locked = locked_box is not None and b[:4] == locked_box[:4]
            color = (0, 255, 0) if is_locked else (128, 128, 128)
            cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), color, 2)

            box_cx = (b[0] + b[2]) / 2.0
            box_cy = (b[1] + b[3]) / 2.0
            raw_dist = self.get_depth_at(depth, box_cx, box_cy, encoding)
            raw_label = f"{raw_dist:.2f}m" if raw_dist > 0 else "raw: N/A"
            text_y = max(15, b[1] - 8)
            cv2.putText(
                vis, raw_label, (b[0], text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )

            if is_locked:
                pub_label = (
                    f"pub: {published_distance:.2f}m"
                    if published_distance > 0
                    else "pub: N/A"
                )
                pub_y = min(vis.shape[0] - 5, b[3] + 18)
                cv2.putText(
                    vis,
                    pub_label,
                    (b[0], pub_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

        # If the locked box was frozen this frame (no fresh detection matched
        # it), draw it separately since it won't appear in `boxes` above.
        if locked_box is not None and not any(b[:4] == locked_box[:4] for b in boxes):
            b = locked_box
            cv2.rectangle(
                vis, (b[0], b[1]), (b[2], b[3]), (0, 165, 255), 2
            )  # orange = frozen/coasting
            pub_label = (
                f"pub: {published_distance:.2f}m (frozen)"
                if published_distance > 0
                else "pub: N/A (frozen)"
            )
            pub_y = min(vis.shape[0] - 5, b[3] + 18)
            cv2.putText(
                vis,
                pub_label,
                (b[0], pub_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
            )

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
