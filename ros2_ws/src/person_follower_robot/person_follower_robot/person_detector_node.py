#!/usr/bin/env python3
"""
person_detector_node.py

Generic (clothing-agnostic) person detector for the follow-me robot.

Differences from the original paper's approach:
  - Original: YOLOv3 fine-tuned on a custom "white shirt + blue jeans" dataset
    to re-identify one specific marked person.
  - Here: stock YOLOv8n pretrained on COCO, using only the generic "person"
    class (class id 0). No custom training / no clothing signature needed.

Because the detector no longer distinguishes people by appearance, "follow
the SAME person" is handled with simple centroid tracking: once a person is
detected, we keep locking onto whichever detected person is closest (in
image space) to the last tracked position, rather than re-picking the
largest/newest box every frame. This is not full re-ID, but it is enough to
avoid target-swapping when a second person briefly enters the frame edge.

Subscribes:
    /camera/image_raw        (sensor_msgs/Image, RGB)
    /camera/depth/image_raw  (sensor_msgs/Image, 32FC1 depth in meters)
Publishes:
    /person_follower/target  (geometry_msgs/PointStamped)
        x = forward distance (m), y = lateral offset (m), z = 0
        header.frame_id = "base_link"-ish (camera-relative, see note below)
    /person_follower/found   (std_msgs/Bool)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Bool
from person_follower_robot.ros_image_utils import imgmsg_to_cv2
import numpy as np
import math

try:
    from ultralytics import YOLO
except ImportError as e:
    raise ImportError(
        "This node needs the 'ultralytics' package: pip install ultralytics"
    ) from e

PERSON_CLASS_ID = 0  # COCO class 0 == "person" (generic, no clothing needed)


class PersonDetectorNode(Node):
    def __init__(self):
        super().__init__("person_detector_node")

        self.declare_parameter("rgb_topic", "/camera/image_raw")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw")
        self.declare_parameter("confidence_threshold", 0.5)
        self.declare_parameter("horizontal_fov", 1.047198)  # matches urdf camera fov
        self.declare_parameter("model_name", "yolov8n.pt")
        self.declare_parameter("max_track_jump_px", 200.0)

        rgb_topic = self.get_parameter("rgb_topic").get_parameter_value().string_value
        depth_topic = (
            self.get_parameter("depth_topic").get_parameter_value().string_value
        )
        self.conf_thresh = (
            self.get_parameter("confidence_threshold")
            .get_parameter_value()
            .double_value
        )
        self.hfov = (
            self.get_parameter("horizontal_fov").get_parameter_value().double_value
        )
        self.max_track_jump_px = (
            self.get_parameter("max_track_jump_px").get_parameter_value().double_value
        )
        model_name = self.get_parameter("model_name").get_parameter_value().string_value

        self.get_logger().info("Loading YOLOv8 model (generic person class)...")
        self.model = YOLO(model_name)

        self.latest_depth = None
        self.tracked_center = None  # (u, v) pixel location of currently locked target

        self.target_pub = self.create_publisher(
            PointStamped, "/person_follower/target", 10
        )
        self.found_pub = self.create_publisher(Bool, "/person_follower/found", 10)

        self.create_subscription(Image, depth_topic, self.depth_cb, 10)
        self.create_subscription(Image, rgb_topic, self.rgb_cb, 10)

        self.get_logger().info("Person detector ready.")

    def depth_cb(self, msg: Image):
        # 32FC1 depth image, meters, NaN/inf where no return
        self.latest_depth = imgmsg_to_cv2(msg)

    def rgb_cb(self, msg: Image):
        frame = imgmsg_to_cv2(
            msg
        )  # returned as BGR uint8, same as cv_bridge's 'bgr8' output
        h, w = frame.shape[:2]

        results = self.model(frame, verbose=False)[0]

        candidates = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id != PERSON_CLASS_ID or conf < self.conf_thresh:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0
            candidates.append(
                {"bbox": (x1, y1, x2, y2), "center": (u, v), "conf": conf}
            )

        if not candidates:
            self.tracked_center = None
            self.found_pub.publish(Bool(data=False))
            return

        chosen = self._pick_target(candidates)
        self.tracked_center = chosen["center"]

        distance = self._lookup_depth(chosen["bbox"], h, w)
        if distance is None:
            self.found_pub.publish(Bool(data=False))
            return

        # Bearing angle from image-plane x offset and camera horizontal FOV
        u_center = chosen["center"][0]
        norm_x = (u_center - w / 2.0) / (w / 2.0)  # -1 (left) .. +1 (right)
        angle = -norm_x * (self.hfov / 2.0)  # +angle = person to the left

        point = PointStamped()
        point.header.stamp = self.get_clock().now().to_msg()
        point.header.frame_id = "camera_link"
        point.point.x = distance * math.cos(angle)  # forward
        point.point.y = distance * math.sin(angle)  # lateral
        point.point.z = 0.0

        self.target_pub.publish(point)
        self.found_pub.publish(Bool(data=True))

    def _pick_target(self, candidates):
        """Lock onto the person closest to the previously tracked position.
        If no prior lock (or the jump is too large / first detection),
        fall back to the highest-confidence detection."""
        if self.tracked_center is not None:
            tracked = self.tracked_center  # local copy: lets the type checker
            # narrow this to non-None inside
            # the lambda closures below
            best = min(
                candidates,
                key=lambda c: math.hypot(
                    c["center"][0] - tracked[0], c["center"][1] - tracked[1]
                ),
            )
            dist_px = math.hypot(
                best["center"][0] - tracked[0], best["center"][1] - tracked[1]
            )
            if dist_px <= self.max_track_jump_px:
                return best
        return max(candidates, key=lambda c: c["conf"])

    def _lookup_depth(self, bbox, h, w):
        if self.latest_depth is None:
            return None
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        # Sample a small patch around the bbox center (more robust than one pixel)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        patch = self.latest_depth[max(0, cy - 5) : cy + 5, max(0, cx - 5) : cx + 5]
        valid = patch[np.isfinite(patch) & (patch > 0.0)]
        if valid.size == 0:
            return None
        return float(np.median(valid))


def main(args=None):
    rclpy.init(args=args)
    node = PersonDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
