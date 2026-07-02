#!/usr/bin/env python3
"""
behavior_controller.py  —  Gazebo Classic / ROS 2 Humble

State machine:
  WANDERING   → Nav2 random goals; robot searches for a human
  APPROACHING → Nav2 drives to a point TARGET_DISTANCE_M in front of the human;
                goal refreshed continuously as the human moves;
                Nav2 handles all obstacle avoidance
  CENTERING   → Nav2 cancelled; direct cmd_vel P controller rotates in place
                to face the human precisely
  PAUSING     → hold completely still for PAUSE_DURATION_S, then resume wander
"""

import math
import time
import random
import numpy as np
import rclpy
import rclpy.duration
import rclpy.time

from rclpy.node import Node
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Twist, PoseStamped, PointStamped
from nav2_msgs.action import NavigateToPose
from custom_msgs.msg import Detection

import tf2_ros
import tf2_geometry_msgs
from typing import cast

from pynput import keyboard

# ── States ───────────────────────────────────────────────────────────────────
WANDERING = 0
APPROACHING = 1  # Nav2 driving toward human
CENTERING = 2  # direct cmd_vel: rotate to face human after arriving
PAUSING = 3  # hold still for PAUSE_DURATION_S

# ── Target distance ───────────────────────────────────────────────────────────
TARGET_DISTANCE_M = 0.6096  # 2 feet — Nav2 stops this far from the human
NAV2_ARRIVE_TOLERANCE = 0.15  # depth margin to confirm Nav2 arrival (m)

# ── Pause ─────────────────────────────────────────────────────────────────────
PAUSE_DURATION_S = 10.0

# ── Centering (pure P, direct cmd_vel) ───────────────────────────────────────
CENTER_KP = 0.5
CENTER_MAX_ANG_VEL = 0.25  # rad/s — slow enough not to blur detection
CENTER_DEADBAND = 0.06  # fraction of half-image (~19 px on 640px)
CENTER_CONFIRM_TICKS = 15  # consecutive in-deadband ticks = done

# ── Nav2 approach goal refresh ────────────────────────────────────────────────
GOAL_UPDATE_DIST_M = 0.25  # resend if human odom pos changed > this
GOAL_UPDATE_INTERVAL = 0.8  # also resend every N seconds (heartbeat)

# ── Wander ────────────────────────────────────────────────────────────────────
WANDER_RADIUS_MIN = 0.8
WANDER_RADIUS_MAX = 2.5
WANDER_GOAL_INTERVAL_S = 8.0

# ── Camera / depth ────────────────────────────────────────────────────────────
IMAGE_WIDTH = 640
IMAGE_CENTER_X = IMAGE_WIDTH / 2.0
DEPTH_ROI_HALF = 10

# ── Per-state detection dropout tolerance (ticks × 0.01 s) ───────────────────
NO_DETECT_APPROACHING = 150  # 1.5 s — Nav2 may briefly lose detection mid-drive
NO_DETECT_CENTERING = 400  # 4.0 s — rotation causes motion blur
NO_DETECT_PAUSING = 500  # 5.0 s — stay paused even if detection flickers

# ── TF frames ─────────────────────────────────────────────────────────────────
CAMERA_FRAME = "camera_link"
BASE_FRAME = "base_link"
ODOM_FRAME = "odom"


# ── Pure P controller ─────────────────────────────────────────────────────────
class PController:
    def __init__(self, kp, max_output=1.0, deadband=0.0):
        self.kp = kp
        self.max_output = max_output
        self.deadband = deadband

    def compute(self, error: float) -> float:
        if abs(error) < self.deadband:
            return 0.0
        return max(-self.max_output, min(self.max_output, self.kp * error))

    def reset(self):
        pass


# ── Main node ─────────────────────────────────────────────────────────────────
class BehaviorController(Node):

    def __init__(self):
        super().__init__("behavior_controller_node")

        self.state = WANDERING

        # ── Detection / depth ─────────────────────────────────────────
        self.human_detection = None
        self.depth_image = None
        self.depth_encoding = None
        self.camera_info = None
        self.no_detection_count = 0

        # ── Centering ─────────────────────────────────────────────────
        self.center_ctrl = PController(
            kp=CENTER_KP, max_output=CENTER_MAX_ANG_VEL, deadband=CENTER_DEADBAND
        )
        self._center_ticks = 0
        self._last_ang_vel = 0.0  # coasted during brief dropouts

        # ── Pause ─────────────────────────────────────────────────────
        self._pause_start: float | None = None

        # ── Nav2 ──────────────────────────────────────────────────────
        self._nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self._current_goal_handle = None
        self._nav_ready = False
        self._wander_goal_time = 0.0
        self._last_goal_odom_xy = None
        self._last_goal_time = 0.0

        # ── TF ────────────────────────────────────────────────────────
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── Pub / sub ─────────────────────────────────────────────────
        self.cmd_vel_pub = self.create_publisher(Twist, "cmd_vel", 10)

        self.create_subscription(
            Image, "/camera/depth/image_raw", self.depth_callback, 10
        )
        self.create_subscription(
            CameraInfo, "/camera/color/camera_info", self.camera_info_callback, 10
        )
        self.create_subscription(Detection, "humdetect", self.humdetect_callback, 10)

        self.timer = self.create_timer(0.01, self.update_callback)
        self.get_logger().info("BehaviorController started. Waiting for Nav2...")

    # ── Sensor callbacks ──────────────────────────────────────────────────────

    def camera_info_callback(self, msg):
        if self.camera_info is None:
            self.camera_info = msg
            self.get_logger().info(
                f"Camera intrinsics: fx={msg.k[0]:.1f} fy={msg.k[4]:.1f} "
                f"cx={msg.k[2]:.1f} cy={msg.k[5]:.1f}"
            )

    def depth_callback(self, msg):
        if self.depth_encoding is None:
            self.depth_encoding = msg.encoding
            self.get_logger().info(f"Depth encoding: {msg.encoding}")
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.encoding == "32FC1":
            arr = raw.view(np.float32).reshape(msg.height, msg.width)
        elif msg.encoding == "16UC1":
            arr = raw.view(np.uint16).reshape(msg.height, msg.width).astype(np.float32)
            arr /= 1000.0
        else:
            return
        self.depth_image = arr

    def humdetect_callback(self, msg):
        if msg.width == 0 and msg.height == 0:
            return

        self.no_detection_count = 0
        self.human_detection = msg

        if self.state == WANDERING:
            self.get_logger().info("Human detected — cancelling wander. Approaching.")
            self._cancel_nav_goal()
            self._last_goal_odom_xy = None  # force immediate first goal send
            self._last_goal_time = 0.0
            self.state = APPROACHING

    # ── State machine (100 Hz) ────────────────────────────────────────────────

    def update_callback(self):
        if not self._nav_ready:
            if self._nav_client.server_is_ready():
                self._nav_ready = True
                self.get_logger().info("Nav2 ready. Beginning wander.")
            return

        if self.state == WANDERING:
            self._do_wander()
        elif self.state == APPROACHING:
            self._do_approach()
        elif self.state == CENTERING:
            self._do_centering()
        elif self.state == PAUSING:
            self._do_pause()

    # ── WANDERING ─────────────────────────────────────────────────────────────

    def _do_wander(self):
        now = time.time()
        if (
            self._current_goal_handle is not None
            and now - self._wander_goal_time < WANDER_GOAL_INTERVAL_S
        ):
            return

        try:
            robot_tf = self.tf_buffer.lookup_transform(
                ODOM_FRAME, BASE_FRAME, rclpy.time.Time()
            )
        except Exception:
            return

        rx = robot_tf.transform.translation.x
        ry = robot_tf.transform.translation.y
        angle = random.uniform(-math.pi, math.pi)
        radius = random.uniform(WANDER_RADIUS_MIN, WANDER_RADIUS_MAX)

        pose = PoseStamped()
        pose.header.frame_id = ODOM_FRAME
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = rx + radius * math.cos(angle)
        pose.pose.position.y = ry + radius * math.sin(angle)
        pose.pose.position.z = 0.0
        pose.pose.orientation.z = math.sin(angle / 2.0)
        pose.pose.orientation.w = math.cos(angle / 2.0)

        self._send_nav_goal(pose)
        self._wander_goal_time = now
        self.get_logger().info(
            f"Wander → ({pose.pose.position.x:.2f}, {pose.pose.position.y:.2f})"
        )

    # ── APPROACHING — Nav2 with continuously updated goal ─────────────────────

    def _do_approach(self):
        self.no_detection_count += 1
        if self.no_detection_count >= NO_DETECT_APPROACHING:
            self.get_logger().info("Detection lost during approach. Resuming wander.")
            self._cancel_nav_goal()
            self._reset_to_wander()
            return

        if self.human_detection is None or self.depth_image is None:
            return

        # Check if we're already close enough (depth confirms arrival)
        depth = self._sample_depth()
        if depth is not None and depth <= TARGET_DISTANCE_M + NAV2_ARRIVE_TOLERANCE:
            self._cancel_nav_goal()
            self._publish_vel(0.0, 0.0)
            self.get_logger().info(
                f"Arrived at {depth:.2f} m. Now centering to face human."
            )
            self.center_ctrl.reset()
            self._center_ticks = 0
            self._last_ang_vel = 0.0
            self.state = CENTERING
            return

        # Compute Nav2 goal: a point TARGET_DISTANCE_M short of the human in odom
        goal_pose = self._compute_goal_pose()
        if goal_pose is None:
            return

        gx = goal_pose.pose.position.x
        gy = goal_pose.pose.position.y
        now = time.time()

        send = False
        if self._last_goal_odom_xy is None:
            send = True
        else:
            moved = math.hypot(
                gx - self._last_goal_odom_xy[0], gy - self._last_goal_odom_xy[1]
            )
            if (
                moved > GOAL_UPDATE_DIST_M
                or (now - self._last_goal_time) >= GOAL_UPDATE_INTERVAL
            ):
                send = True

        if send:
            self._send_nav_goal(goal_pose)
            self._last_goal_odom_xy = (gx, gy)
            self._last_goal_time = now

    # ── CENTERING — face the human after arriving ─────────────────────────────

    def _do_centering(self):
        """
        Rotate in place with a pure P controller until the bounding box is
        horizontally centred.  Coasts at last known angular velocity during
        brief detection dropouts (motion blur) rather than stopping and
        potentially oscillating.
        """
        self.no_detection_count += 1
        if self.no_detection_count >= NO_DETECT_CENTERING:
            self.get_logger().info(
                "Detection lost during centering (4 s). Resuming wander."
            )
            self._publish_vel(0.0, 0.0)
            self._reset_to_wander()
            return

        if self.human_detection is None:
            # Coast — keep turning at last commanded velocity through the dropout
            self._publish_vel(0.0, self._last_ang_vel)
            return

        bbox_cx = self.human_detection.origin_x + self.human_detection.width / 2.0
        error = (bbox_cx - IMAGE_CENTER_X) / IMAGE_CENTER_X

        if abs(error) < self.center_ctrl.deadband:
            self._center_ticks += 1
            self._publish_vel(0.0, 0.0)
        else:
            self._center_ticks = 0
            ang_vel = self.center_ctrl.compute(error)
            # Positive error (bbox right) → turn right → negative angular.z
            self._last_ang_vel = -ang_vel
            self._publish_vel(0.0, -ang_vel)

        if self._center_ticks >= CENTER_CONFIRM_TICKS:
            self._publish_vel(0.0, 0.0)
            self.get_logger().info(
                f"Human centred (err={error:.3f}). "
                f"Pausing {PAUSE_DURATION_S:.0f} s."
            )
            self._last_ang_vel = 0.0
            self._pause_start = time.time()
            self.state = PAUSING

    # ── PAUSING — hold still, then resume wandering ───────────────────────────

    def _do_pause(self):
        self._publish_vel(0.0, 0.0)
        self.no_detection_count += 1

        if self.no_detection_count >= NO_DETECT_PAUSING:
            self.get_logger().info("Detection lost during pause. Resuming wander.")
            self._reset_to_wander()
            return

        if (
            self._pause_start is not None
            and time.time() - self._pause_start >= PAUSE_DURATION_S
        ):
            self.get_logger().info(
                f"Pause complete ({PAUSE_DURATION_S:.0f} s). Resuming wander."
            )
            self._reset_to_wander()

    # ── Goal pose estimation ──────────────────────────────────────────────────

    def _compute_goal_pose(self) -> PoseStamped | None:
        if self.camera_info is None or self.human_detection is None:
            return None

        depth = self._sample_depth()
        if depth is None or depth < 0.15:
            return None

        K = self.camera_info.k
        fx, fy = K[0], K[4]
        cx, cy = K[2], K[5]

        px = self.human_detection.origin_x + self.human_detection.width / 2.0
        py = self.human_detection.origin_y + self.human_detection.height / 2.0

        pt_cam = PointStamped()
        pt_cam.header.frame_id = CAMERA_FRAME
        pt_cam.header.stamp = self.get_clock().now().to_msg()
        pt_cam.point.x = (px - cx) * depth / fx
        pt_cam.point.y = (py - cy) * depth / fy
        pt_cam.point.z = depth

        try:
            pt_odom = cast(
                PointStamped,
                self.tf_buffer.transform(
                    pt_cam,
                    ODOM_FRAME,
                    timeout=rclpy.duration.Duration(nanoseconds=50_000_000),
                ),
            )
        except Exception as exc:
            self.get_logger().warn(f"TF camera→odom: {exc}", throttle_duration_sec=2.0)
            return None

        try:
            robot_tf = self.tf_buffer.lookup_transform(
                ODOM_FRAME, BASE_FRAME, rclpy.time.Time()
            )
        except Exception as exc:
            self.get_logger().warn(f"TF odom→base: {exc}", throttle_duration_sec=2.0)
            return None

        rx = robot_tf.transform.translation.x
        ry = robot_tf.transform.translation.y
        hx = pt_odom.point.x
        hy = pt_odom.point.y

        dx = hx - rx
        dy = hy - ry
        dist = math.hypot(dx, dy)
        if dist < 0.05:
            return None

        # Goal is TARGET_DISTANCE_M short of the human, facing toward them
        scale = max(0.0, (dist - TARGET_DISTANCE_M) / dist)
        goal_x = rx + dx * scale
        goal_y = ry + dy * scale
        yaw = math.atan2(dy, dx)

        pose = PoseStamped()
        pose.header.frame_id = ODOM_FRAME
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = goal_x
        pose.pose.position.y = goal_y
        pose.pose.position.z = 0.0
        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)
        return pose

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _publish_vel(self, linear: float, angular: float):
        msg = Twist()
        msg.linear.x = linear
        msg.angular.z = angular
        self.cmd_vel_pub.publish(msg)

    def _sample_depth(self) -> float | None:
        if self.depth_image is None or self.human_detection is None:
            return None
        cx = int(self.human_detection.origin_x + self.human_detection.width / 2.0)
        cy = int(self.human_detection.origin_y + self.human_detection.height / 2.0)
        h, w = self.depth_image.shape
        x0 = max(0, cx - DEPTH_ROI_HALF)
        x1 = min(w - 1, cx + DEPTH_ROI_HALF)
        y0 = max(0, cy - DEPTH_ROI_HALF)
        y1 = min(h - 1, cy + DEPTH_ROI_HALF)
        roi = self.depth_image[y0:y1, x0:x1]
        valid = roi[np.isfinite(roi) & (roi > 0.0)]
        return float(np.median(valid)) if valid.size > 0 else None

    def _reset_to_wander(self):
        self.human_detection = None
        self.no_detection_count = 0
        self._wander_goal_time = 0.0
        self.state = WANDERING

    # ── Nav2 goal management ──────────────────────────────────────────────────

    def _send_nav_goal(self, pose: PoseStamped):
        self._cancel_nav_goal()
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose
        future = self._nav_client.send_goal_async(goal_msg)
        future.add_done_callback(self._on_goal_accepted)

    def _on_goal_accepted(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn("Nav2 rejected goal.")
            return
        self._current_goal_handle = handle
        handle.get_result_async().add_done_callback(self._on_goal_result)

    def _on_goal_result(self, future):
        result = future.result()
        self._current_goal_handle = None

        if result.status == GoalStatus.STATUS_SUCCEEDED and self.state == APPROACHING:
            # Nav2 reached the goal — switch to centering to face the human
            depth = self._sample_depth()
            self.get_logger().info(
                f"Nav2 goal reached (depth={depth:.2f} m). Centering to face human."
                if depth
                else "Nav2 goal reached. Centering to face human."
            )
            self._publish_vel(0.0, 0.0)
            self.center_ctrl.reset()
            self._center_ticks = 0
            self._last_ang_vel = 0.0
            self.state = CENTERING

    def _cancel_nav_goal(self):
        if self._current_goal_handle is not None:
            self._current_goal_handle.cancel_goal_async()
            self._current_goal_handle = None

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def emergency_stop(self):
        self.timer.cancel()
        self._cancel_nav_goal()
        self._publish_vel(0.0, 0.0)
        self.get_logger().info("Emergency stop.")


def main():
    rclpy.init()
    node = BehaviorController()

    def on_key(key):
        try:
            if key.char.lower() == "s":
                node.emergency_stop()
        except AttributeError:
            pass

    keyboard.Listener(on_press=on_key).start()
    rclpy.spin(node)
    node.emergency_stop()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
