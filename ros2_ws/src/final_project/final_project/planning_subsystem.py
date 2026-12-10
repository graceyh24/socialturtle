import json
from tf2_ros import Buffer, TransformListener, TransformException  # type: ignore[attr-defined]
import rclpy
from rclpy.node import Node
from enum import Enum
from std_msgs.msg import Bool, UInt8, String, Int16, Float32
from geometry_msgs.msg import PoseStamped, Twist, Quaternion
import math
from rclpy.time import Time
from tf_transformations import quaternion_from_euler

from enum import Enum


class State(Enum):
    IDLE = 0
    FOLLOWING = 1


class PlannerNode(Node):
    """High-level finite-state planner.
    Consumes perception topics and emits goal/command topics for the controller.
    """

    def __init__(self):
        super().__init__("planner_subsystem")
        # # ───── parameters ────────────────────────────────────────────
        self.declare_parameter("home_yaw_offset", math.pi)
        _home_offset_param = self.get_parameter("home_yaw_offset").value
        self.home_offset: float = (
            float(_home_offset_param) if _home_offset_param is not None else math.pi
        )

        # Internal state
        self.state = State.IDLE
        self._manual_stop = False
        self.target_detected = False
        self.last_target_seen = self.get_clock().now().seconds_nanoseconds()[0]
        self.last_nav_time = 0.0
        self.last_target_pose = None  # (range, bearing)

        # Perception inputs
        self.create_subscription(Bool, "/see/target_in_frame", self._target_flag_cb, 10)
        self.create_subscription(
            PoseStamped, "/see/person_location", self._target_pose_cb, 10
        )
        self.create_subscription(
            Float32, "/see/target_distance", self._target_distance_cb, 10
        )
        self.create_subscription(
            Float32, "/see/target_heading", self._target_heading_cb, 10
        )
        self.create_subscription(
            String, "/see/vlm_action", self._vlm_action_cb, 10
        )

        # CLI inputs
        self.create_subscription(String, "/think/ctrl_cmd", self._cli_cb, 10)

        # TF helper
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.dock_pose_stamped = None
        self.create_timer(1.0, self._capture_home_pose)

        # Planner outputs consumed by CLI
        self.state_pub = self.create_publisher(UInt8, "/think/planner_state", 10)

        self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.create_timer(0.1, self._fsm_step)

        self.target_pose = None
        self.target_distance = 0.0
        self.target_heading = 0.0

        # ─── in __init__ ───────────────────────────────────────────────────
        self.search_rot_speed = 1  # [rad s-1]  spin while searching
        self._last_seen_bearing = 0.0  # updated every frame the target is visible

        # Grace period before declaring the target truly lost and starting
        # to spin-search. Without this, a single missed frame (motion blur,
        # brief occlusion, momentary detection dropout) immediately
        # triggers spinning — which then makes re-detection harder since
        # the person sweeps out of the camera's FOV faster than new
        # detections arrive, becoming a self-reinforcing "eternally spins"
        # loop.
        self.lost_grace_period = (
            0.5  # [s] hold position this long before spin-searching
        )
        self._last_seen_time = self.get_clock().now()

        self.dead_ang = math.radians(3)  # ignore ±3°
        self.smooth_fac = 0.2  # 0–1  (low-pass on ω)
        self._prev_w = 0.0  # remember last command
        self.declare_parameter("approach_follow_distance",2)
        self.declare_parameter("inspect_follow_distance", 4)
        self.approach_follow_distance = float(
            self.get_parameter("approach_follow_distance").value
        )
        self.inspect_follow_distance = float(
            self.get_parameter("inspect_follow_distance").value
        )
        if (
            not math.isfinite(self.approach_follow_distance)
            or not math.isfinite(self.inspect_follow_distance)
            or self.approach_follow_distance <= 0.0
            or self.inspect_follow_distance <= self.approach_follow_distance
        ):
            raise ValueError(
                "inspect_follow_distance must be greater than "
                "approach_follow_distance, and both must be positive"
            )
        self.follow_thresh = self.approach_follow_distance
        self.kp_lin = 0.5  # [-]  proportional gain for range      (tuned)
        self.kp_ang = 0.7  # [-]  proportional gain for bearing    (tuned)
        self.max_lin_vel = 0.55  # [m/s] absolute speed limits
        self.max_ang_vel = 1.90  # [rad/s]

        self.get_logger().info("Planner subsystem started")

        self._last_cmd = None

    def _publish_cmd_vel(self, v: float, w: float):
        msg = Twist()
        msg.linear.x = max(-self.max_lin_vel, min(self.max_lin_vel, v))
        msg.angular.z = max(-self.max_ang_vel, min(self.max_ang_vel, w))
        self.cmd_vel_pub.publish(msg)
        self._last_cmd = (msg.linear.x, msg.angular.z)

    # --------------------------------------------------------------------- CLI
    def _cli_cb(self, msg: String):
        if msg.data == "stop":
            self.get_logger().info("Stop command received           State = Idle")
            self._manual_stop = True
            self.state = State.IDLE

        elif msg.data == "follow":
            self.get_logger().info("Follow command received         State = Following")
            self._manual_stop = False
            self.follow_thresh = self.approach_follow_distance
            self.state = State.FOLLOWING

    def _vlm_action_cb(self, msg: String):
        try:
            decision = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().error("Ignoring malformed VLM action JSON; stopping")
            self.state = State.IDLE
            self._prev_w = 0.0
            self._publish_cmd_vel(0.0, 0.0)
            return

        if not isinstance(decision, dict) or not isinstance(
            decision.get("action"), str
        ):
            self.get_logger().error("Ignoring malformed VLM action; stopping")
            self.state = State.IDLE
            self._prev_w = 0.0
            self._publish_cmd_vel(0.0, 0.0)
            return

        action = decision["action"]
        args = decision.get("args")
        if not isinstance(args, dict):
            self.get_logger().error("VLM action has no args object; stopping")
            self.state = State.IDLE
            self._prev_w = 0.0
            self._publish_cmd_vel(0.0, 0.0)
            return

        if action == "STOP":
            self.state = State.IDLE
            self._prev_w = 0.0
            self._publish_cmd_vel(0.0, 0.0)
            return

        if action not in ("APPROACH", "INSPECT"):
            self.get_logger().warning(
                f"Ignoring unsupported VLM action {action}; stopping"
            )
            self.state = State.IDLE
            self._prev_w = 0.0
            self._publish_cmd_vel(0.0, 0.0)
            return
        if type(args.get("id")) is not int:
            self.get_logger().error("VLM approach/inspect action has no integer id")
            self.state = State.IDLE
            self._prev_w = 0.0
            self._publish_cmd_vel(0.0, 0.0)
            return
        if self._manual_stop:
            return

        if action == "APPROACH":
            self.follow_thresh = self.approach_follow_distance
        else:
            self.follow_thresh = self.inspect_follow_distance
        self._prev_w = 0.0
        self.state = State.FOLLOWING

    # --------------------------------------------------------------------- FSM
    def _fsm_step(self):
        # # ---------------------------------------------------- P-Controller for Following
        if self.state == State.FOLLOWING:
            # ---------------------------------- if the target is *not* in view
            if not self.target_detected:
                time_since_seen = (
                    self.get_clock().now() - self._last_seen_time
                ).nanoseconds / 1e9

                if time_since_seen < self.lost_grace_period:
                    # Briefly out of frame — hold position rather than
                    # immediately spinning. A single missed frame (motion
                    # blur, brief occlusion) shouldn't trigger a search;
                    # spinning too early is what turns a momentary miss
                    # into a genuine loss, since the person then sweeps
                    # out of the FOV faster than new detections arrive.
                    self._publish_cmd_vel(0.0, 0.0)
                    return

                # choose spin direction from the last bearing sign (+left, –right)
                spin_dir = 1.0 if self._last_seen_bearing >= 0 else -1.0
                self._publish_cmd_vel(
                    0.0, spin_dir * self.search_rot_speed  # no forward motion
                )
                return  # skip normal P-control

            # ---------------------------------- normal P control (target visible)
            # remember where we see them *now* for future spins
            self._last_seen_bearing = self.target_heading

            range_error = self.target_distance - self.follow_thresh
            ang_error = self.target_heading

            v_raw = self.kp_lin * range_error
            w_raw = self.kp_ang * ang_error

            if abs(ang_error) < self.dead_ang:
                w_raw = 0.0

            v_raw *= max(0.0, math.cos(ang_error))

            w = self.smooth_fac * w_raw + (1 - self.smooth_fac) * self._prev_w
            self._prev_w = w

            v = max(0.0, v_raw)
            self.get_logger().info(
                f"Target angle {self.target_heading}, pubbing v ={v}:.2f, w={w}:.2f"
            )
            self._publish_cmd_vel(v, w)
        else:
            # IDLE (or any other non-FOLLOWING state): explicitly command
            # zero velocity every tick. Gazebo's diff_drive plugin has no
            # built-in command timeout — it keeps executing whatever Twist
            # it last received indefinitely. Without this, switching to
            # Idle mid-spin (e.g. while searching for a lost target) would
            # never actually stop the robot.
            self._publish_cmd_vel(0.0, 0.0)

        self.state_pub.publish(UInt8(data=self.state.value))

    # May be used to navigate near the dock home; currently unused
    # ───────────── TF home pose ─────────────
    def _capture_home_pose(self):
        if self.dock_pose_stamped is not None:
            return
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", Time())
            yaw = math.atan2(
                2
                * (
                    tf.transform.rotation.w * tf.transform.rotation.z
                    + tf.transform.rotation.x * tf.transform.rotation.y
                ),
                1 - 2 * (tf.transform.rotation.y**2 + tf.transform.rotation.z**2),
            )
            opp = (yaw + self.home_offset) % (2 * math.pi) - math.pi
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = tf.transform.translation.x
            pose.pose.position.y = tf.transform.translation.y
            q = quaternion_from_euler(0, 0, opp)
            (
                pose.pose.orientation.x,
                pose.pose.orientation.y,
                pose.pose.orientation.z,
                pose.pose.orientation.w,
            ) = q
            self.dock_pose_stamped = pose
            self.get_logger().info("Captured dock pose")
        except TransformException:
            pass

    # --------------------------------------------------------------------- perception callbacks
    def _target_flag_cb(self, msg: Bool):
        self.target_detected = msg.data
        if msg.data:
            self.last_target_seen = self.get_clock().now().seconds_nanoseconds()[0]
            self._last_seen_time = self.get_clock().now()

    def _target_pose_cb(self, msg: PoseStamped):
        self.target_pose = msg

    def _target_distance_cb(self, msg: Float32):
        self.target_distance = msg.data

    def _target_heading_cb(self, msg: Float32):
        self.target_heading = msg.data


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
