import json
from tf2_ros import Buffer, TransformListener, TransformException  # type: ignore[attr-defined]
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from enum import Enum
from std_msgs.msg import Bool, UInt8, Int64, String, Float32
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
import math
from rclpy.time import Time
from tf_transformations import quaternion_from_euler

from .inspection import inspection_speed, scan_clearances, valid_inspection_distance


class State(Enum):
    IDLE = 0
    FOLLOWING = 1
    EXPLORING = 2
    INSPECTING = 3
    APPROACHING = 4
    SETTLING = 5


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
        self._awaiting_clarification = False
        self._retreat_for_framing = False
        self._inspection_blocked_since = None
        self._motion_id = None
        self._motion_started = None
        self._settle_result = None
        self._odom_received = None
        self._stopped_since = None
        self._decision_ready_since = 0
        self._scan = None
        self._scan_time = None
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

        self.create_subscription(LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self._odometry_cb, qos_profile_sensor_data)

        # CLI inputs
        self.create_subscription(String, "/think/ctrl_cmd", self._cli_cb, 10)

        # TF helper
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.dock_pose_stamped = None
        self.create_timer(1.0, self._capture_home_pose)

        # Planner outputs consumed by CLI
        self.state_pub = self.create_publisher(UInt8, "/think/planner_state", 10)
        self.decision_ready_pub = self.create_publisher(Int64, "/think/decision_ready_since", 1)
        self.motion_result_pub = self.create_publisher(String, "/think/motion_result", 10)

        self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.explorer = None
        if self.declare_parameter("explore_enabled", False).value:
            from .room_explorer import RoomExplorer

            self.explorer = RoomExplorer(self, self._publish_cmd_vel)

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
        self.declare_parameter("approach_follow_distance", 2)
        self.approach_follow_distance = float(
            self.get_parameter("approach_follow_distance").value
        )
        if not math.isfinite(self.approach_follow_distance) or self.approach_follow_distance <= 0:
            raise ValueError("approach_follow_distance must be positive")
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

    def _stop_motion(self):
        if self.explorer is not None:
            self.explorer.stop()
        self.state = State.IDLE
        self._inspection_blocked_since = None
        self._settle_result = None
        self._stopped_since = None
        self._decision_ready_since = 0
        self._prev_w = 0.0
        self._publish_cmd_vel(0.0, 0.0)
        self._report_motion("canceled", "Motion canceled")

    def _report_motion(self, status, reason):
        if self._motion_id is not None:
            self.motion_result_pub.publish(String(data=json.dumps({
                "motion_id": self._motion_id, "status": status, "reason": reason,
            })))
        self._motion_id = None

    def _begin_settle(self, status="done", reason=""):
        self._publish_cmd_vel(0.0, 0.0)
        self._stopped_since = None
        self._settle_result = status, reason
        self.state = State.SETTLING

    def _request_exploration(self, manual=False, minimum_travel=0.0):
        if self.explorer is None or self._manual_stop or self.explorer.active:
            return
        self.explorer.request(
            manual=manual, minimum_travel=minimum_travel, one_viewpoint=not manual,
        )
        if self.explorer.active:
            self.state = State.EXPLORING
            self._prev_w = 0.0
            self._publish_cmd_vel(0.0, 0.0)

    # --------------------------------------------------------------------- CLI
    def _cli_cb(self, msg: String):
        if msg.data == "stop":
            self._manual_stop = True
            self._awaiting_clarification = False
            self._stop_motion()
        elif self._awaiting_clarification:
            return
        elif msg.data == "follow":
            self._stop_motion()
            self._manual_stop = False
            self.follow_thresh = self.approach_follow_distance
            self.state = State.FOLLOWING
        elif msg.data == "explore":
            self._stop_motion()
            self._manual_stop = False
            self._request_exploration(manual=True)

    def _vlm_action_cb(self, msg: String):
        try:
            decision = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().error("Ignoring malformed VLM action JSON")
            self._stop_motion()
            return

        if not isinstance(decision, dict) or not isinstance(decision.get("action"), str):
            self.get_logger().error("Ignoring malformed VLM action")
            self._stop_motion()
            return

        action = decision["action"]
        args = decision.get("args")
        if not isinstance(args, dict):
            self.get_logger().error("VLM action has no args object")
            self._stop_motion()
            return

        if action == "STOP":
            self._awaiting_clarification = False
            self._stop_motion()
            return
        if self._manual_stop or self.state is not State.IDLE:
            return
        if action == "ASK_CLARIFICATION":
            self._stop_motion()
            self._awaiting_clarification = True
            return
        motion_id = decision.get("motion_id")
        if action == "EXPLORE_ROOM":
            if args not in (
                {}, {"id": None, "question": None},
                {"id": None, "question": None, "inspection_distance_m": None},
            ):
                self.get_logger().error("EXPLORE_ROOM takes no arguments")
                self._stop_motion()
                return
            self._awaiting_clarification = False
            self._motion_id = motion_id
            self._request_exploration()
            if self.state is not State.EXPLORING:
                status = (self.explorer.last_status or {}).get("status") if self.explorer else None
                if status in ("complete", "no_safe_viewpoint"):
                    self._begin_settle()
                else:
                    self._begin_settle("failed", "No mapped exploration goal could be started")
            return
        if action not in ("APPROACH", "INSPECT") or type(args.get("id")) is not int:
            self.get_logger().warning(f"Ignoring invalid VLM action {action}")
            self._stop_motion()
            return
        distance = args.get("inspection_distance_m")
        if action == "INSPECT" and not valid_inspection_distance(distance):
            self.get_logger().warning("Ignoring INSPECT with an invalid standoff")
            self._stop_motion()
            return
        self._awaiting_clarification = False
        self._motion_id = motion_id
        self._motion_started = self.get_clock().now()
        self.target_detected = False
        self.target_distance = self.target_heading = float("nan")
        self._prev_w = 0.0
        if action == "INSPECT":
            self._inspection_blocked_since = None
            self._retreat_for_framing = args.get("retreat_for_framing") is True
            self.follow_thresh = float(distance)
            self.state = State.INSPECTING
        else:
            self.follow_thresh = self.approach_follow_distance
            self.state = State.APPROACHING

    def _scan_cb(self, msg: LaserScan):
        self._scan = msg
        self._scan_time = self.get_clock().now()

    def _odometry_cb(self, msg: Odometry):
        now = self.get_clock().now()
        twist = msg.twist.twist
        if (self._odom_received is None
                or not 0 <= (now - self._odom_received).nanoseconds <= 500_000_000):
            self._stopped_since = None
        self._odom_received = now
        if math.hypot(twist.linear.x, twist.linear.y) <= 0.02 and abs(twist.angular.z) <= 0.05:
            if self._stopped_since is None:
                self._stopped_since = now
        else:
            self._stopped_since = None

    def _at_rest(self, now):
        return (
            self._stopped_since is not None
            and 0 <= (now - self._odom_received).nanoseconds <= 500_000_000
            and (now - self._stopped_since).nanoseconds >= 250_000_000
            and (self.explorer is None or not self.explorer.pending)
        )

    def _target_is_fresh(self, now):
        return (
            self.target_detected and math.isfinite(self.target_heading)
            and 0 <= (now - self._last_seen_time).nanoseconds <= 1_000_000_000
        )

    def _scan_clearance(self, now):
        if self._scan_time is None or not 0 <= (now - self._scan_time).nanoseconds <= 500_000_000:
            return None
        try:
            rotation = self.tf_buffer.lookup_transform(
                "base_link", self._scan.header.frame_id, Time()
            ).transform.rotation
        except TransformException:
            return None
        laser_yaw = math.atan2(
            2 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1 - 2 * (rotation.y ** 2 + rotation.z ** 2),
        )
        return scan_clearances(self._scan, laser_yaw)

    def _inspection_step(self, now):
        if (now - self._motion_started).nanoseconds >= 30_000_000_000:
            self._begin_settle("failed", "Inspection timed out before reaching the requested view")
            return
        clearance = self._scan_clearance(now)
        if not self._target_is_fresh(now) or clearance is None:
            self._inspection_blocked_since = None
            self._publish_cmd_vel(0.0, 0.0)
            return
        front_clear, rear_clear = clearance
        reason = None
        if not math.isfinite(self.target_distance) or self.target_distance <= 0:
            reason = "target range unavailable"
        elif abs(self.target_distance - self.follow_thresh) <= 0.1 or (
            self._retreat_for_framing and self.target_distance >= self.follow_thresh
        ):
            self._begin_settle()
            return
        elif self.target_distance < self.follow_thresh - 0.1 and not rear_clear:
            reason = "rear LiDAR clearance is insufficient"
        elif self.target_distance > self.follow_thresh + 0.1 and not front_clear:
            reason = "front LiDAR clearance is insufficient"

        if reason is not None:
            self._publish_cmd_vel(0.0, 0.0)
            if self._inspection_blocked_since is None:
                self._inspection_blocked_since = now
            elif (now - self._inspection_blocked_since).nanoseconds >= 2_000_000_000:
                self.get_logger().warn(f"Inspection blocked: {reason}.", throttle_duration_sec=5.0)
                self._request_exploration(minimum_travel=0.35)
                if self.state == State.EXPLORING:
                    self.get_logger().info("Trying another mapped viewpoint for inspection.")
                else:
                    self._begin_settle("failed", f"Inspection blocked: {reason}")
            return

        self._inspection_blocked_since = None
        v = inspection_speed(
            self.target_distance, self.follow_thresh, self.target_heading,
            self.kp_lin, front_clear, rear_clear,
        )
        w = self.kp_ang * self.target_heading if abs(self.target_heading) > self.dead_ang else 0.0
        self._publish_cmd_vel(v, w)

    def _approach_step(self, now):
        if (now - self._motion_started).nanoseconds >= 30_000_000_000:
            self._begin_settle("failed", "Approach timed out before reaching the person")
            return
        if (not self._target_is_fresh(now) or not math.isfinite(self.target_distance)
                or self.target_distance <= 0):
            self._publish_cmd_vel(0.0, 0.0)
            return
        error = self.target_distance - self.follow_thresh
        heading = self.target_heading
        if error <= 0.1:
            self._begin_settle("arrived")
            return
        clearance = self._scan_clearance(now)
        if clearance is None:
            self._publish_cmd_vel(0.0, 0.0)
            return
        front_clear, _ = clearance
        forward = self.kp_lin * error * math.cos(heading)
        v = forward if front_clear and abs(heading) <= math.radians(20) else 0.0
        w = self.kp_ang * heading if abs(heading) > self.dead_ang else 0.0
        self._publish_cmd_vel(v, w)

    # --------------------------------------------------------------------- FSM
    def _fsm_step(self):
        now = self.get_clock().now()
        self._advance_motion(now)
        if (self.state is State.IDLE and not self._manual_stop
                and not self._awaiting_clarification and self._at_rest(now)):
            self._decision_ready_since = self._decision_ready_since or now.nanoseconds
        else:
            self._decision_ready_since = 0
        self.decision_ready_pub.publish(Int64(data=self._decision_ready_since))
        self.state_pub.publish(UInt8(data=self.state.value))

    def _advance_motion(self, now):
        if self.state == State.INSPECTING:
            self._inspection_step(now)
            return
        if self.state == State.APPROACHING:
            self._approach_step(now)
            return
        if self.state == State.SETTLING:
            self._publish_cmd_vel(0.0, 0.0)
            if self._at_rest(now):
                self._report_motion(*self._settle_result)
                self._settle_result = None
                self.state = State.IDLE
            return
        if self.state == State.EXPLORING:
            if self.explorer.active:
                self.explorer.step()
            if not self.explorer.active:
                status = (self.explorer.last_status or {}).get("status")
                if self._motion_id is None:
                    self._begin_settle()
                elif status in ("goal_succeeded", "complete", "no_safe_viewpoint"):
                    self._begin_settle()
                else:
                    self._begin_settle("failed", f"Could not reach a safe viewpoint ({status})")
            return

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
            if not math.isfinite(self.target_distance) or not math.isfinite(self.target_heading):
                self._publish_cmd_vel(0.0, 0.0)
                return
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

    def destroy_node(self):
        if self.explorer is not None:
            self.explorer.close()
        return super().destroy_node()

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
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
