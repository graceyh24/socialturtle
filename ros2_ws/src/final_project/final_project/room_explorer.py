"""Select coverage viewpoints and run one Nav2 goal at a time."""

from concurrent.futures import ThreadPoolExecutor
import json
import math

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.time import Time
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from tf2_ros import TransformException

from .coverage_perception import map_qos
from .room_coverage import RoomGrid, UNSEEN, angle_error, yaw_of


class RoomExplorer:
    def __init__(self, node, publish_velocity):
        self.node = node
        self.publish_velocity = publish_velocity
        self.view_range = node.declare_parameter("explore_view_range", 3.0).value
        self.fov = math.radians(node.declare_parameter("explore_fov_degrees", 60.0).value)
        self.base_frame = node.declare_parameter("explore_base_frame", "base_footprint").value
        self.clearance = node.declare_parameter("explore_clearance", 0.32).value
        if not math.isfinite(self.clearance) or self.clearance <= 0:
            raise ValueError("explore_clearance must be positive")
        self.active = False
        self.selector = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viewpoint")
        self.selection = None
        self.snapshot = None
        self.map_key = None
        self.terminal_data = None
        self.attempted = set()
        self.aborted_once = set()
        self.viewpoint = None
        self.goal_number = 0
        self.minimum_travel = 0.0
        self.one_viewpoint = False
        self.handle = None
        self.pending = False
        self.cancel_requested = False
        self.cancel_reason = None
        self.failures = 0
        self.after_frame = 0
        self.last_velocity = 0
        self.last_status = None
        self.navigator = ActionClient(node, NavigateToPose, "/navigate_to_pose")
        self.spinner = ActionClient(node, Spin, "/spin")
        node.create_subscription(OccupancyGrid, "/see/search_grid", self._on_grid, map_qos())
        node.create_subscription(Twist, "/explore/cmd_vel", self._on_velocity, 1)
        self.status_pub = node.create_publisher(String, "/think/explore_status", map_qos())
        self._status("idle")

    def _now(self):
        return self.node.get_clock().now().nanoseconds

    def _status(self, status, **details):
        report = {"status": status, **details}
        if report != self.last_status:
            self.last_status = report
            self.status_pub.publish(String(data=json.dumps(report)))
            self.node.get_logger().info(f"Room exploration: {report}")

    def _on_grid(self, msg):
        key = msg.header.frame_id, msg.info
        if key != self.map_key or Time.from_msg(msg.header.stamp).nanoseconds == 0:
            if self.map_key is not None:
                self.stop("map_changed")
            self.map_key = key
            self.attempted.clear()
            self.aborted_once.clear()
            self.terminal_data = None
        self.snapshot = msg

    def _on_velocity(self, msg):
        if self.active and self.handle is not None and not self.cancel_requested:
            self.last_velocity = self._now()
            self.publish_velocity(msg.linear.x, msg.angular.z)

    def request(self, manual=False, minimum_travel=0.0, one_viewpoint=False):
        if self.active or self.pending:
            return
        if manual:
            self.attempted.clear()
            self.aborted_once.clear()
            self.terminal_data = None
        if self.snapshot is not None and self.snapshot.data == self.terminal_data:
            return
        self.active = True
        self.failures = 0
        self.minimum_travel = minimum_travel
        self.one_viewpoint = one_viewpoint
        self._status("waiting_for_coverage")

    def stop(self, reason="interrupted"):
        was_active = self.active
        self.active = False
        if self.selection is not None:
            self.selection.cancel()
            self.selection = None
        if was_active:
            self.publish_velocity(0.0, 0.0)
        if self.pending and not self.cancel_requested:
            self.cancel_requested = True
            self.cancel_reason = reason
            self._status("cancel_requested", goal=self.goal_number, reason=reason)
            if self.handle is not None:
                self.handle.cancel_goal_async()
        elif was_active and not self.pending:
            self._status(reason)

    def _finish_search(self, status, **details):
        self.active = False
        self.terminal_data = self.snapshot.data
        self.publish_velocity(0.0, 0.0)
        self._status(status, **details)

    def step(self):
        now = self._now()
        if self.pending:
            if now - self.last_velocity > 500_000_000:
                self.publish_velocity(0.0, 0.0)
            if self.active and now >= self.deadline:
                self.stop("navigation_timeout")
            return

        self.publish_velocity(0.0, 0.0)
        msg = self.snapshot
        stamp = Time.from_msg(msg.header.stamp).nanoseconds if msg is not None else 0
        if stamp <= self.after_frame or not 0 <= now - stamp <= 2_000_000_000:
            return
        if self.selection is not None and not self.selection.done():
            return
        try:
            robot = self.node.tf_buffer.lookup_transform(
                msg.header.frame_id, self.base_frame, Time()
            ).transform
        except TransformException:
            self._status("waiting_for_localization")
            return
        try:
            grid = RoomGrid.from_message(msg, self.view_range, self.fov)
        except (ValueError, OverflowError) as exc:
            self._finish_search("invalid_coverage", reason=str(exc))
            return
        start = grid.cell_at(robot.translation.x, robot.translation.y)
        room = grid.room_at(start)
        if room is None:
            self._status("waiting_for_localization")
            return
        remaining = int((room & (grid.cells == UNSEEN)).sum())
        if remaining == 0:
            self._finish_search("complete", unsearched_cells=0)
            return
        if not self.navigator.server_is_ready() or not self.spinner.server_is_ready():
            self._status("waiting_for_navigation")
            return
        if self.selection is None:
            self._status("selecting_viewpoint")
            self.selection_data = msg.data
            self.selection_start = start
            self.selection = self.selector.submit(
                grid.select_viewpoint, start, yaw_of(robot.rotation), self.clearance,
                frozenset(self.attempted), self.minimum_travel,
            )
            return

        selection, self.selection = self.selection, None
        if start != self.selection_start:
            return
        try:
            viewpoint = selection.result()
        except Exception as exc:
            self._finish_search("selection_failed", reason=str(exc))
            return
        if viewpoint is None:
            if msg.data == self.selection_data:
                self._finish_search("no_safe_viewpoint", unsearched_cells=remaining)
            return
        if msg.data != self.selection_data and not grid.view_gain(viewpoint):
            return

        self._send_goal(msg.header.frame_id, grid, viewpoint, robot)

    def _send_goal(self, frame_id, grid, viewpoint, robot):
        if (viewpoint.row, viewpoint.col) == self.selection_start:
            # A pure look-around uses the collision-checked rotation action.
            client = self.spinner
            goal = Spin.Goal()
            goal.target_yaw = float(angle_error(viewpoint.yaw - yaw_of(robot.rotation)))
            goal.time_allowance.sec = 10
            motion = "spin"
        else:
            client = self.navigator
            goal = NavigateToPose.Goal()
            goal.pose.header.frame_id = frame_id
            goal.pose.header.stamp = self.node.get_clock().now().to_msg()
            goal.pose.pose.position.x, goal.pose.pose.position.y = grid.center(
                viewpoint.row, viewpoint.col
            )
            goal.pose.pose.orientation.z = math.sin(viewpoint.yaw / 2)
            goal.pose.pose.orientation.w = math.cos(viewpoint.yaw / 2)
            motion = "navigate_to_pose"
        self.viewpoint = viewpoint
        self.goal_number += 1
        self.pending = True
        self.cancel_requested = False
        self.cancel_reason = None
        self.deadline = self._now() + 90_000_000_000
        self._status(
            "goal_sent", goal=self.goal_number, action=motion,
            expected_new_cells=viewpoint.gain,
        )
        try:
            client.send_goal_async(goal).add_done_callback(self._on_goal_response)
        except Exception as exc:
            self._finish_goal("goal_error", reason=str(exc))

    def _on_goal_response(self, future):
        try:
            handle = future.result()
        except Exception as exc:
            self._finish_goal("goal_error", reason=str(exc))
            return
        if not handle.accepted:
            self._finish_goal("goal_rejected")
            return
        self.handle = handle
        if self.cancel_requested:
            handle.cancel_goal_async()
        else:
            self._status("navigating", goal=self.goal_number)
        handle.get_result_async().add_done_callback(self._on_result)

    def _on_result(self, future):
        try:
            status = future.result().status
        except Exception as exc:
            self._finish_goal("goal_error", reason=str(exc))
            return
        outcome = {
            GoalStatus.STATUS_SUCCEEDED: "goal_succeeded",
            GoalStatus.STATUS_CANCELED: "goal_canceled",
            GoalStatus.STATUS_ABORTED: "goal_aborted",
        }.get(status, "goal_failed")
        self._finish_goal(outcome, nav2_status=status)

    def _finish_goal(self, status, **details):
        self.pending = False
        self.handle = None
        self.publish_velocity(0.0, 0.0)
        if self.cancel_reason:
            details["interrupted_by"] = self.cancel_reason
        self._status(status, goal=self.goal_number, **details)
        if not self.active:
            return
        if status == "goal_succeeded":
            self.minimum_travel = 0.0
        self.after_frame = self._now()
        key = self.viewpoint.key
        if status == "goal_aborted" and key not in self.aborted_once:
            self.aborted_once.add(key)
        else:
            self.attempted.add(key)
        if status == "goal_succeeded" and self.one_viewpoint:
            self.active = False
            return
        self.failures = 0 if status == "goal_succeeded" else self.failures + 1
        if self.failures >= 3:
            self._finish_search("navigation_failed", reason=status)

    def close(self):
        if self.node.context.ok():
            self.stop("shutdown")
        self.selector.shutdown(wait=False, cancel_futures=True)
        self.navigator.destroy()
        self.spinner.destroy()
