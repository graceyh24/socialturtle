"""Record map coverage from timestamped camera images."""

from collections import deque
import json

from builtin_interfaces.msg import Time as TimeMsg
from nav_msgs.msg import OccupancyGrid
import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import TransformException

from .room_coverage import SEARCHED, UNSEEN, RoomGrid, yaw_of


COVERAGE_INTERVAL_NS = 500_000_000
FRAME_TF_WAIT_NS = 750_000_000


def map_qos():
    return QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class CoveragePerception:
    def __init__(self, node, view_range, fov, base_frame, camera_frame):
        self.node = node
        self.view_range = view_range
        self.fov = fov
        self.base_frame = base_frame
        self.camera_frame = camera_frame
        self.grid = None
        self.map = None
        self.raw_cells = None
        self.last_frame_ns = None
        self.pending_frames = deque(maxlen=8)
        self.summary = None
        self.grid_pub = node.create_publisher(OccupancyGrid, "/see/search_grid", map_qos())
        self.summary_pub = node.create_publisher(String, "/see/room_coverage", map_qos())
        node.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos())
        node.create_timer(0.1, self._record_pending_frames)
        self._publish_summary({"status": "waiting_for_map"})

    def _publish_summary(self, summary):
        if summary != self.summary:
            self.summary = summary
            self.summary_pub.publish(String(data=json.dumps(summary)))

    def _on_map(self, msg):
        if (self.map is not None and self.map.header.frame_id == msg.header.frame_id
                and self.map.info == msg.info and self.raw_cells == msg.data):
            return
        self.map, self.raw_cells = msg, msg.data
        self.last_frame_ns = None
        self.pending_frames.clear()
        self.grid = None
        try:
            if not msg.header.frame_id:
                raise ValueError("Map frame is empty")
            grid = RoomGrid.from_message(msg, self.view_range, self.fov, static_map=True)
        except (ValueError, OverflowError) as exc:
            self.node.get_logger().error(f"Cannot use the occupancy map: {exc}")
            self._publish_grid(TimeMsg(), np.array([], dtype=np.int8))
            self._publish_summary({"status": "invalid_map"})
            return
        self.grid = grid
        # Invalidate any latched coverage from the previous map immediately.
        self._publish_grid(TimeMsg(), grid.cells)
        self._publish_summary({"status": "waiting_for_localized_camera"})

    def restart_search(self):
        if self.grid is None:
            return
        self.grid.cells[self.grid.cells == SEARCHED] = UNSEEN
        self.last_frame_ns = None
        self.pending_frames.clear()
        self._publish_grid(TimeMsg(), self.grid.cells)
        self._publish_summary({"status": "waiting_for_localized_camera"})

    def _publish_grid(self, stamp, cells):
        msg = OccupancyGrid()
        msg.header.frame_id = self.map.header.frame_id
        msg.header.stamp = stamp
        msg.info = self.map.info
        msg.data = cells.ravel().tolist()
        self.grid_pub.publish(msg)

    def observe(self, stamp):
        if self.grid is None:
            return
        frame_time = Time.from_msg(stamp)
        frame_ns = frame_time.nanoseconds
        if frame_ns == 0 or (
            self.last_frame_ns is not None and frame_ns - self.last_frame_ns < COVERAGE_INTERVAL_NS
        ):
            return
        self.pending_frames.append(stamp)

    def _record_pending_frames(self):
        now = self.node.get_clock().now().nanoseconds
        for _ in range(len(self.pending_frames)):
            stamp = self.pending_frames.popleft()
            frame_time = Time.from_msg(stamp)
            frame_ns = frame_time.nanoseconds
            if not -FRAME_TF_WAIT_NS <= now - frame_ns <= FRAME_TF_WAIT_NS:
                continue
            if self.last_frame_ns is not None and frame_ns - self.last_frame_ns < COVERAGE_INTERVAL_NS:
                continue
            if not self._record_frame(stamp, frame_time):
                self.pending_frames.append(stamp)

    def _record_frame(self, stamp, frame_time):
        try:
            base = self.node.tf_buffer.lookup_transform(
                self.map.header.frame_id, self.base_frame, frame_time
            ).transform
            camera = self.node.tf_buffer.lookup_transform(
                self.map.header.frame_id, self.camera_frame, frame_time
            ).transform
        except TransformException:
            return False
        base_cell = self.grid.cell_at(base.translation.x, base.translation.y)
        camera_cell = self.grid.cell_at(camera.translation.x, camera.translation.y)
        room = self.grid.room_at(base_cell)
        if room is None or camera_cell is None or not room[camera_cell]:
            return True
        self.grid.observe(camera_cell, yaw_of(camera.rotation))
        self.last_frame_ns = frame_time.nanoseconds
        total = int(np.count_nonzero(room))
        searched = int(np.count_nonzero(room & (self.grid.cells == SEARCHED)))
        self._publish_summary({
            "status": "ready",
            "searched_cells": searched,
            "unsearched_cells": total - searched,
            "searched_percent": round(100 * searched / total, 1),
        })
        self._publish_grid(stamp, self.grid.cells)
        return True

    def current_summary(self):
        if self.last_frame_ns is None:
            return None
        age = self.node.get_clock().now().nanoseconds - self.last_frame_ns
        if 0 <= age <= 2_000_000_000:
            return self.summary
        return None
