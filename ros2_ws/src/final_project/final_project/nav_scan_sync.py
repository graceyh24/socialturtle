"""Hand simulated scans to Nav2 once their timestamped transforms are available."""

from collections import deque

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


# Humble's costmap laser filter also needs TF 50 ms beyond the scan stamp.
COSTMAP_TF_TOLERANCE = Duration(seconds=0.05)
MAX_SCAN_AGE_NS = 350_000_000


class NavigationScanSync(Node):
    def __init__(self):
        super().__init__("nav_scan_sync")
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.routes = {
            frame: (deque(maxlen=8), self.create_publisher(
                LaserScan, topic, qos_profile_sensor_data
            ))
            for frame, topic in (
                ("odom", "/navigation/odom_scan"),
                ("map", "/navigation/map_scan"),
            )
        }
        self.create_subscription(LaserScan, "/scan", self._on_scan, qos_profile_sensor_data)
        self.create_timer(0.02, self._flush)

    def _on_scan(self, scan):
        for queue, _ in self.routes.values():
            queue.append(scan)
        self._flush()

    def _flush(self):
        now = self.get_clock().now().nanoseconds
        for frame, (queue, publisher) in self.routes.items():
            drops = 0
            while queue:
                scan = queue[0]
                stamp = Time.from_msg(scan.header.stamp)
                age = now - stamp.nanoseconds
                if not stamp.nanoseconds or not scan.header.frame_id or abs(age) > MAX_SCAN_AGE_NS:
                    queue.popleft()
                    drops += 1
                    continue
                if not (
                    self.buffer.can_transform(frame, scan.header.frame_id, stamp)
                    and self.buffer.can_transform(
                        frame, scan.header.frame_id, stamp + COSTMAP_TF_TOLERANCE
                    )
                ):
                    break
                publisher.publish(queue.popleft())
            if drops:
                self.get_logger().warn(
                    f"{frame} TF did not arrive in time for {drops} laser scan(s).",
                    throttle_duration_sec=5.0,
                )


def main(args=None):
    rclpy.init(args=args)
    node = NavigationScanSync()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
