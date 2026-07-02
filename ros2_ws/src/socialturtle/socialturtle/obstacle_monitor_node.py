import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Bool


class ObstacleMonitor(Node):
    """
    LiDAR-based obstacle threat assessment. A simplified, single-scan
    analogue of Paper 1's obstacle threat model (Sect. 3.2, Eqs. 27-29):
    distance threat Td, plus an approximate closing-rate term standing in
    for the full multi-object velocity threat Tv (which required point-
    cloud clustering + centroid tracking, out of scope here).
    """

    def __init__(self):
        super().__init__("obstacle_monitor")

        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("d0", 0.5)
        self.declare_parameter("front_cone_deg", 100.0)
        self.declare_parameter("estop_cone_deg", 25.0)
        self.declare_parameter("estop_distance", 0.25)
        self.declare_parameter("closing_rate_weight", 0.5)
        self.declare_parameter("avoidance_gain", 1.5)
        self.declare_parameter("max_bias", 1.2)

        self.scan_topic: str = (
            self.get_parameter("scan_topic").get_parameter_value().string_value
        )
        self.d0: float = self.get_parameter("d0").get_parameter_value().double_value
        self.front_cone: float = math.radians(
            self.get_parameter("front_cone_deg").get_parameter_value().double_value
        )
        self.estop_cone: float = math.radians(
            self.get_parameter("estop_cone_deg").get_parameter_value().double_value
        )
        self.estop_distance: float = (
            self.get_parameter("estop_distance").get_parameter_value().double_value
        )
        self.wv: float = (
            self.get_parameter("closing_rate_weight").get_parameter_value().double_value
        )
        self.gain: float = (
            self.get_parameter("avoidance_gain").get_parameter_value().double_value
        )
        self.max_bias: float = (
            self.get_parameter("max_bias").get_parameter_value().double_value
        )

        self.sub = self.create_subscription(
            LaserScan, self.scan_topic, self.scan_cb, 10
        )
        self.pub_bias = self.create_publisher(
            Float32, "/socialturtle/avoidance_bias", 10
        )
        self.pub_estop = self.create_publisher(Bool, "/socialturtle/estop", 10)

        self._prev_min_front = None
        self._prev_time = None

    def scan_cb(self, msg: LaserScan):
        n = len(msg.ranges)
        if n == 0:
            return
        angles = msg.angle_min + np.arange(n) * msg.angle_increment
        ranges = np.array(msg.ranges, dtype=float)
        ranges[~np.isfinite(ranges)] = msg.range_max
        ranges = np.clip(ranges, msg.range_min, msg.range_max)

        norm_angles = np.arctan2(np.sin(angles), np.cos(angles))  # (-pi, pi], 0 = front

        estop_mask = np.abs(norm_angles) <= self.estop_cone
        min_front = (
            float(np.min(ranges[estop_mask])) if np.any(estop_mask) else msg.range_max
        )
        estop = Bool()
        estop.data = bool(min_front < self.estop_distance)
        self.pub_estop.publish(estop)

        window_mask = np.abs(norm_angles) <= self.front_cone
        if not np.any(window_mask):
            self.pub_bias.publish(Float32(data=0.0))
            return

        w_angles = norm_angles[window_mask]
        w_ranges = ranges[window_mask]
        Td = np.exp(-w_ranges / self.d0)  # Eq. 27

        now = time.time()
        closing_term = 0.0
        if self._prev_min_front is not None and self._prev_time is not None:
            dt = max(now - self._prev_time, 1e-3)
            closing_rate = (self._prev_min_front - min_front) / dt
            closing_term = max(0.0, closing_rate) * self.wv
        self._prev_min_front = min_front
        self._prev_time = now

        Td = Td * (1.0 + closing_term)

        left_threat = float(np.sum(Td[w_angles > 0]))
        right_threat = float(np.sum(Td[w_angles < 0]))
        bias = self.gain * (right_threat - left_threat) / max(len(w_angles), 1)
        bias = float(np.clip(bias, -self.max_bias, self.max_bias))

        self.pub_bias.publish(Float32(data=bias))


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleMonitor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
