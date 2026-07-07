#!/usr/bin/env python3
"""
follow_controller_node.py  --  STAGE 1 DEBUG: rotation-only tracking

The robot's base does NOT translate (linear.x is always 0). It only rotates
in place to keep the tracked person centered in the camera frame, using a
PID controller on bearing error. This isolates the perception + turning
behavior from the driving behavior so you can verify tracking quality
(smoothness, oscillation, latency) before re-enabling forward/backward
motion in a later stage.

Control loop:
    error   = bearing angle to person (0 = dead ahead, +left, -right)
    output  = PID(error) -> angular.z, clamped to +/- max_angular_speed

PID (rather than plain proportional control) is used specifically to
minimize oscillation as the person walks back and forth:
    - P alone tends to overshoot/oscillate around a moving target
    - I term corrects small steady-state bias (e.g. camera not perfectly
      centered on the chassis)
    - D term dampens fast bearing changes, smoothing the response instead
      of jerking toward every new detection

Subscribes:
    /person_follower/target  (geometry_msgs/PointStamped)
    /person_follower/found   (std_msgs/Bool)
Publishes:
    /cmd_vel                 (geometry_msgs/Twist)  -- linear.x always 0.0
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, Twist
from std_msgs.msg import Bool
import math


class PID:
    """Minimal PID controller with output clamping and integral anti-windup."""

    def __init__(self, kp, ki, kd, output_limit):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_error_valid = False

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_error_valid = False

    def update(self, error, dt):
        if dt <= 0.0:
            return 0.0

        self._integral += error * dt
        # Anti-windup: clamp the integral term itself so a long period of
        # losing/re-acquiring the person doesn't leave a huge stored error
        # that then fires a big output spike once tracking resumes.
        max_integral = self.output_limit / self.ki if self.ki != 0 else float("inf")
        self._integral = max(-max_integral, min(max_integral, self._integral))

        derivative = (error - self._prev_error) / dt if self._prev_error_valid else 0.0
        self._prev_error = error
        self._prev_error_valid = True

        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        return max(-self.output_limit, min(self.output_limit, output))


class FollowControllerNode(Node):
    def __init__(self):
        super().__init__("follow_controller_node")

        self.declare_parameter("max_angular_speed", 1.0)  # rad/s
        self.declare_parameter("pid_kp", 1.8)
        self.declare_parameter("pid_ki", 0.05)
        self.declare_parameter("pid_kd", 0.35)
        self.declare_parameter("target_timeout", 1.0)  # seconds w/o detection -> stop
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter(
            "deadband_rad", 0.02
        )  # ignore tiny jitter near dead-center

        self.max_w = (
            self.get_parameter("max_angular_speed").get_parameter_value().double_value
        )
        kp = self.get_parameter("pid_kp").get_parameter_value().double_value
        ki = self.get_parameter("pid_ki").get_parameter_value().double_value
        kd = self.get_parameter("pid_kd").get_parameter_value().double_value
        self.target_timeout = (
            self.get_parameter("target_timeout").get_parameter_value().double_value
        )
        control_rate_hz = (
            self.get_parameter("control_rate_hz").get_parameter_value().double_value
        )
        self.deadband = (
            self.get_parameter("deadband_rad").get_parameter_value().double_value
        )

        self.pid = PID(kp, ki, kd, output_limit=self.max_w)
        self.dt = 1.0 / control_rate_hz

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(
            PointStamped, "/person_follower/target", self.target_cb, 10
        )
        self.create_subscription(Bool, "/person_follower/found", self.found_cb, 10)

        self.person_found = False
        self.latest_target = None
        self.last_seen_time = self.get_clock().now()

        self.create_timer(self.dt, self.control_loop)

        self.get_logger().info(
            f"Rotation-only follow controller ready (PID kp={kp} ki={ki} kd={kd})."
        )

    def found_cb(self, msg: Bool):
        was_found = self.person_found
        self.person_found = msg.data
        if msg.data:
            self.last_seen_time = self.get_clock().now()
        elif was_found and not msg.data:
            # Just lost the person -- reset PID state so stale integral/
            # derivative history doesn't cause a jolt on re-acquisition.
            self.pid.reset()

    def target_cb(self, msg: PointStamped):
        self.latest_target = msg
        self.last_seen_time = self.get_clock().now()

    def control_loop(self):
        now = self.get_clock().now()
        elapsed = (now - self.last_seen_time).nanoseconds / 1e9

        cmd = Twist()  # linear.x stays 0.0 in every branch -- rotation only

        if (
            not self.person_found
            or self.latest_target is None
            or elapsed > self.target_timeout
        ):
            self.pid.reset()
            self.cmd_pub.publish(cmd)  # full stop
            return

        x = self.latest_target.point.x
        y = self.latest_target.point.y
        bearing = math.atan2(y, x)  # 0 = centered, +left, -right

        if abs(bearing) < self.deadband:
            self.pid.reset()
            self.cmd_pub.publish(cmd)
            return

        angular_cmd = self.pid.update(bearing, self.dt)
        cmd.angular.z = angular_cmd
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = FollowControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
