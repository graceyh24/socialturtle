import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, Twist
from std_msgs.msg import String, Float32, Bool


class FollowerController(Node):
    """
    Fuses target bearing/distance with LiDAR avoidance bias into cmd_vel,
    following Paper 1's control laws (PID distance control Eq. 30/32,
    proportional bearing control Eq. 33), plus a wander state for the
    initial search phase that neither paper covers.
    """

    def __init__(self):
        super().__init__("follower_controller")

        self.declare_parameter("desired_distance", 0.6096)  # 2 ft
        self.declare_parameter("hold_tolerance", 0.10)
        self.declare_parameter("bearing_hold_tolerance", 0.15)  # ~8.6 degrees
        self.declare_parameter("pause_duration", 10.0)  # seconds to freeze once reached
        self.declare_parameter("kp_dist", 0.6)
        self.declare_parameter("ki_dist", 0.0)
        self.declare_parameter("kd_dist", 0.05)
        self.declare_parameter("k_bearing", 1.2)
        self.declare_parameter("max_linear", 0.20)
        self.declare_parameter("max_angular", 1.5)
        self.declare_parameter("allow_backup", True)
        self.declare_parameter("max_backup_speed", -0.05)
        self.declare_parameter("wander_linear_speed", 0.10)
        self.declare_parameter("wander_angular_speed", 0.4)
        self.declare_parameter("wander_flip_period", 8.0)
        self.declare_parameter("control_rate_hz", 10.0)

        p = self.get_parameter
        self.desired_distance: float = (
            p("desired_distance").get_parameter_value().double_value
        )
        self.hold_tol: float = p("hold_tolerance").get_parameter_value().double_value
        self.bearing_hold_tol: float = (
            p("bearing_hold_tolerance").get_parameter_value().double_value
        )
        self.pause_duration: float = (
            p("pause_duration").get_parameter_value().double_value
        )
        self.kp: float = p("kp_dist").get_parameter_value().double_value
        self.ki: float = p("ki_dist").get_parameter_value().double_value
        self.kd: float = p("kd_dist").get_parameter_value().double_value
        self.k_bearing: float = p("k_bearing").get_parameter_value().double_value
        self.max_linear: float = p("max_linear").get_parameter_value().double_value
        self.max_angular: float = p("max_angular").get_parameter_value().double_value
        self.allow_backup: bool = p("allow_backup").get_parameter_value().bool_value
        self.max_backup: float = (
            p("max_backup_speed").get_parameter_value().double_value
        )
        self.wander_v: float = (
            p("wander_linear_speed").get_parameter_value().double_value
        )
        self.wander_w: float = (
            p("wander_angular_speed").get_parameter_value().double_value
        )
        self.wander_flip_period: float = (
            p("wander_flip_period").get_parameter_value().double_value
        )

        self.state = "SEARCHING"
        self.target_bearing = 0.0
        self.target_distance = -1.0
        self.avoidance_bias = 0.0
        self.estop = False
        self.pause_until = (
            None  # wall-clock time.time() timestamp, or None if not pausing
        )

        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_time = self.get_clock().now().nanoseconds / 1e9
        self._wander_dir = 1.0
        self._wander_last_flip = time.time()

        self.create_subscription(String, "/socialturtle/state", self.state_cb, 10)
        self.create_subscription(
            PointStamped, "/socialturtle/target", self.target_cb, 10
        )
        self.create_subscription(
            Float32, "/socialturtle/avoidance_bias", self.bias_cb, 10
        )
        self.create_subscription(Bool, "/socialturtle/estop", self.estop_cb, 10)

        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)

        rate: float = p("control_rate_hz").get_parameter_value().double_value
        self.timer = self.create_timer(1.0 / rate, self.control_loop)

    def state_cb(self, msg):
        self.state = msg.data

    def target_cb(self, msg):
        self.target_bearing = msg.point.x
        self.target_distance = msg.point.y

    def bias_cb(self, msg):
        self.avoidance_bias = msg.data

    def estop_cb(self, msg):
        self.estop = msg.data

    def clamp(self, v, lo, hi):
        return max(lo, min(hi, v))

    def control_loop(self):
        cmd = Twist()
        now = self.get_clock().now().nanoseconds / 1e9
        dt = max(now - self._prev_time, 1e-3)
        self._prev_time = now
        now_wall = time.time()

        if self.estop:
            cmd.linear.x = 0.0
            direction = 1.0 if self.avoidance_bias >= 0 else -1.0
            cmd.angular.z = direction * self.max_angular * 0.5
            self.pub_cmd.publish(cmd)
            return

        if self.state not in ("LOCKED", "COASTING"):
            # Target fully lost -- cancel any pending pause and go wander.
            self.pause_until = None
            if time.time() - self._wander_last_flip > self.wander_flip_period:
                self._wander_dir *= -1.0
                self._wander_last_flip = time.time()
            cmd.linear.x = self.wander_v
            cmd.angular.z = self.clamp(
                self._wander_dir * self.wander_w + self.avoidance_bias,
                -self.max_angular,
                self.max_angular,
            )
            self.pub_cmd.publish(cmd)
            return

        # Currently frozen after having reached the hold position/orientation.
        if self.pause_until is not None:
            if now_wall < self.pause_until:
                self.pub_cmd.publish(Twist())  # zero everything, hold still
                return
            else:
                self.pause_until = None  # pause elapsed, fall through to resume control

        w = self.k_bearing * self.target_bearing + self.avoidance_bias
        w = self.clamp(w, -self.max_angular, self.max_angular)

        if self.target_distance > 0.0:
            error = self.target_distance - self.desired_distance
            self._integral = self.clamp(self._integral + error * dt, -1.0, 1.0)
            derivative = (error - self._prev_error) / dt
            self._prev_error = error

            if abs(error) < self.hold_tol:
                v = 0.0
                self._integral = 0.0
            else:
                v = self.kp * error + self.ki * self._integral + self.kd * derivative
                lower = self.max_backup if self.allow_backup else 0.0
                v = self.clamp(v, lower, self.max_linear)
        else:
            # Distance genuinely unavailable (rare, since perception_node
            # now falls back to the last known good reading through brief
            # coasting gaps). Hold position and keep rotating to track
            # bearing rather than reverting to wander.
            error = None
            v = 0.0
            self._prev_error = 0.0

        damp = 1.0 - min(1.0, abs(self.avoidance_bias) / self.max_angular)
        v *= damp

        # Reached both the desired standoff distance AND a good facing angle
        # at the same time -> freeze all movement for pause_duration seconds.
        if (
            error is not None
            and abs(error) < self.hold_tol
            and abs(self.target_bearing) < self.bearing_hold_tol
        ):
            self.pause_until = now_wall + self.pause_duration
            self.pub_cmd.publish(Twist())
            return

        cmd.linear.x = v
        cmd.angular.z = w
        self.pub_cmd.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = FollowerController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
