#!/usr/bin/env python3

import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class DriveCircle(Node):

    def __init__(self):
        super().__init__('drive_circle')

        self.publisher_ = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        timer_period = 0.1 #seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.time_elapsed = 0

        # wait for publisher to connect?
        time.sleep(1.0)

    def timer_callback(self):
        msg = Twist()

        if self.time_elapsed < 9.6:
            # Circle radius 1 ft (0.3048 m)
            msg.linear.x = 0.2
            msg.angular.z = 0.656

            self.get_logger().info('Driving in a circle')
            self.time_elapsed += 0.1
        else:
            # Stop
            msg = Twist()
            self.get_logger().info('Stopped.')   

        self.publisher_.publish(msg)       


def main(args=None):
    rclpy.init(args=args)

    drive_circle = DriveCircle()
    rclpy.spin(drive_circle)

    drive_circle.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()