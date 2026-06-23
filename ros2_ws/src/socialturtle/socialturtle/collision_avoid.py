#!/usr/bin/env python3

import math
import numpy as np

import rclpy

from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist


GET_TB3_DIRECTION = 0
TB3_DRIVE_FORWARD = 1
TB3_RIGHT_TURN = 2
TB3_LEFT_TURN = 3

CENTER = 0
LEFT = 1
RIGHT = 2

LINEAR_VELOCITY = 0.3
ANGULAR_VELOCITY = 1.5


class CollisionAvoid(Node):

    def __init__(self):

        super().__init__('collision_avoid_node')

        self.scan_data = np.zeros(3)

        self.robot_pose = 0.0
        self.prev_robot_pose = 0.0
        self.state = GET_TB3_DIRECTION


        self.cmd_vel_pub = self.create_publisher(
            Twist,
            'cmd_vel',
            10
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            'scan',
            self.scan_callback,
            10
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            'odom',
            self.odom_callback,
            10
        )

        self.timer = self.create_timer(
            0.01,
            self.update_callback
        )

        self.get_logger().info(
            'Turtlebot3 Auto-Collision Avoider Node Initialized'
        )

    def odom_callback(self, msg):

        q = msg.pose.pose.orientation

        siny_cosp = 2.0 * (
            q.w * q.z +
            q.x * q.y
        )

        cosy_cosp = 1.0 - 2.0 * (
            q.y * q.y +
            q.z * q.z
        )

        self.robot_pose = math.atan2(
            siny_cosp,
            cosy_cosp
        )

    def scan_callback(self, msg):

        scan_angles = [0, 30, 330]

        for i, angle in enumerate(scan_angles):

            value = msg.ranges[angle]
 
            if math.isinf(value):
                self.scan_data[i] = msg.range_max
            else:
                self.scan_data[i] = value

    def update_cmd_vel(self,
                       linear,
                       angular):

        msg = Twist()

        msg.linear.x = linear
        msg.angular.z = angular

        self.cmd_vel_pub.publish(msg)

    def update_callback(self):
        #self.state = GET_TB3_DIRECTION
        self.get_logger().info(
            "Current state: " + str(self.state)
        )

        escape_range = math.radians(30)

        check_forward_dist = 0.7
        check_side_dist = 0.6

        if self.state == GET_TB3_DIRECTION:

            if self.scan_data[CENTER] > check_forward_dist:

                if self.scan_data[LEFT] < check_side_dist:

                    self.prev_robot_pose = self.robot_pose

                    self.state = TB3_RIGHT_TURN

                elif self.scan_data[RIGHT] < check_side_dist:

                    self.prev_robot_pose = self.robot_pose

                    self.state = TB3_LEFT_TURN

                else:

                    self.state = TB3_DRIVE_FORWARD

            else:

                self.prev_robot_pose = self.robot_pose
                self.state = TB3_RIGHT_TURN

        elif self.state == TB3_DRIVE_FORWARD:

            self.update_cmd_vel(
                LINEAR_VELOCITY,
                0.0
            )

            self.state = GET_TB3_DIRECTION

        elif self.state == TB3_RIGHT_TURN:

            if abs(
                self.prev_robot_pose -
                self.robot_pose
            ) >= escape_range:

                self.state = GET_TB3_DIRECTION

            else:

                self.update_cmd_vel(
                    0.0,
                    -1 * ANGULAR_VELOCITY
                )

        elif self.state == TB3_LEFT_TURN:

            if abs(
                self.prev_robot_pose -
                self.robot_pose
            ) >= escape_range:

                self.state = GET_TB3_DIRECTION

            else:

                self.update_cmd_vel(
                    0.0,
                    ANGULAR_VELOCITY
                )

        else:

            self.state = GET_TB3_DIRECTION


def main():

    rclpy.init()

    node = CollisionAvoid()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()