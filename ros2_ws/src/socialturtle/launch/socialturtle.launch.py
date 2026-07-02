import os
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    socialturtle_share = get_package_share_directory("socialturtle")
    params_file = os.path.join(socialturtle_share, "config", "params.yaml")

    show_camera_arg = DeclareLaunchArgument("show_camera", default_value="true")

    # Brings up gzserver, gzclient, robot_state_publisher, and spawns
    # turtlebot3_burger_cam into camworld — all already handled inside
    # simulations/launch/camworld.launch.py
    simulations_share = get_package_share_directory("simulations")
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(simulations_share, "launch", "camworld.launch.py")
        )
    )

    perception = Node(
        package="socialturtle",
        executable="perception_node",
        name="perception_node",
        output="screen",
        parameters=[params_file],
    )

    obstacle_monitor = Node(
        package="socialturtle",
        executable="obstacle_monitor_node",
        name="obstacle_monitor",
        output="screen",
        parameters=[params_file],
    )

    follower = Node(
        package="socialturtle",
        executable="follower_controller_node",
        name="follower_controller",
        output="screen",
        parameters=[params_file],
    )

    image_view = Node(
        package="rqt_image_view",
        executable="rqt_image_view",
        name="socialturtle_camera_view",
        arguments=["/socialturtle/debug_image"],
        condition=IfCondition(LaunchConfiguration("show_camera")),
    )

    return LaunchDescription(
        [
            show_camera_arg,
            gazebo_launch,
            perception,
            obstacle_monitor,
            follower,
            image_view,
        ]
    )
