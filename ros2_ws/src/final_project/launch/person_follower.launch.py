"""
Launches the full person-follower stack with sim time enabled:
  - see   (perception_subsystem)
  - think (planner_subsystem)
  - cli   (person_follower_cli) — in its own xterm, since it uses curses
           and needs a real interactive terminal, not launch-captured output
  - rqt_image_view, pointed at the annotated detection image topic

Usage:
    ros2 launch final_project person_follower.launch.py
"""

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = {"use_sim_time": True}

    see_node = Node(
        package="final_project",
        executable="see",
        name="perception_subsystem",
        output="screen",
        parameters=[use_sim_time],
    )

    think_node = Node(
        package="final_project",
        executable="think",
        name="planner_subsystem",
        output="screen",
        parameters=[use_sim_time],
    )

    # curses needs a real TTY, so this gets its own terminal window rather
    # than running as a normal launch-managed Node (which would capture its
    # stdout/stdin and break keyboard input entirely).
    cli_process = ExecuteProcess(
        cmd=[
            "xterm",
            "-hold",
            "-e",
            "ros2",
            "run",
            "final_project",
            "cli",
            "--ros-args",
            "-p",
            "use_sim_time:=true",
        ],
        output="screen",
    )

    rqt_image_view = ExecuteProcess(
        cmd=[
            "ros2",
            "run",
            "rqt_image_view",
            "rqt_image_view",
            "/see/person_detector/image_raw",
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            see_node,
            think_node,
            cli_process,
            rqt_image_view,
        ]
    )
