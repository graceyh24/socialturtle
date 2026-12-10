"""
Launches the full person-follower stack with sim time enabled:
  - see   (perception_subsystem)
  - think (planner_subsystem)
  - cli   (person_follower_cli) — in its own xterm, since it uses curses
           and needs a real interactive terminal, not launch-captured output
  - rqt_image_view, pointed at the annotated detection image topic

Usage:
    ros2 launch final_project person_follower.launch.py
    ros2 launch final_project person_follower.launch.py \
        target_description:="I am in the green shirt"
    ros2 launch final_project person_follower.launch.py \
        vlm_query_interval_sec:=3.0

Requires AIS_OPENAI_DIRECT_V2_PROD_API_KEY in the environment.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = {"use_sim_time": True}
    target_description = LaunchConfiguration("target_description")
    vlm_model = LaunchConfiguration("vlm_model")
    vlm_query_interval_sec = LaunchConfiguration("vlm_query_interval_sec")

    declare_target_description = DeclareLaunchArgument(
        "target_description",
        default_value="I am in the green shirt",
        description="Appearance description of the person to follow",
    )
    declare_vlm_model = DeclareLaunchArgument(
        "vlm_model",
        default_value="gpt-4o-mini",
        description="OpenAI vision model used to select the target",
    )
    declare_query_interval = DeclareLaunchArgument(
        "vlm_query_interval_sec",
        default_value="2.0",
        description="Minimum time between VLM image requests",
    )

    see_node = Node(
        package="final_project",
        executable="see",
        name="perception_subsystem",
        output="screen",
        parameters=[
            use_sim_time,
            {
                "target_description": target_description,
                "vlm_model": vlm_model,
                "vlm_query_interval_sec": vlm_query_interval_sec,
            },
        ],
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
            declare_target_description,
            declare_vlm_model,
            declare_query_interval,
            see_node,
            think_node,
            cli_process,
            rqt_image_view,
        ]
    )
