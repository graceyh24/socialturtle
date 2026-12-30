"""
Launches the person-follower stack with sim time enabled by default:
  - see   (perception_subsystem)
  - think (planner_subsystem)
  - cli   (person_follower_cli) — in its own xterm, since it uses curses
           and needs a real interactive terminal, not launch-captured output
  - rqt_image_view, pointed at the annotated detection image topic
  - Nav2 and AMCL when a saved occupancy map is supplied

Usage:
    ros2 launch final_project person_follower.launch.py
    ros2 launch final_project person_follower.launch.py \
        target_description:="I am in the green shirt"
    ros2 launch final_project person_follower.launch.py \
        vlm_query_interval_sec:=3.0

Requires AIS_OPENAI_DIRECT_V2_PROD_API_KEY in the environment.
"""

import math
from pathlib import Path
from time import monotonic, sleep

from launch import LaunchDescription, Substitution
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from final_project.transcribe_target import DEFAULT_SECONDS


class HasMap(Substitution):
    def perform(self, context):
        return str(bool(LaunchConfiguration("map").perform(context)))


def check_for_running_follower(context):
    import rclpy
    from rclpy.context import Context
    from rclpy.signals import SignalHandlerOptions

    names = {"perception_subsystem", "planner_subsystem"}
    if LaunchConfiguration("map").perform(context):
        names.update(("map_server", "amcl", "controller_server"))

    ros_context = Context()
    rclpy.init(args=[], context=ros_context, signal_handler_options=SignalHandlerOptions.NO)
    try:
        probe = rclpy.create_node(
            "_follower_launch_check", context=ros_context,
            enable_rosout=False, start_parameter_services=False,
        )
        try:
            deadline = monotonic() + 2.0
            while monotonic() < deadline:
                conflicts = {
                    name for name, namespace in probe.get_node_names_and_namespaces()
                    if namespace == "/" and name in names
                }
                if conflicts:
                    running = ", ".join(sorted(conflicts))
                    raise RuntimeError(
                        f"Follower or Nav2 nodes are already running on this ROS domain ({running}). "
                        "Stop the previous follower or Nav2 launch with Ctrl+C, then retry."
                    )
                sleep(0.1)
        finally:
            probe.destroy_node()
    finally:
        rclpy.try_shutdown(context=ros_context)


def navigation_group(context, map_file, use_sim_time):
    from nav2_common.launch import RewrittenYaml

    map_path = Path(map_file.perform(context)).expanduser().resolve()
    if not map_path.is_file():
        raise RuntimeError(
            f"Map YAML does not exist: {map_path}. "
            "Pass the path to an existing map with map:=/path/to/room.yaml."
        )

    initial_pose = LaunchConfiguration("initial_pose").perform(context).split()
    simulation = IfCondition(use_sim_time).evaluate(context)
    if initial_pose:
        try:
            x, y, yaw = map(float, initial_pose)
            if not all(map(math.isfinite, (x, y, yaw))):
                raise ValueError
        except ValueError as exc:
            raise RuntimeError(
                "initial_pose must contain three finite values: 'x y yaw' in meters and radians."
            ) from exc

    class NavigationParams(RewrittenYaml):
        def substitute_params(self, data, rewrites):
            super().substitute_params(data, rewrites)
            if simulation:
                data["bt_navigator"]["ros__parameters"]["bt_loop_duration"] = 20
                data["controller_server"]["ros__parameters"]["controller_frequency"] = 10.0
                data["behavior_server"]["ros__parameters"]["transform_tolerance"] = 0.2
                data["amcl"]["ros__parameters"]["scan_topic"] = "/navigation/odom_scan"
                local = data["local_costmap"]["local_costmap"]["ros__parameters"]
                local["voxel_layer"]["scan"]["topic"] = "/navigation/odom_scan"
                global_costmap = data["global_costmap"]["global_costmap"]["ros__parameters"]
                global_costmap["obstacle_layer"]["scan"]["topic"] = "/navigation/map_scan"
            if initial_pose:
                # Humble's RewrittenYaml only rewrites keys already in the stock YAML.
                data["amcl"]["ros__parameters"].update({
                    "set_initial_pose": True,
                    "initial_pose": {"x": x, "y": y, "z": 0.0, "yaw": yaw},
                })

    nav2_share = FindPackageShare("nav2_bringup")
    params = NavigationParams(
        source_file=PathJoinSubstitution([nav2_share, "params", "nav2_params.yaml"]),
        param_rewrites={
            "planner_server.ros__parameters.GridBased.allow_unknown": "false",
            "planner_server.ros__parameters.GridBased.tolerance": "0.05",
            "xy_goal_tolerance": "0.10",
            "yaw_goal_tolerance": "0.12",
            "required_movement_radius": "0.12",
        },
        convert_types=True,
    )
    return GroupAction(
        actions=[
            Node(
                package="final_project", executable="nav_scan_sync",
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(use_sim_time),
            ),
            SetRemap(src="cmd_vel_smoothed", dst="/explore/cmd_vel"),
            SetRemap(src="behavior_server:cmd_vel", dst="/explore/cmd_vel"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([nav2_share, "launch", "bringup_launch.py"])
                ),
                launch_arguments={
                    "map": str(map_path),
                    "params_file": params,
                    "use_sim_time": use_sim_time,
                    "use_composition": "False",
                    "slam": "False",
                    "log_level": LaunchConfiguration("nav_log_level"),
                }.items(),
            ),
        ],
    )


def generate_launch_description():
    clock = LaunchConfiguration("use_sim_time")
    map_file = LaunchConfiguration("map")
    explore_enabled = HasMap()
    shared_params = {
        "use_sim_time": ParameterValue(clock, value_type=bool),
        "explore_enabled": ParameterValue(explore_enabled, value_type=bool),
    }
    target_description = LaunchConfiguration("target_description")
    vlm_model = LaunchConfiguration("vlm_model")
    vlm_query_interval_sec = LaunchConfiguration("vlm_query_interval_sec")

    declare_target_description = DeclareLaunchArgument(
        "target_description",
        default_value="",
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
            shared_params,
            {
                "target_description": ParameterValue(target_description, value_type=str),
                "vlm_model": vlm_model,
                "vlm_query_interval_sec": vlm_query_interval_sec,
                "wake_phrase": ParameterValue(
                    LaunchConfiguration("wake_phrase"), value_type=str
                ),
                "clarification_mic_device": ParameterValue(
                    LaunchConfiguration("clarification_mic_device"), value_type=str
                ),
                "clarification_record_seconds": ParameterValue(
                    LaunchConfiguration("clarification_record_seconds"), value_type=float
                ),
                "clarification_whisper_model": ParameterValue(
                    LaunchConfiguration("clarification_whisper_model"), value_type=str
                ),
            },
        ],
    )

    think_node = Node(
        package="final_project",
        executable="think",
        name="planner_subsystem",
        output="screen",
        parameters=[shared_params],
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
            ["use_sim_time:=", clock],
        ],
        output="screen",
    )

    rqt_image_view = ExecuteProcess(
        condition=IfCondition(LaunchConfiguration("image_view")),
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
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("nav_log_level", default_value="info", description="Nav2 log level"),
            DeclareLaunchArgument("map", default_value="", description="Saved occupancy map YAML"),
            DeclareLaunchArgument(
                "initial_pose", default_value="",
                description="Optional AMCL seed as 'x y yaw' in the map frame, in meters and radians",
            ),
            declare_target_description,
            declare_vlm_model,
            declare_query_interval,
            DeclareLaunchArgument(
                "wake_phrase", default_value="hey turtlebot",
                description="Local microphone wake phrase, or off to disable wake commands.",
            ),
            DeclareLaunchArgument("clarification_mic_device", default_value="laptop_mic"),
            DeclareLaunchArgument("clarification_record_seconds", default_value=str(DEFAULT_SECONDS)),
            DeclareLaunchArgument("image_view", default_value="true", description="Open rqt_image_view"),
            DeclareLaunchArgument("clarification_whisper_model", default_value="base.en"),
            OpaqueFunction(function=check_for_running_follower),
            OpaqueFunction(
                condition=IfCondition(explore_enabled),
                function=lambda context: [navigation_group(context, map_file, clock)],
            ),
            see_node,
            think_node,
            cli_process,
            rqt_image_view,
        ]
    )
