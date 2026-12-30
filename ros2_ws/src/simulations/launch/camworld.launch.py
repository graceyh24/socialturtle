#!/usr/bin/env python3
#
# Copyright 2019 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Authors: Joep Tool

import os
import socket
from urllib.parse import urlsplit

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node


def check_gazebo_master(context):
    uri = context.environment.get("GAZEBO_MASTER_URI", "http://localhost:11345")
    master = urlsplit(uri)
    if master.hostname not in ("localhost", "127.0.0.1", "::1"):
        return
    port = master.port or 11345
    try:
        with socket.create_connection((master.hostname, port), timeout=0.2):
            pass
    except OSError:
        return
    raise RuntimeError(
        f"Gazebo master port {port} is already in use. "
        "Stop the existing Gazebo launch with Ctrl+C before starting a fresh simulation."
    )


def generate_launch_description():
    turtlebot3_share = get_package_share_directory("turtlebot3_gazebo")
    turtle_launch_dir = os.path.join(
        turtlebot3_share, "launch"
    )
    pkg_gazebo_ros = get_package_share_directory("gazebo_ros")
    gazebo_model_path = os.pathsep.join(
        path
        for path in (
            os.path.join(
                get_package_share_directory("simulations"),
                "models",
            ),
            os.path.join(turtlebot3_share, "models"),
            os.environ.get("GAZEBO_MODEL_PATH", ""),
        )
        if path
    )

    use_sim_time = LaunchConfiguration("use_sim_time", default="true")
    x_pose = LaunchConfiguration("x_pose")
    y_pose = LaunchConfiguration("y_pose")
    yaw = LaunchConfiguration("yaw")

    world = os.path.join(
        get_package_share_directory("simulations"), "worlds", "camworld.world"
    )
    clock_params = os.path.join(
        get_package_share_directory("simulations"), "config", "gazebo_clock.yaml"
    )

    gzserver_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, "launch", "gzserver.launch.py")
        ),
        launch_arguments={
            "world": world, "server_required": "true", "params_file": clock_params,
        }.items(),
    )

    gzclient_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, "launch", "gzclient.launch.py")
        ),
        condition=IfCondition(LaunchConfiguration("gui")),
    )

    robot_state_publisher_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("simulations"),
                "launch",
                "robot_state_publisher.launch.py",
            )
        ),
        launch_arguments={"use_sim_time": use_sim_time}.items(),
    )

    spawn_cambot_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("simulations"),
                "launch",
                "spawn_cambot.launch.py",
            )
        ),
        launch_arguments={"x_pose": x_pose, "y_pose": y_pose, "yaw": yaw}.items(),
    )

    ld = LaunchDescription()

    # Add the commands to the launch description
    ld.add_action(DeclareLaunchArgument("x_pose", default_value="-2.0"))
    ld.add_action(DeclareLaunchArgument("y_pose", default_value="-0.5"))
    ld.add_action(DeclareLaunchArgument("yaw", default_value="0.0", description="Spawn yaw in radians"))
    ld.add_action(DeclareLaunchArgument("gui", default_value="true", description="Open the Gazebo client"))
    ld.add_action(OpaqueFunction(function=check_gazebo_master))
    ld.add_action(GroupAction([
        SetEnvironmentVariable("GAZEBO_MODEL_PATH", gazebo_model_path),
        SetEnvironmentVariable(
            "ALSOFT_DRIVERS", EnvironmentVariable("ALSOFT_DRIVERS", default_value="null")
        ),
        SetEnvironmentVariable(
            "LIBGL_ALWAYS_SOFTWARE",
            EnvironmentVariable("LIBGL_ALWAYS_SOFTWARE", default_value="true"),
        ),
        gzserver_cmd,
        gzclient_cmd,
    ]))
    ld.add_action(robot_state_publisher_cmd)
    ld.add_action(spawn_cambot_cmd)

    return ld
