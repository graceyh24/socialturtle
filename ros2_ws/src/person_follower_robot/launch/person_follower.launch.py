import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("person_follower_robot")
    gazebo_ros_share = get_package_share_directory("gazebo_ros")

    world_file = os.path.join(pkg_share, "worlds", "person_follow_world.world")
    robot_sdf_file = os.path.join(
        get_package_share_directory("simulations"),
        "models",
        "turtlebot3_burger_cam",
        "model.sdf",
    )
    models_dir = os.path.join(pkg_share, "models")

    # Make our own models/ dir discoverable via model:// URIs (not strictly
    # required for -file spawning, but harmless and useful if you later
    # reference this model by name elsewhere). This does NOT provide
    # turtlebot3_common or RealSense_D435 -- those meshes are referenced by
    # the model.sdf via model:// URIs and must already be on your
    # GAZEBO_MODEL_PATH (they normally are if turtlebot3_simulations /
    # turtlebot3_gazebo is installed).
    set_model_path = SetEnvironmentVariable(
        name="GAZEBO_MODEL_PATH",
        value=[
            EnvironmentVariable("GAZEBO_MODEL_PATH", default_value=""),
            ":",
            models_dir,
        ],
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_share, "launch", "gazebo.launch.py")
        ),
        launch_arguments={"world": world_file}.items(),
    )

    # Spawn directly from the SDF file -- no xacro/robot_state_publisher
    # step, since this is a hand-authored SDF model rather than a URDF.
    spawn_entity = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=[
            "-file",
            robot_sdf_file,
            "-entity",
            "turtlebot3_burger_cam",
            "-x",
            "0",
            "-y",
            "0",
            "-z",
            "0.05",
        ],
        output="screen",
    )

    person_detector = Node(
        package="person_follower_robot",
        executable="person_detector_node",
        name="person_detector_node",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                # This model's camera plugin remaps the RGB topics to
                # RealSense-style paths; depth keeps the plugin's default name.
                "rgb_topic": "/camera/color/image_raw",
                "depth_topic": "/camera/depth/image_raw",
            }
        ],
    )

    follow_controller = Node(
        package="person_follower_robot",
        executable="follow_controller_node",
        name="follow_controller_node",
        output="screen",
        parameters=[{"use_sim_time": True}],
    )

    return LaunchDescription(
        [
            set_model_path,
            gazebo,
            spawn_entity,
            person_detector,
            follow_controller,
        ]
    )
