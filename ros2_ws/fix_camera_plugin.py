#!/usr/bin/env python3
"""
One-time fix script: replaces the deprecated camera plugin topic-name tags
in turtlebot3_burger_cam/model.sdf with the correct ROS2 <ros><remapping> syntax.

Run this ONCE on your own machine:
    python3 fix_camera_plugin.py /home/tianpeng/Grace/ros2_ws/src/simulations/models/turtlebot3_burger_cam/model.sdf
"""

import sys

OLD_BLOCK = """        <plugin
          name="gazebo_ros_camera"
          filename="libgazebo_ros_camera.so">
          <frame_name>camera_link</frame_name>
          <camera_name>camera</camera_name>
          <image_topic_name>camera/color/image_raw</image_topic_name>
          <camera_info_topic_name>camera/color/camera_info</camera_info_topic_name>
          <depth_image_topic_name>camera/depth/image_raw</depth_image_topic_name>
          <depth_image_camera_info_topic_name>camera/depth/camera_info</depth_image_camera_info_topic_name>
          <point_cloud_topic_name>camera/depth/points</point_cloud_topic_name>
          <min_depth>0.05</min_depth>
          <max_depth>10.0</max_depth>"""

NEW_BLOCK = """        <plugin
          name="gazebo_ros_camera"
          filename="libgazebo_ros_camera.so">
          <ros>
            <remapping>camera/image_raw:=camera/color/image_raw</remapping>
            <remapping>camera/camera_info:=camera/color/camera_info</remapping>
          </ros>
          <frame_name>camera_link</frame_name>
          <camera_name>camera</camera_name>
          <min_depth>0.05</min_depth>
          <max_depth>10.0</max_depth>"""


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 fix_camera_plugin.py <path to model.sdf>")
        sys.exit(1)

    path = sys.argv[1]
    with open(path, "r") as f:
        content = f.read()

    if OLD_BLOCK not in content:
        print(
            "ERROR: The expected old plugin block was not found verbatim in this file."
        )
        print("No changes were made. Check for whitespace/indentation differences")
        print(
            "and edit the file manually using the printed OLD_BLOCK/NEW_BLOCK above as a reference."
        )
        sys.exit(1)

    new_content = content.replace(OLD_BLOCK, NEW_BLOCK)

    backup_path = path + ".bak"
    with open(backup_path, "w") as f:
        f.write(content)
    print(f"Backup of original file saved to: {backup_path}")

    with open(path, "w") as f:
        f.write(new_content)
    print(f"Successfully updated: {path}")
    print("Now run: colcon build --packages-select simulations")


if __name__ == "__main__":
    main()
