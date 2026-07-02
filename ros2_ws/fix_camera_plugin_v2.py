#!/usr/bin/env python3
"""
Whitespace-tolerant fix script: replaces the deprecated camera plugin
topic-name tags in turtlebot3_burger_cam/model.sdf with the correct
ROS2 <ros><remapping> syntax. Uses regex matching by tag name, so it
works regardless of indentation style (tabs/spaces) or line endings.

Run this ONCE on your own machine:
    python3 fix_camera_plugin_v2.py /home/tianpeng/Grace/ros2_ws/src/simulations/models/turtlebot3_burger_cam/model.sdf
"""
import re
import sys


DEPRECATED_TAGS = [
    'image_topic_name',
    'camera_info_topic_name',
    'depth_image_topic_name',
    'depth_image_camera_info_topic_name',
    'point_cloud_topic_name',
]

ROS_BLOCK = (
    '\n          <ros>\n'
    '            <remapping>camera/image_raw:=camera/color/image_raw</remapping>\n'
    '            <remapping>camera/camera_info:=camera/color/camera_info</remapping>\n'
    '          </ros>'
)

PLUGIN_OPEN_RE = re.compile(
    r'(<plugin\s+name="gazebo_ros_camera"\s+filename="libgazebo_ros_camera\.so"\s*>)',
    re.DOTALL
)


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 fix_camera_plugin_v2.py <path to model.sdf>")
        sys.exit(1)

    path = sys.argv[1]
    with open(path, 'r', newline='') as f:
        content = f.read()

    if not PLUGIN_OPEN_RE.search(content):
        print("ERROR: could not find the <plugin name=\"gazebo_ros_camera\" "
              "filename=\"libgazebo_ros_camera.so\"> opening tag at all.")
        print("Paste the output of:")
        print('  grep -n "gazebo_ros_camera" <path to model.sdf>')
        print("so we can see the exact tag as it appears in your file.")
        sys.exit(1)

    backup_path = path + '.bak'
    with open(backup_path, 'w', newline='') as f:
        f.write(content)
    print(f"Backup of original file saved to: {backup_path}")

    # Insert the <ros><remapping> block right after the plugin's opening tag
    new_content = PLUGIN_OPEN_RE.sub(lambda m: m.group(1) + ROS_BLOCK, content, count=1)

    # Remove each deprecated tag line, regardless of leading whitespace or line endings
    removed_any = False
    for tag in DEPRECATED_TAGS:
        pattern = re.compile(rf'^[ \t]*<{tag}>.*?</{tag}>\r?\n', re.MULTILINE)
        if pattern.search(new_content):
            removed_any = True
        new_content = pattern.sub('', new_content)

    if not removed_any:
        print("WARNING: none of the deprecated tag lines were found/removed.")
        print("The <ros><remapping> block was still inserted, but check the")
        print("file manually to confirm the old tags are gone.")

    with open(path, 'w', newline='') as f:
        f.write(new_content)

    print(f"Successfully updated: {path}")
    print("Now run: colcon build --packages-select simulations")


if __name__ == '__main__':
    main()
