# person_follower_robot (ROS 2 Humble + Gazebo Classic)

A generic re-implementation of the pipeline described in:

> Megalingam, R. K., et al. *"Implementation of a Person Following Robot in
> ROS-gazebo platform."* 2022 ICONAT.

This version targets **ROS 2 Humble**, **Gazebo Classic (gazebo_ros_pkgs)**,
and detects **any person** (COCO "person" class) instead of one specific
"white shirt + blue jeans" individual trained via custom YOLOv3 data.

## What's different from the paper, and why

| Paper | This package | Why |
|---|---|---|
| ROS 2 (unspecified distro) | ROS 2 **Humble** | Long-term support target |
| Custom-trained YOLOv3 on one outfit | **YOLOv8n**, stock COCO weights, class 0 ("person") | Generic detection, no dataset collection/training needed |
| MakeHuman + Blender human model | Gazebo's built-in `walk.dae` actor (swappable) | No modeling pipeline required to get a moving pedestrian in-sim |
| SolidWorks-exported URDF | Hand-written `xacro` | Portable, no CAD tool dependency |
| move_base / Nav2 goal publishing | Direct reactive `cmd_vel` controller | Simpler to reason about for a single tracked target; swap in Nav2 `NavigateToPose` if you want planned paths + costmap-based obstacle avoidance |
| Gmapping + AMCL | Not included | Out of scope for pure following; add `slam_toolbox`/`nav2_amcl` if you also want mapping/localization |

## Package layout

```
person_follower_robot/
├── urdf/
│   ├── person_follower_robot.urdf.xacro     # robot geometry
│   └── person_follower_robot.gazebo.xacro   # diff-drive, lidar, depth camera plugins
├── worlds/
│   └── person_follow_world.world            # ground, 2 boxes, 1 walking person actor
├── launch/
│   └── person_follower.launch.py            # gazebo + spawn + both nodes
├── person_follower_robot/
│   ├── person_detector_node.py              # YOLOv8 person detection + depth range
│   └── follow_controller_node.py            # proportional cmd_vel controller
├── rviz/person_follower.rviz
└── package.xml / setup.py / setup.cfg
```

## Sensors (Gazebo Classic plugins)

- **LiDAR**: `libgazebo_ros_ray_sensor.so` → publishes `sensor_msgs/LaserScan` on `/scan`
- **Depth camera** (Kinect-equivalent): `libgazebo_ros_camera.so` with a `<sensor type="depth">`
  block → publishes:
  - `/camera/image_raw` (RGB)
  - `/camera/depth/image_raw` (32FC1 depth in meters)
  - `/camera/depth/camera_info`
  - `/camera/points` (PointCloud2 — same role as the paper's Fig. 4 point cloud output)

## Install

```bash
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-xacro \
                  ros-humble-robot-state-publisher ros-humble-joint-state-publisher \
                  ros-humble-cv-bridge python3-opencv
pip install ultralytics   # pulls in torch; first run auto-downloads yolov8n.pt (~6MB)
```

Then build:

```bash
cd person_follower_ws
colcon build --symlink-install
source install/setup.bash
```

## Run

```bash
ros2 launch person_follower_robot person_follower.launch.py
```

This starts Gazebo Classic with the test world (two static obstacles + one
walking person actor), spawns the robot, and starts both nodes. The robot
will detect the walking actor as a generic person, estimate its range from
the depth image, and drive toward it while holding a configurable standoff
distance (`stop_distance`, default 1.0 m).

Visualize with:
```bash
rviz2 -d install/person_follower_robot/share/person_follower_robot/rviz/person_follower.rviz
```

## Tuning knobs (ros2 param set, or edit the launch file)

- `person_detector_node.confidence_threshold` (default 0.5)
- `person_detector_node.max_track_jump_px` — how far (in pixels) the tracked
  person's centroid may jump between frames before the tracker considers it
  a different person (prevents target-swapping when a second person appears)
- `follow_controller_node.stop_distance` (default 1.0 m)
- `follow_controller_node.k_linear`, `k_angular` — proportional gains

## Known simplifications vs. a production system

- Single-target tracking is nearest-centroid, not true re-identification —
  if two people cross paths right in front of the camera, a swap is
  possible. For robust re-ID, add an appearance embedding (e.g., a small
  OSNet/ReID model) keyed off the first locked detection.
- No obstacle avoidance is wired into the controller yet, even though the
  LiDAR is publishing `/scan` — the paper used the Nav2 stack for that. For
  real obstacle avoidance, either route velocity commands through Nav2's
  `NavigateToPose`/costmap layers, or add a simple potential-field term
  using `/scan` directly in `follow_controller_node.py`.
- No SLAM/AMCL — this package is following-only, not "follow + map/localize".
