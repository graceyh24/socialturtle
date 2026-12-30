# Room exploration

Use ROS 2 Humble with SLAM Toolbox and Nav2. Build the package from the ROS workspace (`/workspace/ros2_ws` in Docker) to install the mapping script, then source the updated overlay in each terminal you use.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select final_project
source install/setup.bash
```

Start the robot or the existing `simulations camworld.launch.py` first. Mapping uses `/scan` and the `odom → base_footprint` transform.

## Save a room map

In a sourced terminal, run:

```bash
ros2 run final_project map_room.sh
```

For the physical robot, use the host-network mapping container on the robot's ROS domain. Set wall-clock time explicitly and write the files into the mounted workspace.

```bash
docker exec -it -e ROS_DOMAIN_ID=30 socialturtle-physical-mapping bash
source /opt/ros/humble/setup.bash
source /workspace/ros2_ws/install/setup.bash
ros2 run final_project map_room.sh /workspace/ros2_ws/maps/physical_room false
```

Drive around the room in a separate teleop terminal and check that RViz shows the walls and free floor on `/map`. Stop the robot and press Enter in the mapping terminal. The script saves the `.yaml` and `.pgm` together and then stops SLAM Toolbox. If saving fails, SLAM keeps running and you can press Enter to retry. Pressing Ctrl+C exits the session.

With no arguments, the script saves under `${XDG_DATA_HOME:-$HOME/.local/share}/final_project/maps` and selects the clock based on whether a `/clock` publisher is present. Use `true` to force simulation time or `false` to force wall-clock time.

## Search the saved room

```bash
ros2 launch final_project person_follower.launch.py \
  map:=/workspace/ros2_ws/maps/room.yaml
```

Set `AIS_OPENAI_DIRECT_V2_PROD_API_KEY` as for the person follower. Pass the YAML for the room you are using and keep its PGM beside it. For the recovered physical-room map, use `map:=/workspace/ros2_ws/maps/physical_room_recovered.yaml use_sim_time:=false`. In Gazebo, leave the simulation playing so `/clock`, `/odom`, and `/scan` update. The launch starts the map server, AMCL, and Nav2. Set the robot's **2D Pose Estimate** in RViz against the saved map before searching. Stop SLAM Toolbox after saving so the map server is the sole publisher on `/map` during navigation.

In a second sourced terminal on the same ROS domain, open the Nav2 RViz preset. Use `use_sim_time:=false` for a physical robot.

```bash
rviz2 -d /opt/ros/humble/share/nav2_bringup/rviz/nav2_default_view.rviz \
  --ros-args -p use_sim_time:=true
```

With the follower launch still running, click **2D Pose Estimate** and drag from the robot's current position on the map in the direction it faces. AMCL uses this estimate to publish the transform that lets Nav2 start.

For a fresh Gazebo run with the workspace's `room.yaml`, use the fixed spawn and seed AMCL directly. Start these in separate sourced terminals on the same ROS domain.

```bash
ros2 launch simulations camworld.launch.py x_pose:=-2.0 y_pose:=-0.5 yaw:=0.0
```

```bash
ros2 launch final_project person_follower.launch.py \
  map:=/workspace/ros2_ws/maps/room.yaml use_sim_time:=true \
  'initial_pose:=-2.0 -0.5 0.0'
```

Start the follower before moving the robot. The Gazebo arguments use the world frame, and `initial_pose` uses the saved map frame. The fixed obstacles in this Gazebo world and `room.yaml` align closely enough to use the same seed. For another map, enter the spawn's coordinates and heading in that map's frame. RViz displays the localized pose using the transforms AMCL publishes.

On a busy laptop, add `gui:=false` to the Gazebo launch and `image_view:=false` to the follower launch. Gazebo continues running the sensors and RViz can display the camera and coverage topics.

When using a saved map in Gazebo, the follower launch waits for each scan's timestamped transforms before forwarding it to Nav2. `/scan` remains the raw sensor topic. Add `nav_log_level:=warn` to the follower launch if you want to hide routine Nav2 startup and replanning messages while keeping warnings and errors visible.

With a localized camera and unsearched space, the person follower can explore automatically when no person is visible or when the VLM requests `EXPLORE_ROOM`. The planner uses Nav2 NavigateToPose for travel and Nav2 Spin for a viewpoint at the current position. After an autonomous viewpoint is reached, the robot stops and processes a fresh camera frame before asking the VLM again. Press **e** in the follower CLI to request manual exploration, or **s** to stop and cancel the active goal.

- `/see/room_coverage` reports searched and unsearched free-cell counts and the searched percentage.
- `/see/search_grid` shows the coverage estimate in the map frame. In RViz, use a Map display with Transient Local durability. Values are 0 for unseen floor, 50 for searched floor, 100 for blocked cells, and −1 for unknown space.
- `/think/explore_status` reports the goal number and Nav2 results such as `goal_succeeded`, `goal_aborted`, and `goal_canceled`. `complete` means the mapped free component has been searched. `no_safe_viewpoint` reports the number of cells still unseen when no available viewpoint can see them.

Coverage estimates which floor cells a camera frame could show. It uses the timestamped `camera_link` pose, a 60° horizontal field of view, a 3 m range, and occlusion by walls and unknown cells in the static map. Moving occluders are outside this estimate. Room coverage is limited to the connected mapped floor containing the robot. A mapped open doorway includes the adjoining free floor. Close the door during mapping if it defines the room boundary.

## Update the target by voice

The follower starts with an empty target description and waits for a description before requesting a target decision. It listens locally on `laptop_mic` for **hey turtlebot** while it runs. Say the phrase and then say the new target description, for example “Hey TurtleBot, follow the person in the green shirt.” You can also wait for **Speak your new target description now** in the xterm. A successful wake command replaces the previous description and starts a fresh search. The microphone keeps a short in-memory buffer so it can capture speech that immediately follows the phrase.

Customize the phrase by adding a launch argument to your usual command.

```bash
ros2 launch final_project person_follower.launch.py \
  map:=/workspace/ros2_ws/maps/room.yaml \
  'wake_phrase:=hey Beatrice'
```

Set `wake_phrase:=off` to disable wake commands. During an `ASK_CLARIFICATION` prompt, wait for **Speak now** and answer directly. That reply adds to the current description. The **s** key still holds the robot stopped until you explicitly resume it.

## Speak the initial target description at launch

In the sourced Docker shell, run the following with the `laptop_mic` input available and the `final_project` overlay rebuilt. On a fresh setup, install the optional Python dependencies with `python3 -m pip install 'faster-whisper>=1.1,<2' 'sounddevice>=0.5,<1'`.

```bash
target_description="$(ros2 run final_project transcribe_target)" &&
  ros2 launch final_project person_follower.launch.py \
    map:=/workspace/ros2_ws/maps/room.yaml \
    "target_description:=$target_description"
```

Speak after the prompt. Faster Whisper transcribes one five-second recording locally using `base.en`. The first run may download the model. Use `--seconds 10` for a longer description or `--device` to select another input. To review the text before starting the follower, run `ros2 run final_project transcribe_target` by itself.

When the VLM assigns a visible person a confidence at or above the threshold, the follower commits to approaching that person. It reports success and clears the description once it stops at the approach distance. For a candidate below the threshold, the VLM can request an inspection stand-off between 1.6 m and 5.0 m. The planner checks LiDAR clearance, waits for the robot to stop, and then hands control back to the VLM. If the inspection stays blocked, a mapped run can move to another safe viewpoint. When the VLM cannot select one person from equally good matches, the follower pauses and shows a clarification question in the xterm. Answer after **Speak now** appears. Faster Whisper adds the reply to the description. Press **r** to retry a missed recording or **s** to stop.

If there are no matches, the follower checks remaining mapped viewpoints. Once it runs out of safe viewpoints, it reports that it found no match in the xterm, clears the description, and returns to wake-word listening. The launch arguments `clarification_mic_device`, `clarification_record_seconds`, and `clarification_whisper_model` default to `laptop_mic`, five seconds, and `base.en`.
