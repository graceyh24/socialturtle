#!/usr/bin/env bash
# Run alongside the robot or simulator after sourcing ROS 2 Humble.
set -euo pipefail

default_dir="${XDG_DATA_HOME:-$HOME/.local/share}/final_project/maps"
if [[ "${1:-}" == "--help" ]]; then
    printf 'Usage: %s [output-prefix] [use_sim_time]\nDefault output prefix: %s/room\n' "$0" "$default_dir"
    printf 'Clock: auto by default, or pass true for Gazebo or false for a physical robot.\n'
    exit 0
fi
prefix="${1:-$default_dir/room}"
use_sim_time="${2:-auto}"
if [[ "$use_sim_time" != auto && "$use_sim_time" != true && "$use_sim_time" != false ]]; then
    printf 'use_sim_time must be auto, true, or false.\n' >&2
    exit 2
fi
command -v ros2 >/dev/null || { printf 'Source ROS 2 Humble first.\n' >&2; exit 1; }
ros2 pkg prefix slam_toolbox >/dev/null
ros2 pkg prefix nav2_map_server >/dev/null
mkdir -p -- "$(dirname -- "$prefix")"
prefix="$(realpath -- "$prefix")"
if [[ -e "$prefix.yaml" || -e "$prefix.pgm" ]]; then
    printf 'Map files already exist at %s. Choose another output prefix.\n' "$prefix" >&2
    exit 1
fi
if [[ "$use_sim_time" == auto ]]; then
    if ros2 topic info /clock --no-daemon --spin-time 3 2>/dev/null |
        grep -Eq '^Publisher count: [1-9][0-9]*$'; then
        use_sim_time=true
    else
        use_sim_time=false
    fi
fi
printf 'Mapping on ROS domain %s with use_sim_time=%s. Saving to %s.yaml.\n' \
    "${ROS_DOMAIN_ID:-0}" "$use_sim_time" "$prefix"

save_dir="$(mktemp -d -- "$(dirname -- "$prefix")/.map-save.XXXXXX")"
staged_prefix="$save_dir/${prefix##*/}"
keep_staged=false

# Restore SIGINT for the background launcher so it can shut down its child.
env --default-signal=INT ros2 launch --noninteractive slam_toolbox \
    online_async_launch.py use_sim_time:="$use_sim_time" </dev/null &
slam_pid=$!
cleanup() {
    kill -INT "$slam_pid" 2>/dev/null || true
    wait "$slam_pid" 2>/dev/null || true
    if [[ "$keep_staged" == false ]]; then
        rm -f -- "$staged_prefix.yaml" "$staged_prefix.pgm"
        rmdir -- "$save_dir"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf '\nDrive the robot around the room with teleop in a second terminal.\n'
printf 'Return near the starting point, stop the robot, then press Enter to save the map.\n'
while IFS= read -r; do
    if ! kill -0 "$slam_pid" 2>/dev/null; then
        printf 'SLAM Toolbox stopped before saving.\n' >&2
        exit 1
    fi
    rm -f -- "$staged_prefix.yaml" "$staged_prefix.pgm"
    if ros2 run nav2_map_server map_saver_cli -t /map -f "$staged_prefix" --fmt pgm \
        --ros-args -p map_subscribe_transient_local:=true -p save_map_timeout:=20.0 &&
        [[ -s "$staged_prefix.yaml" && -s "$staged_prefix.pgm" ]]; then
        keep_staged=true
        if [[ -e "$prefix.yaml" || -e "$prefix.pgm" ]]; then
            printf 'The destination already exists. The new map is at %s.yaml.\n' \
                "$staged_prefix" >&2
            exit 1
        fi
        mv -- "$staged_prefix.pgm" "$prefix.pgm"
        mv -- "$staged_prefix.yaml" "$prefix.yaml"
        keep_staged=false
        printf 'Saved map to %s.yaml\n' "$prefix"
        exit 0
    fi
    printf 'Map save failed. SLAM is still running. Press Enter to retry or Ctrl+C to stop.\n' >&2
done
exit 1
