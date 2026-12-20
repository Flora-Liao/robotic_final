#!/usr/bin/env bash
# One-terminal autonomous exploration: explore_lite + supervisor with keyboard control,
# plus an automatic time-lapse recording (map, costmap, plan, frontiers) -> recordings/<time>/explore.gif
#   q = stop exploring, return home, save map    p = pause/resume    s = save map now    Ctrl+C = quit
# Needs auto_map.launch.py already running in another terminal.
source ~/robotic_final/ros_env.sh >/dev/null
REC=~/robotic_final/recordings/$(date +%Y%m%d_%H%M%S)
mkdir -p "$REC"
/usr/bin/python3 ~/robotic_final/tools/explore_recorder.py "$REC" 2 > "$REC/recorder.log" 2>&1 &
RP=$!
trap 'kill -TERM $RP 2>/dev/null; wait $RP 2>/dev/null; echo "recording: $REC/explore.gif"' EXIT
ros2 run g13_bringup explore_supervisor.py --ros-args -p spawn_explore:=true "$@"
