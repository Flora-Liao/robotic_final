#!/usr/bin/env bash
# Install ROS deps for urg_node2 + OrbbecSDK_ROS2, and Orbbec udev rules.
set -e
source ~/robotic_final/ros_env.sh
cd ~/robotic_final/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
sudo apt install -y ros-jazzy-foxglove-bridge
sudo bash src/OrbbecSDK_ROS2/orbbec_camera/scripts/install_udev_rules.sh
sudo udevadm control --reload-rules && sudo udevadm trigger
echo "=== sensor deps + Orbbec udev rules done. Replug the Gemini 2 once. ==="
