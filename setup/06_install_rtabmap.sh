#!/usr/bin/env bash
# RTAB-Map for ROS 2 Jazzy (needed for slam:=rtabmap). One-time.
set -e
sudo apt update
sudo apt install -y ros-jazzy-rtabmap-ros
echo "=== RTAB-Map installed: $(ls /opt/ros/jazzy/share | grep -c rtabmap) rtabmap packages ==="
