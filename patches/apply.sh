#!/usr/bin/env bash
# Apply our fixes to the third-party packages (run once after `vcs import src < thirdparty.repos`).
set -e
cd "$(dirname "$0")/../ros2_ws/src"
git -C ugv_sdk apply ../../../patches/ugv_sdk-protocol-detector-uaf.patch     # use-after-free crash in ProtocolDetector
git -C scout_ros2 apply ../../../patches/scout_ros2-clean-shutdown.patch      # clean Ctrl+C shutdown of scout_base
git -C urg_node2 submodule update --init                                       # urg_library
touch m-explore-ros2/map_merge/COLCON_IGNORE                                   # map_merge not needed (single robot)
echo "patches applied"
