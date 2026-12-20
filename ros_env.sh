# Usage: source ~/robotic_final/ros_env.sh
# Leaves conda (ROS must use system /usr/bin/python3), then loads ROS 2 Jazzy + our workspace.
if [ -n "${CONDA_PREFIX:-}" ]; then
  conda deactivate 2>/dev/null || true; conda deactivate 2>/dev/null || true
fi
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v -E 'miniforge|conda' | paste -sd:)
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL PYTHONPATH
source /opt/ros/jazzy/setup.bash
[ -f ~/robotic_final/ros2_ws/install/setup.bash ] && source ~/robotic_final/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=13
echo "ROS $ROS_DISTRO ready (python: $(which python3), ROS_DOMAIN_ID=$ROS_DOMAIN_ID)"
