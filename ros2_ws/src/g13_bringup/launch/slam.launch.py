"""Teleop mapping: robot bringup + slam_toolbox (online async, lifecycle auto-start).

ros2 launch g13_bringup slam.launch.py
then drive with teleop_twist_keyboard, and save:
ros2 run nav2_map_server map_saver_cli -f ~/robotic_final/maps/<name>
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    share = get_package_share_directory('g13_bringup')
    robot = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        os.path.join(share, 'launch', 'robot.launch.py')))
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')),
        launch_arguments={
            'slam_params_file': os.path.join(share, 'config', 'slam_toolbox_mapping.yaml'),
            'use_sim_time': 'false',
            'autostart': 'true',
        }.items())
    # NOTE: don't wrap slam in TimerAction - it breaks slam_toolbox's lifecycle auto-activate
    # (node stays 'inactive', no map frame). slam_toolbox waits for TF/scans by itself.
    return LaunchDescription([robot, slam])
