"""Autonomous exploration: explore_lite (frontiers) + explore_supervisor (decides 'done', returns home, saves map).
Needs auto_map.launch.py already running.

ros2 launch g13_bringup explore.launch.py
Commands:  ros2 topic pub --once /explore_supervisor/cmd std_msgs/msg/String "{data: home}"   # home|pause|resume|save
State:     ros2 topic echo /explore_supervisor/state
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('g13_bringup')
    lc = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('max_explore_s', default_value='300.0'),  # 5 min then go home
        DeclareLaunchArgument('stagnation_window_s', default_value='90.0'),
        DeclareLaunchArgument('stagnation_min_gain_m2', default_value='0.5'),
        DeclareLaunchArgument('map_prefix', default_value='auto'),
        Node(package='explore_lite', executable='explore', name='explore_node', output='screen',
             parameters=[os.path.join(share, 'config', 'explore.yaml'), {'use_sim_time': False}]),
        Node(package='g13_bringup', executable='explore_supervisor.py', name='explore_supervisor',
             output='screen',
             parameters=[{
                 'max_explore_s': ParameterValue(lc('max_explore_s'), value_type=float),
                 'stagnation_window_s': ParameterValue(lc('stagnation_window_s'), value_type=float),
                 'stagnation_min_gain_m2': ParameterValue(lc('stagnation_min_gain_m2'), value_type=float),
                 'map_prefix': lc('map_prefix'),
             }]),
    ])
