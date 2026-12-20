"""Nav2 navigation on top of a running SLAM (slam.launch.py) or localization.

ros2 launch g13_bringup nav.launch.py
Global costmap uses /map from slam_toolbox; goals via RViz '2D Goal Pose' or /navigate_to_pose.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    share = get_package_share_directory('g13_bringup')
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('nav2_bringup'), 'launch', 'navigation_launch.py')),
        launch_arguments={
            'params_file': os.path.join(share, 'config', 'nav2_params.yaml'),
            'use_sim_time': 'false',
            'autostart': 'true',
            'use_composition': 'False',
        }.items())
    return LaunchDescription([nav2])
