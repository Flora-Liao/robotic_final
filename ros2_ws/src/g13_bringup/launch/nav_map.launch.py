"""Navigate on a SAVED map (no new mapping): base + lidar + camera + slam_toolbox localization + Nav2 + Foxglove.

ros2 launch g13_bringup nav_map.launch.py map:=~/robotic_final/maps/auto_20261210_181559
ros2 launch g13_bringup nav_map.launch.py slam:=rtabmap map:=~/robotic_final/maps/rtab_<time>.db   (relocalises anywhere)
  - map: path WITHOUT extension; needs <map>.posegraph + <map>.data (saved automatically by explore.sh)
  - start the robot where that mapping run started (same spot + heading), or set the pose in Foxglove
    (3D panel -> 'Publish pose estimate' -> /initialpose)
Then: ros2 launch g13_bringup semantic.launch.py   and   ros2 run g13_bringup go_to.py
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def slam_localization(context):
    share = get_package_share_directory('g13_bringup')
    mp = os.path.expanduser(LaunchConfiguration('map').perform(context))
    if LaunchConfiguration('slam').perform(context) == 'rtabmap':
        db = mp if mp.endswith('.db') else mp + '.db'
        return [IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'rtabmap.launch.py')),
            launch_arguments={'mode': 'localization', 'db': db}.items())]
    for ext in ('.posegraph', '.data'):
        if not os.path.exists(mp + ext):
            raise RuntimeError(f'missing {mp + ext} (pass map:= without extension)')
    p = yaml.safe_load(open(os.path.join(share, 'config', 'slam_toolbox_localization.yaml')))
    r = p['slam_toolbox']['ros__parameters']
    r['map_file_name'] = mp
    r['map_start_pose'] = [float(LaunchConfiguration(k).perform(context)) for k in ('x', 'y', 'yaw')]
    tmp = tempfile.NamedTemporaryFile('w', suffix='_slam_loc.yaml', delete=False)
    yaml.safe_dump(p, tmp)
    tmp.close()
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('slam_toolbox'), 'launch', 'localization_launch.py')),
        launch_arguments={'slam_params_file': tmp.name, 'use_sim_time': 'false', 'autostart': 'true'}.items())]


def generate_launch_description():
    share = get_package_share_directory('g13_bringup')

    def inc(f, **kw):
        return IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(share, 'launch', f)), **kw)

    return LaunchDescription([
        DeclareLaunchArgument('map', default_value='~/robotic_final/maps/auto_20261210_181559'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('camera', default_value='true'),
        DeclareLaunchArgument('slam', default_value='toolbox',
                              description='toolbox (map = posegraph path) | rtabmap (map = .db path)'),
        inc('robot.launch.py'),
        inc('camera.launch.py', condition=IfCondition(LaunchConfiguration('camera'))),
        OpaqueFunction(function=slam_localization),
        inc('nav.launch.py'),
    ])
