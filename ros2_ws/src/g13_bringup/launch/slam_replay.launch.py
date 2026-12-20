"""Re-run a SLAM OFFLINE on a recorded bag (same data for both methods -> fair comparison). No robot needed.

ros2 launch g13_bringup slam_replay.launch.py bag:=~/robotic_final/bags/explore_<time>_toolbox slam:=toolbox
ros2 launch g13_bringup slam_replay.launch.py bag:=~/robotic_final/bags/explore_<time>_toolbox slam:=rtabmap
When the bag finishes, the map is saved to ~/robotic_final/maps/replay_<slam>_<bagname>.{pgm,yaml} (and .db for rtabmap).
Then compare:  /usr/bin/python3 ~/robotic_final/tools/compare_maps.py maps/replay_toolbox_X.yaml maps/replay_rtabmap_X.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def setup(context):
    share = get_package_share_directory('g13_bringup')
    bag = os.path.expanduser(LaunchConfiguration('bag').perform(context)).rstrip('/')
    slam = LaunchConfiguration('slam').perform(context)
    rate = LaunchConfiguration('rate').perform(context)
    if not os.path.isdir(bag):
        raise RuntimeError(f'bag folder not found: {bag}')
    name = os.path.basename(bag)
    out = os.path.expanduser(f'~/robotic_final/maps/replay_{slam}_{name}')

    def inc(path, **args):
        return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=args.items())

    if slam == 'toolbox':
        slam_act = inc(os.path.join(get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py'),
                       slam_params_file=os.path.join(share, 'config', 'slam_toolbox_mapping.yaml'),
                       use_sim_time='true', autostart='true')
    elif slam == 'rtabmap':
        slam_act = inc(os.path.join(share, 'launch', 'rtabmap.launch.py'), mode='mapping', db=out + '.db',
                       use_sim_time='true')
    else:
        raise RuntimeError('slam:= toolbox | rtabmap')

    play = ExecuteProcess(cmd=['ros2', 'bag', 'play', bag, '--clock', '-r', rate], output='screen')
    save = ExecuteProcess(cmd=['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', out,
                               '--ros-args', '-p', 'use_sim_time:=true', '-p', 'save_map_timeout:=20.0'],
                          output='screen')
    print(f'[replay] {slam} on {bag} -> {out}.yaml')
    return [
        slam_act,
        TimerAction(period=8.0, actions=[play]),             # let the SLAM node come up before data flows
        RegisterEventHandler(OnProcessExit(target_action=play, on_exit=[TimerAction(period=3.0, actions=[save])])),
        RegisterEventHandler(OnProcessExit(target_action=save, on_exit=[EmitEvent(event=Shutdown(reason='map saved'))])),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('bag', description='rosbag folder recorded with auto_map record:=true'),
        DeclareLaunchArgument('slam', default_value='toolbox', description='toolbox | rtabmap'),
        DeclareLaunchArgument('rate', default_value='1.0', description='playback speed'),
        OpaqueFunction(function=setup),
    ])
