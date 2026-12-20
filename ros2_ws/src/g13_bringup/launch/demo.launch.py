"""ONE command for the semantic-navigation demo (A + B):
saved map + localization + Nav2 + lidar + Gemini 2  +  YOLOE detector + semantic memory + Qwen intent LLM + TTS.

ros2 launch g13_bringup demo.launch.py                                   # default map (slam_toolbox, 12/10)
ros2 launch g13_bringup demo.launch.py map:=~/robotic_final/maps/auto_<time>
ros2 launch g13_bringup demo.launch.py slam:=rtabmap map:=~/robotic_final/maps/rtab_<time>.db
Wait for "intent LLM ready" (~40 s), then in another terminal:  ros2 run g13_bringup go_to.py   ->  > 我好累想休息
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    share = get_package_share_directory('g13_bringup')
    lc = LaunchConfiguration

    def inc(f, **args):
        return IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(share, 'launch', f)),
                                        launch_arguments=args.items())

    return LaunchDescription([
        DeclareLaunchArgument('map', default_value='~/robotic_final/maps/auto_20261210_181559'),
        DeclareLaunchArgument('slam', default_value='toolbox', description='toolbox | rtabmap'),
        DeclareLaunchArgument('llm', default_value='true'),
        DeclareLaunchArgument('tts', default_value='true'),
        DeclareLaunchArgument('load_file', default_value='', description='semantic memory json to start from'),
        inc('nav_map.launch.py', map=lc('map'), slam=lc('slam'), camera='true'),
        # start the GPU-heavy perception a bit later so the camera + TF are up first
        TimerAction(period=8.0, actions=[inc('semantic.launch.py', llm=lc('llm'), tts=lc('tts'),
                                             load_file=lc('load_file'))]),
    ])
