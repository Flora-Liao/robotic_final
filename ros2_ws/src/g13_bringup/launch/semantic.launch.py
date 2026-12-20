"""Semantic mapping: YOLOE-26 detector (GPU, venv) + semantic object map.
Needs auto_map.launch.py running WITH the camera depth aligned to colour:
  ros2 launch g13_bringup auto_map.launch.py camera:=true
  ros2 launch g13_bringup semantic.launch.py [model:=yoloe-26m-seg.pt] [load_file:=~/robotic_final/maps/semantic_x.json]
Then:  ros2 run g13_bringup go_to.py   ->  > go to chair
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    lc = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('model', default_value='/home/aup/robotic_final/models/yoloe-26l-seg.pt'),
        DeclareLaunchArgument('device', default_value='0'),
        DeclareLaunchArgument('rate_hz', default_value='4.0'),
        DeclareLaunchArgument('load_file', default_value=''),
        DeclareLaunchArgument('llm', default_value='true', description='start the Qwen intent parser (go_to free text)'),
        DeclareLaunchArgument('llm_model', default_value='Qwen/Qwen3.5-4B'),
        DeclareLaunchArgument('tts', default_value='true', description='speak replies (Edge-TTS, Piper offline fallback)'),
        Node(package='g13_bringup', executable='tts_node.py', name='tts', output='screen',
             condition=IfCondition(lc('tts'))),
        Node(package='g13_bringup', executable='intent_llm_node.py', name='intent_llm', output='screen',
             parameters=[{'model': lc('llm_model')}], condition=IfCondition(lc('llm'))),
        Node(package='g13_bringup', executable='semantic_detector.py', name='semantic_detector', output='screen',
             parameters=[{'model': lc('model'), 'device': ParameterValue(lc('device'), value_type=str),
                          'rate_hz': ParameterValue(lc('rate_hz'), value_type=float)}]),
        Node(package='g13_bringup', executable='semantic_map.py', name='semantic_map', output='screen',
             parameters=[{'load_file': lc('load_file')}]),
    ])
