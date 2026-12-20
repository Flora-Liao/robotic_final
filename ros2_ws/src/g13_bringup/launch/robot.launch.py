"""Robot bringup: Scout Mini base + URG-04LX lidar + base_link->laser TF (+ optional Foxglove bridge).

ros2 launch g13_bringup robot.launch.py laser_x:=0.10 laser_z:=0.25
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            RegisterEventHandler)
from launch.conditions import IfCondition
from launch.events import matches_action
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition


def generate_launch_description():
    share = get_package_share_directory('g13_bringup')
    lc = LaunchConfiguration

    # Lidar mount pose relative to base_link (= top-plate centre; base_link is 0.178 m above ground).
    # v3 (2026-12-01): lowered to 28 cm above ground -> z = 0.28 - 0.178 = 0.102. x: 3 cm in front of plate edge -> 0.175 + 0.03 = 0.205.
    # v2: 41 cm, x=0.15, z=0.232.  v1: on top plate, x=0.075, z=0.57.
    args = [
        DeclareLaunchArgument('laser_x', default_value='0.205', description='lidar x [m], forward +'),
        DeclareLaunchArgument('laser_y', default_value='0.0', description='lidar y [m], left +'),
        DeclareLaunchArgument('laser_z', default_value='0.102', description='lidar z [m] above base_link'),
        DeclareLaunchArgument('laser_yaw', default_value='0.0', description='lidar yaw [rad]'),
        DeclareLaunchArgument('foxglove', default_value='true', description='start foxglove_bridge'),
        DeclareLaunchArgument('base', default_value='true',
                              description='start scout_base (false if it already runs elsewhere)'),
    ]

    scout = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
        get_package_share_directory('scout_base'), 'launch', 'scout_mini_base.launch.py')),
        condition=IfCondition(lc('base')))

    urg = LifecycleNode(
        package='urg_node2', executable='urg_node2_node', name='urg_node2', namespace='',
        output='screen', parameters=[os.path.join(share, 'config', 'urg_node2.yaml')],
        remappings=[('scan', 'scan_raw')])

    # self-hit filter: /scan_raw -> /scan (drops returns inside the robot footprint)
    scan_filter = Node(
        package='g13_bringup', executable='footprint_scan_filter.py', name='footprint_scan_filter',
        output='screen',
        parameters=[{'laser_x': ParameterValue(lc('laser_x'), value_type=float),
                     'laser_y': ParameterValue(lc('laser_y'), value_type=float),
                     'laser_yaw': ParameterValue(lc('laser_yaw'), value_type=float),
                     'half_length': 0.306, 'half_width': 0.29, 'margin': 0.0}])  # = real body (nav2 footprint v2)
    urg_configure = EmitEvent(event=ChangeState(
        lifecycle_node_matcher=matches_action(urg), transition_id=Transition.TRANSITION_CONFIGURE))
    urg_activate = RegisterEventHandler(OnStateTransition(
        target_lifecycle_node=urg, goal_state='inactive',
        entities=[EmitEvent(event=ChangeState(
            lifecycle_node_matcher=matches_action(urg),
            transition_id=Transition.TRANSITION_ACTIVATE))]))

    laser_tf = Node(
        package='tf2_ros', executable='static_transform_publisher', name='base_to_laser',
        arguments=['--x', lc('laser_x'), '--y', lc('laser_y'), '--z', lc('laser_z'),
                   '--yaw', lc('laser_yaw'), '--frame-id', 'base_link', '--child-frame-id', 'laser'])

    foxglove = Node(
        package='foxglove_bridge', executable='foxglove_bridge', name='foxglove_bridge',
        parameters=[{'port': 8765, 'address': '127.0.0.1'}],
        condition=IfCondition(lc('foxglove')))

    return LaunchDescription(args + [scout, laser_tf, urg_activate, urg, urg_configure, scan_filter, foxglove])
