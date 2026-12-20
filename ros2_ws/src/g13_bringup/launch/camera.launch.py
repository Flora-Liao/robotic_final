"""Gemini 2 depth camera: Orbbec driver (depth point cloud for Nav2) + base_link -> camera_link TF.

ros2 launch g13_bringup camera.launch.py
Mount (2026-12-01): 1 cm behind plate front edge, centred, lens 65 cm above ground, level.
  -> x = 0.175 - 0.01 = 0.165, z = 0.65 - 0.178 = 0.472, pitch = 0 (positive pitch = tilted DOWN).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    lc = LaunchConfiguration
    args = [
        DeclareLaunchArgument('cam_x', default_value='0.165'),
        DeclareLaunchArgument('cam_y', default_value='0.0'),
        DeclareLaunchArgument('cam_z', default_value='0.514'),  # 2026-12-10 floor fit: lens ~0.69 m above floor
        DeclareLaunchArgument('cam_pitch', default_value='0.258', description='rad, + = tilted down; 0.258 (14.8 deg) from floor fit 2026-12-10'),
    ]
    orbbec = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('orbbec_camera'), 'launch', 'gemini2.launch.py')),
        launch_arguments={
            'camera_name': 'camera',
            'enable_point_cloud': 'false',   # depth_to_scan now uses the aligned depth image directly
            # best-effort images: a slow subscriber (e.g. Foxglove over the tunnel) must not stall the camera
            'color_qos': 'SENSOR_DATA', 'depth_qos': 'SENSOR_DATA',
            'enable_colored_point_cloud': 'false',
            'depth_registration': 'true',   # depth aligned to colour (needed by semantic_detector)
            # Y16 explicitly: the default RLE-compressed depth + the Realtek USB3 hub broke depth frames
            # (2026-12-01). Plug the camera into the Genesys USB3.1 adapter or a host port, NOT the Realtek hub.
            'depth_width': '640', 'depth_height': '400', 'depth_fps': '10', 'depth_format': 'Y16',
            'color_width': '640', 'color_height': '480', 'color_fps': '10',
            'enable_decimation_filter': 'true', 'decimation_filter_scale': '2',  # 320x200 cloud
            'enable_ir': 'false',
            'publish_tf': 'true',
        }.items())
    cam_tf = Node(
        package='tf2_ros', executable='static_transform_publisher', name='base_to_camera',
        arguments=['--x', lc('cam_x'), '--y', lc('cam_y'), '--z', lc('cam_z'),
                   '--pitch', lc('cam_pitch'), '--frame-id', 'base_link', '--child-frame-id', 'camera_link'])
    # depth cloud -> /depth_scan (nearest obstacle per bearing, 6 cm..1.2 m above floor) for Nav2
    d2s = Node(package='g13_bringup', executable='depth_to_scan.py', name='depth_to_scan', output='screen')
    return LaunchDescription(args + [orbbec, cam_tf, d2s])
