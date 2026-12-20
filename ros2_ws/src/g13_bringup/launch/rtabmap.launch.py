"""RTAB-Map SLAM for the Scout Mini: wheel odometry (TF odom->base_link) + URG lidar (/scan) + Gemini 2 RGB-D.

Publishes the 2D occupancy grid on /map (from the lidar, like slam_toolbox) and map->odom, so Nav2, explore_lite,
explore_supervisor and go_to work unchanged.

  mode:=mapping       (default) new database, --delete_db_on_start
  mode:=localization  load database db:=..., no new nodes; relocalises visually from anywhere on the map
  db:=~/robotic_final/maps/rtab_<time>.db
  use_sim_time:=true  for bag replay
Install once: bash ~/robotic_final/setup/06_install_rtabmap.sh
"""
import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

# 2D lidar + wheel odom + RGB-D: ICP-refined links in 2D, visual loop closures, grid from the lidar.
COMMON = ('--Reg/Strategy 1 --Reg/Force3DoF true --RGBD/NeighborLinkRefining true --RGBD/ProximityBySpace true '
          '--RGBD/LinearUpdate 0.1 --RGBD/AngularUpdate 0.1 '
          '--Grid/Sensor 0 --Grid/RangeMax 5.0 --Grid/CellSize 0.05 --Grid/RayTracing true '
          '--Icp/VoxelSize 0.05 --Icp/MaxCorrespondenceDistance 0.1 --Icp/PointToPlane false '
          '--Vis/MinInliers 15 --Mem/NotLinkedNodesKept false --Optimizer/GravitySigma 0')


def setup(context):
    mode = LaunchConfiguration('mode').perform(context)
    db = os.path.expanduser(LaunchConfiguration('db').perform(context) or
                            f'~/robotic_final/maps/rtab_{time.strftime("%Y%m%d_%H%M%S")}.db')
    loc = mode == 'localization'
    if loc and not os.path.exists(db):
        raise RuntimeError(f'localization needs an existing database: {db}')
    os.makedirs(os.path.dirname(db), exist_ok=True)
    print(f'[rtabmap] mode={mode} database={db}')
    args = COMMON + (' --Mem/IncrementalMemory false --Mem/InitWMWithAllNodes true' if loc else ' --delete_db_on_start')
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('rtabmap_launch'), 'launch', 'rtabmap.launch.py')),
        launch_arguments={
            'use_sim_time': LaunchConfiguration('use_sim_time').perform(context),
            'localization': 'true' if loc else 'false',
            'database_path': db,
            'rtabmap_args': args,
            'frame_id': 'base_link', 'odom_frame_id': 'odom', 'map_frame_id': 'map',
            'map_topic': '/map',                          # absolute: same topic as slam_toolbox
            'visual_odometry': 'false', 'icp_odometry': 'false',   # use the wheel odometry TF
            'rgb_topic': '/camera/color/image_raw',
            'depth_topic': '/camera/depth/image_raw',      # aligned to colour (320x240 = 640x480 / 2)
            'camera_info_topic': '/camera/color/camera_info',
            'subscribe_scan': 'true', 'scan_topic': '/scan',
            'approx_sync': 'true', 'approx_sync_max_interval': '0.05',
            'qos': '2',                                    # best effort: matches the camera's SENSOR_DATA QoS
            'rtabmap_viz': 'false', 'rviz': 'false',
        }.items())]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='mapping', description='mapping | localization'),
        DeclareLaunchArgument('db', default_value='', description='database path (default maps/rtab_<time>.db)'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        OpaqueFunction(function=setup),
    ])
