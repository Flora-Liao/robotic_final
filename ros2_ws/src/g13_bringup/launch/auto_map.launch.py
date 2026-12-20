"""Everything for mapping/navigation in one terminal:
base + lidar + self-filter + Gemini 2 depth + SLAM + Nav2 + Foxglove.

ros2 launch g13_bringup auto_map.launch.py                         # slam_toolbox, lidar only
ros2 launch g13_bringup auto_map.launch.py camera:=true            # + depth obstacles
ros2 launch g13_bringup auto_map.launch.py slam:=rtabmap           # RTAB-Map (needs the camera; turned on automatically)
ros2 launch g13_bringup auto_map.launch.py record:=true            # also record a rosbag for offline SLAM comparison
Then in another terminal: ~/robotic_final/explore.sh   (q = stop, go home, save map)
"""
import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

# what slam_replay.launch.py needs to re-run either SLAM offline
RECORD_TOPICS = ['/scan', '/scan_raw', '/odom', '/tf', '/tf_static', '/depth_scan',
                 '/camera/color/image_raw', '/camera/color/camera_info', '/camera/depth/image_raw']


def setup(context):
    share = get_package_share_directory('g13_bringup')
    slam = LaunchConfiguration('slam').perform(context)
    camera = LaunchConfiguration('camera').perform(context).lower() == 'true' or slam == 'rtabmap'
    record = LaunchConfiguration('record').perform(context).lower() == 'true'
    if slam not in ('toolbox', 'rtabmap'):
        raise RuntimeError(f'slam:={slam} must be toolbox or rtabmap')

    def inc(path, **args):
        return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=args.items())

    acts = [inc(os.path.join(share, 'launch', 'robot.launch.py'))]
    if camera:
        acts.append(inc(os.path.join(share, 'launch', 'camera.launch.py')))
    stamp = time.strftime('%Y%m%d_%H%M%S')
    if slam == 'toolbox':
        acts.append(inc(os.path.join(get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py'),
                        slam_params_file=os.path.join(share, 'config', 'slam_toolbox_mapping.yaml'),
                        use_sim_time='false', autostart='true'))
    else:
        acts.append(inc(os.path.join(share, 'launch', 'rtabmap.launch.py'), mode='mapping',
                        db=os.path.expanduser(f'~/robotic_final/maps/rtab_{stamp}.db')))
    acts.append(inc(os.path.join(share, 'launch', 'nav.launch.py')))
    if record:
        bag = os.path.expanduser(f'~/robotic_final/bags/explore_{stamp}_{slam}')
        os.makedirs(os.path.dirname(bag), exist_ok=True)
        topics = RECORD_TOPICS if camera else [t for t in RECORD_TOPICS if not t.startswith('/camera')]
        acts.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-s', 'mcap', '--storage-preset-profile', 'zstd_fast', '-o', bag] + topics,
            output='screen'))
        print(f'[auto_map] recording rosbag -> {bag}')
    print(f'[auto_map] slam={slam} camera={camera} record={record}')
    return acts


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('slam', default_value='toolbox', description='toolbox | rtabmap'),
        DeclareLaunchArgument('camera', default_value='false', description='Gemini 2 depth (forced on for rtabmap)'),
        DeclareLaunchArgument('record', default_value='false', description='record a rosbag for offline comparison'),
        OpaqueFunction(function=setup),
    ])
