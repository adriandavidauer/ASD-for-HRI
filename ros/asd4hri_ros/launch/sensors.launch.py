"""Camera, microphone and the asd4hri node in one launch (used by the Docker image, #143).

Starts ``v4l2_camera`` (``/image_raw``, RGB) and ``audio_capture`` (``/audio``, 16 kHz mono
S16LE PCM) and the node of ``asd4hri.launch.py`` on these topics. The drivers are dependencies
of the package (``rosdep install`` brings them); ``asd4hri.launch.py`` alone does not need them.

Arguments: ``video_device`` (``/dev/video0``), ``image_width``/``image_height`` (640x480),
``audio_device`` (ALSA device, empty for the default), ``params`` (parameter file of the node).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Build the launch description.

    Returns:
        LaunchDescription: The two drivers and the node.
    """
    share = get_package_share_directory('asd4hri_ros')
    size = [LaunchConfiguration('image_width'), LaunchConfiguration('image_height')]
    return LaunchDescription([
        DeclareLaunchArgument('video_device', default_value='/dev/video0'),
        DeclareLaunchArgument('image_width', default_value='640'),
        DeclareLaunchArgument('image_height', default_value='480'),
        DeclareLaunchArgument('audio_device', default_value=''),
        DeclareLaunchArgument('params',
                              default_value=os.path.join(share, 'config', 'params.yaml')),
        Node(package='v4l2_camera', executable='v4l2_camera_node', name='camera',
             parameters=[{'video_device': LaunchConfiguration('video_device'),
                          'image_size': size, 'output_encoding': 'rgb8'}]),
        Node(package='audio_capture', executable='audio_capture_node', name='microphone',
             parameters=[{'format': 'wave', 'channels': 1, 'sample_rate': 16000,
                          'sample_format': 'S16LE', 'device': LaunchConfiguration('audio_device')}]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'asd4hri.launch.py')),
            launch_arguments={'image': '/image_raw', 'audio': '/audio',
                              'params': LaunchConfiguration('params')}.items()),
    ])
