"""Launch the asd4hri node with ``config/params.yaml``.

Arguments: ``image`` and ``audio`` (topics to remap), ``params`` (another parameter file).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Build the launch description.

    Returns:
        LaunchDescription: The node and its arguments.
    """
    params = os.path.join(get_package_share_directory('asd4hri_ros'), 'config', 'params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('image', default_value='/image_raw'),
        DeclareLaunchArgument('audio', default_value='/audio'),
        DeclareLaunchArgument('params', default_value=params),
        Node(package='asd4hri_ros', executable='asd_node', name='asd4hri', output='screen',
             parameters=[LaunchConfiguration('params')],
             remappings=[('image', LaunchConfiguration('image')),
                         ('audio', LaunchConfiguration('audio'))]),
    ])
