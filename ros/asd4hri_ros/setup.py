"""ament_python setup of the asd4hri_ros package (#142).

asd4hri itself is not a ROS package; install it with pip into the Python ROS uses.
"""

from glob import glob

from setuptools import setup

PACKAGE = 'asd4hri_ros'

setup(
    name=PACKAGE,
    version='0.1.0',
    packages=[PACKAGE],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + PACKAGE]),
        ('share/' + PACKAGE, ['package.xml']),
        ('share/' + PACKAGE + '/launch', glob('launch/*.py')),
        ('share/' + PACKAGE + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='ROS 2 node for real-time active speaker detection with asd4hri.',
    tests_require=['pytest'],
    entry_points={'console_scripts': ['asd_node = asd4hri_ros.node:main']},
)
