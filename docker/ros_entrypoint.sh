#!/bin/bash
# Entrypoint of docker/Dockerfile.ros (#143): ROS, the asd4hri_ros workspace and the asd4hri venv.
set -e
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source /opt/ros_ws/install/setup.bash
export PYTHONPATH="${PYTHONPATH}:$(echo /opt/venv/lib/python3*/site-packages)"
export PATH="${PATH}:/opt/venv/bin"
exec "$@"
