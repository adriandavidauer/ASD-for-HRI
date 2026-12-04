# asd4hri_ros

ROS 2 node for real-time active speaker detection with [asd4hri](../../README.md) (#142).

## Install

asd4hri is a pip package, not a ROS package. Install it into the Python ROS uses, then build
this package in a colcon workspace:

```bash
pip install asd4hri            # or: pip install -e /path/to/ASD-for-HRI
asd4hri-download LipShapeCausal_ava YuNet   # optional: fetch the models ahead of time
sudo apt install ros-$ROS_DISTRO-vision-msgs ros-$ROS_DISTRO-audio-common-msgs
cd ~/ros2_ws/src && ln -s /path/to/ASD-for-HRI/ros/asd4hri_ros .
cd ~/ros2_ws && colcon build --packages-select asd4hri_ros && source install/setup.bash
```

## Docker

Nothing to install but Docker (amd64 or arm64, e.g. a Raspberry Pi 5):

```bash
docker compose -f docker/compose.ros.yml up      # USB camera + microphone + node
ros2 topic echo /asd4hri/detections              # on the host, or in the container
```

`docker/compose.ros.yml` starts `launch/sensors.launch.py` (`v4l2_camera` on `/dev/video0`,
`audio_capture` at 16 kHz mono, and the node) with host networking, so other ROS 2 machines in
the same `ROS_DOMAIN_ID` see the topics. For your own camera and audio topics run only the node:

```bash
docker run --rm --network host --ipc host ghcr.io/adriandavidauer/asd-for-hri-ros:main \
    ros2 launch asd4hri_ros asd4hri.launch.py image:=/camera/image_raw audio:=/audio
```

The image (`docker/Dockerfile.ros`, ROS 2 Jazzy) contains the models of the default
parameters, so it starts offline; other architectures are downloaded on first use.

## Run

```bash
ros2 launch asd4hri_ros asd4hri.launch.py image:=/camera/image_raw audio:=/audio
```

| Topic | Type | |
|---|---|---|
| `image` (in) | `sensor_msgs/Image` | camera frames (best effort, depth 1: slow models skip frames) |
| `audio` (in) | `audio_common_msgs/AudioData` | S16LE PCM, only with an audio gate |
| `~/detections` | `vision_msgs/Detection2DArray` | one detection per face; `class_id` `speaking` / `not_speaking` / `unknown`, `score` the speaking probability |
| `~/active_speaker` | `std_msgs/Bool` | whether any face speaks |
| `~/annotated` | `sensor_msgs/Image` | boxes and scores drawn, if `publish_annotated` |

Parameters are in [config/params.yaml](config/params.yaml). With `audio_gate: none` the node
is vision only and needs no audio topic.

Audio timing: `AudioData` has no stamp, so the audio clock starts at the arrival of the first
chunk minus its duration, and a frame is matched to the audio at its header stamp. Camera and
audio should therefore use the same clock (e.g. both from this machine).

## Tests

`test/test_core.py` covers the ROS-free part (audio conversion, timing, results) and needs
only numpy: `python -m pytest ros/asd4hri_ros/test`.
