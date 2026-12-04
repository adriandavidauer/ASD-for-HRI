"""ROS 2 node for active speaker detection with asd4hri (#142).

Subscribes:
    ``image`` (``sensor_msgs/Image``): camera frames, ``rgb8``, ``bgr8``, ``rgba8``, ``bgra8`` or
        ``mono8``. Best effort with depth 1, so a slow model skips frames instead of lagging.
    ``audio`` (``audio_common_msgs/AudioData``): S16LE PCM, e.g. from ``audio_capture``; only
        used with an audio gate. Format via the parameters ``audio_sample_rate`` and
        ``audio_channels``.

Publishes:
    ``~/detections`` (``vision_msgs/Detection2DArray``): one detection per face with the frame's
        header; the hypothesis ``class_id`` is ``speaking``, ``not_speaking`` or ``unknown``
        (no prediction yet), its ``score`` the speaking probability (-1 for ``unknown``).
    ``~/active_speaker`` (``std_msgs/Bool``): whether any face speaks.
    ``~/annotated`` (``sensor_msgs/Image``): the frame with boxes and scores, if
        ``publish_annotated`` is true.

Parameters: ``architecture`` (default ``LipShapeCausal_ava``), ``detector`` (``YuNet``),
``audio_gate`` (``silero``; ``none`` for vision only), ``gate_mode``, ``decision_threshold``,
``averaging_window_size``, ``audio_sample_rate``, ``audio_channels``, ``publish_annotated``.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from .core import AsdCore, image_to_rgb, pcm_to_mono16k, rgb_to_image_fields


def _stamp_s(stamp):
    """Seconds of a ``builtin_interfaces/Time``.

    Args:
        stamp: The stamp.

    Returns:
        float: Seconds.
    """
    return stamp.sec + stamp.nanosec * 1e-9


class AsdNode(Node):
    """The ``asd4hri`` node; see the module documentation for topics and parameters."""

    def __init__(self):
        """Declare the parameters, build the pipeline and connect the topics."""
        super().__init__('asd4hri')
        from audio_common_msgs.msg import AudioData
        from sensor_msgs.msg import Image
        from std_msgs.msg import Bool
        from vision_msgs.msg import Detection2DArray

        p = {
            'architecture': 'LipShapeCausal_ava', 'detector': 'YuNet', 'audio_gate': 'silero',
            'gate_mode': 'product', 'decision_threshold': 0.5, 'averaging_window_size': 2,
            'audio_sample_rate': 16000, 'audio_channels': 1, 'publish_annotated': False,
        }
        for name, default in p.items():
            self.declare_parameter(name, default)
        get = {name: self.get_parameter(name).value for name in p}
        self.audio_format = (get['audio_sample_rate'], get['audio_channels'])
        self.core = AsdCore(
            architecture=get['architecture'], detector=get['detector'],
            audio_gate=get['audio_gate'], gate_mode=get['gate_mode'],
            decision_threshold=get['decision_threshold'],
            averaging_window_size=get['averaging_window_size'],
            annotate_output=get['publish_annotated'], profile=False)
        self.detections = self.create_publisher(Detection2DArray, '~/detections', 10)
        self.active = self.create_publisher(Bool, '~/active_speaker', 10)
        self.annotated = (self.create_publisher(Image, '~/annotated', 10)
                          if get['publish_annotated'] else None)
        self.create_subscription(Image, 'image', self.on_image, qos_profile_sensor_data)
        if self.core.uses_audio:
            self.create_subscription(AudioData, 'audio', self.on_audio, 50)
        self.get_logger().info(
            f"asd4hri: {get['architecture']} + {get['detector']}, audio gate "
            f"{get['audio_gate']}")

    def on_audio(self, msg):
        """Append one audio chunk.

        Args:
            msg: ``audio_common_msgs/AudioData``.
        """
        samples = pcm_to_mono16k(msg.data, *self.audio_format)
        self.core.add_audio(samples, _stamp_s(self.get_clock().now().to_msg()))

    def on_image(self, msg):
        """Classify the faces of one frame and publish the results.

        Args:
            msg: ``sensor_msgs/Image``.
        """
        from std_msgs.msg import Bool
        from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
        image = image_to_rgb(msg.height, msg.width, msg.encoding, msg.step, msg.data)
        faces, annotated = self.core.process(image, _stamp_s(msg.header.stamp))
        out = Detection2DArray(header=msg.header)
        for i, face in enumerate(faces):
            x0, y0, x1, y1 = face['box']
            det = Detection2D(header=msg.header, id=str(i))
            det.bbox.center.position.x = (x0 + x1) / 2
            det.bbox.center.position.y = (y0 + y1) / 2
            det.bbox.size_x, det.bbox.size_y = x1 - x0, y1 - y0
            hyp = ObjectHypothesisWithPose()
            if face['score'] < 0:
                hyp.hypothesis.class_id = 'unknown'
            else:
                hyp.hypothesis.class_id = 'speaking' if face['speaking'] else 'not_speaking'
            hyp.hypothesis.score = face['score']
            det.results.append(hyp)
            out.detections.append(det)
        self.detections.publish(out)
        self.active.publish(Bool(data=any(f['speaking'] for f in faces)))
        if self.annotated is not None:
            from sensor_msgs.msg import Image
            ann = Image(header=msg.header, **rgb_to_image_fields(annotated))
            self.annotated.publish(ann)


def main(args=None):
    """Run the node until shutdown.

    Args:
        args: ROS arguments.
    """
    rclpy.init(args=args)
    node = AsdNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
