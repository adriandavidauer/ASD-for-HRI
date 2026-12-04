"""The ROS-independent part of the ASD node (#142): audio conversion, timing and results.

Kept free of ROS imports so it can be tested with plain pytest.
"""

import numpy as np

SAMPLE_RATE = 16000


def pcm_to_mono16k(data, sample_rate=SAMPLE_RATE, channels=1):
    """Convert interleaved little-endian int16 PCM to int16 mono at 16 kHz.

    Args:
        data: Raw bytes (``audio_common_msgs/AudioData.data``).
        sample_rate: Sample rate of ``data``.
        channels: Interleaved channels in ``data``; they are averaged.

    Returns:
        numpy.ndarray: int16 samples at 16 kHz.
    """
    samples = np.frombuffer(bytes(data), dtype='<i2')
    if channels > 1:
        samples = samples[:len(samples) // channels * channels].reshape(-1, channels)
        samples = samples.astype(np.float32).mean(axis=1)
    samples = samples.astype(np.float32)
    if sample_rate != SAMPLE_RATE and len(samples):
        n = int(round(len(samples) * SAMPLE_RATE / sample_rate))
        samples = np.interp(np.arange(n) * sample_rate / SAMPLE_RATE, np.arange(len(samples)),
                            samples)
    return np.clip(np.round(samples), -32768, 32767).astype(np.int16)


class AsdCore:
    """Runs ``asd4hri.asd.ASD`` on live frames and audio chunks.

    The audio stream's clock starts at its first sample: the time of the first chunk minus its
    duration (an ``AudioData`` message has no stamp, so the arrival time is used). A frame's
    timestamp for the audio gate is its stamp minus that start.

    Args:
        pipeline: An ``ASD`` instance, or None to build one from ``asd_kwargs``.
        **asd_kwargs: Arguments of ``ASD`` (architecture, detector, audio_gate, ...).
    """

    def __init__(self, pipeline=None, **asd_kwargs):
        """Create or keep the pipeline."""
        if pipeline is None:
            from asd4hri.asd import ASD
            pipeline = ASD(**asd_kwargs)
        self.pipeline = pipeline
        self.audio_start = None
        self.samples = 0

    @property
    def uses_audio(self):
        """Whether audio chunks are used (an audio gate is set).

        Returns:
            bool: True if ``add_audio`` should be called.
        """
        return getattr(self.pipeline, 'vad', None) is not None

    def add_audio(self, samples, arrival_s):
        """Append one chunk of 16 kHz mono audio.

        Args:
            samples: int16 samples (``pcm_to_mono16k``).
            arrival_s: Time the chunk arrived (or the stamp of its last sample), in seconds.
        """
        if not self.uses_audio or not len(samples):
            return
        if self.audio_start is None:
            self.audio_start = arrival_s - len(samples) / SAMPLE_RATE
        self.pipeline.extend_audio(samples)
        self.samples += len(samples)

    def process(self, image, stamp_s):
        """Classify the faces of one RGB frame.

        Args:
            image: RGB image ``(height, width, 3)`` uint8.
            stamp_s: Time of the frame in seconds (its header stamp).

        Returns:
            tuple: ``(faces, image)``. ``faces``: one dict per face with ``box``
            ``(x_min, y_min, x_max, y_max)`` in pixels, ``score`` (speaking probability, -1
            before the first prediction), ``speaking`` (bool) and ``label``. ``image``: the
            annotated image if the pipeline draws, else the input.
        """
        timestamp = None
        if self.uses_audio and self.audio_start is not None:
            timestamp = max(0.0, stamp_s - self.audio_start)
        out = self.pipeline(image, timestamp=timestamp)
        faces = []
        for box in out['boxes2D']:
            score = -1.0 if box.score is None else float(box.score)
            threshold = getattr(self.pipeline, 'decision_threshold', 0.5)
            faces.append({'box': tuple(float(v) for v in box.coordinates), 'score': score,
                          'speaking': score > threshold, 'label': box.class_name})
        return faces, out['image']
