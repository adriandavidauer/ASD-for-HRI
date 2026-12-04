"""Tests of the ROS-free part of the asd4hri node (#142); they need numpy only."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asd4hri_ros.core import AsdCore, pcm_to_mono16k  # noqa: E402


class FakePipeline:
    """Records the calls an ``ASD`` would get and returns two faces."""

    decision_threshold = 0.5

    def __init__(self, vad=True):
        """Start without audio."""
        self.vad = object() if vad else None
        self.audio = []
        self.timestamps = []

    def extend_audio(self, samples):
        """Keep the samples."""
        self.audio.append(samples)

    def __call__(self, image, timestamp=None):
        """Return one speaking and one not yet scored face."""
        self.timestamps.append(timestamp)
        boxes = [SimpleNamespace(coordinates=(1, 2, 11, 22), score=0.8, class_name='speaking'),
                 SimpleNamespace(coordinates=(5, 5, 9, 9), score=None, class_name='')]
        return {'boxes2D': boxes, 'image': image}


def test_pcm_mono_16k_passes_through():
    """16 kHz mono stays as it is."""
    x = np.array([0, 1000, -1000, 32767], dtype='<i2')
    np.testing.assert_array_equal(pcm_to_mono16k(x.tobytes()), x)


def test_pcm_stereo_is_averaged_and_resampled():
    """Stereo 48 kHz becomes a third as many mono samples."""
    left = np.full(4800, 1000, dtype='<i2')
    right = np.full(4800, 3000, dtype='<i2')
    data = np.stack([left, right], axis=1).ravel().tobytes()
    out = pcm_to_mono16k(data, sample_rate=48000, channels=2)
    assert out.dtype == np.int16 and len(out) == 1600
    assert np.all(out == 2000)


def test_frame_time_is_relative_to_the_first_audio_sample():
    """The first chunk sets the audio clock; frames get their stamp minus its start."""
    pipeline = FakePipeline()
    core = AsdCore(pipeline)
    core.process(np.zeros((4, 4, 3), np.uint8), 99.0)
    assert pipeline.timestamps == [None]           # no audio yet
    core.add_audio(np.zeros(1600, np.int16), arrival_s=100.1)   # 0.1 s, so audio starts at 100
    core.add_audio(np.zeros(1600, np.int16), arrival_s=100.2)
    assert core.audio_start == 100.0 and core.samples == 3200
    faces, _ = core.process(np.zeros((4, 4, 3), np.uint8), 100.15)
    assert abs(pipeline.timestamps[-1] - 0.15) < 1e-9
    assert faces[0] == {'box': (1.0, 2.0, 11.0, 22.0), 'score': 0.8, 'speaking': True,
                        'label': 'speaking'}
    assert faces[1]['score'] == -1.0 and not faces[1]['speaking']


def test_vision_only_ignores_audio():
    """Without an audio gate no audio is passed on and frames get no timestamp."""
    pipeline = FakePipeline(vad=False)
    core = AsdCore(pipeline)
    assert not core.uses_audio
    core.add_audio(np.zeros(160, np.int16), 1.0)
    core.process(np.zeros((4, 4, 3), np.uint8), 2.0)
    assert pipeline.audio == [] and pipeline.timestamps == [None]


def test_image_encodings_become_rgb():
    """bgr8 with row padding, rgba8 and mono8 all give the same RGB pixels; and back."""
    from asd4hri_ros.core import image_to_rgb, rgb_to_image_fields
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    bgr = np.concatenate([rgb[:, :, ::-1].reshape(2, 9), np.zeros((2, 3), np.uint8)], axis=1)
    np.testing.assert_array_equal(image_to_rgb(2, 3, 'bgr8', 12, bgr.tobytes()), rgb)
    rgba = np.concatenate([rgb, np.full((2, 3, 1), 255, np.uint8)], axis=2)
    np.testing.assert_array_equal(image_to_rgb(2, 3, 'rgba8', 12, rgba.tobytes()), rgb)
    mono = image_to_rgb(1, 2, 'mono8', 2, bytes([7, 9]))
    assert mono.shape == (1, 2, 3) and mono[0, 1].tolist() == [9, 9, 9]
    f = rgb_to_image_fields(rgb)
    np.testing.assert_array_equal(image_to_rgb(f['height'], f['width'], f['encoding'], f['step'],
                                               f['data']), rgb)
    import pytest
    with pytest.raises(ValueError):
        image_to_rgb(1, 1, '16UC1', 2, bytes(2))
