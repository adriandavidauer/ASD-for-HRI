"""Tests of the learned frame gate's inputs (#139)."""

from pathlib import Path

import numpy as np

from src.model_training.train_frame_gate import build_gate, frame_sequences


def test_frame_sequences_pool_the_faces_of_each_frame(tmp_path):
    """Mean and max over the faces, face count, the frame's audio and 'any face speaks'."""
    np.savez(tmp_path / 'v.npz', frame=np.array([10, 11]), features=np.array([[1.], [2.]]))
    data = {'states': np.array([[1., .2], [3., .8], [5., .1]], np.float32),
            'video': np.array([0, 0, 0]), 'frame': np.array([10, 10, 11]),
            'label': np.array([0, 1, 0])}
    ((frames, x, y),) = frame_sequences(data, tmp_path, [Path('v.npz')])
    np.testing.assert_array_equal(frames, [10, 11])
    np.testing.assert_allclose(x[0], [2., .5, 3., .8, np.log1p(1), 1.])
    np.testing.assert_allclose(x[1], [5., .1, 5., .1, 0., 2.])
    np.testing.assert_array_equal(y, [1., 0.])
    assert build_gate(x.shape[1]).predict(x[None], verbose=0).shape == (1, 2, 1)
