"""Tests of the scene features of ``train_scene_head`` (#139)."""

import numpy as np

from src.model_training.train_scene_head import frame_features


def test_others_mean_and_max_leave_the_face_itself_out():
    """Three faces in one frame, one alone in another frame, rows in any order."""
    states = np.array([[1., 0.9], [3., 0.1], [2., 0.5], [7., 0.2]], np.float32)
    video = np.array([0, 0, 0, 1])
    frame = np.array([5, 5, 5, 5])
    out = frame_features(states, video, frame)
    np.testing.assert_allclose(out[0, 2:4], [2.5, 0.3])       # mean of rows 1, 2
    np.testing.assert_allclose(out[0, 4:6], [3., 0.5])        # max of rows 1, 2
    np.testing.assert_allclose(out[1, 4:6], [2., 0.9])
    np.testing.assert_allclose(out[:, 6], np.log1p([2, 2, 2, 0]))
    np.testing.assert_allclose(out[3, 2:6], 0)                # alone in its frame
    np.testing.assert_allclose(out[:, :2], states)
