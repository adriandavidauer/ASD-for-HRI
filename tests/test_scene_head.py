"""Tests of the scene head (#139): its features, the numpy forward pass, the pipeline option."""

import numpy as np
import pytest

from asd4hri.asd import ClassifyVVAD
from asd4hri.models import SceneHead, buildCausalFeatureLSTM, scene_features
from src.model_training.train_scene_head import build_head


def test_others_mean_and_max_leave_the_face_itself_out():
    """Three faces in one frame, one alone in another frame, rows in any order."""
    states = np.array([[1., 0.9], [3., 0.1], [2., 0.5], [7., 0.2]], np.float32)
    video = np.array([0, 0, 0, 1])
    frame = np.array([5, 5, 5, 5])
    out = scene_features(states, video, frame)
    np.testing.assert_allclose(out[0, 2:4], [2.5, 0.3])       # mean of rows 1, 2
    np.testing.assert_allclose(out[0, 4:6], [3., 0.5])        # max of rows 1, 2
    np.testing.assert_allclose(out[1, 4:6], [2., 0.9])
    np.testing.assert_allclose(out[:, 6], np.log1p([2, 2, 2, 0]))
    np.testing.assert_allclose(out[3, 2:6], 0)                # alone in its frame
    np.testing.assert_allclose(out[:, :2], states)


def test_numpy_scene_head_matches_keras(tmp_path):
    """SceneHead on a saved head gives the Keras outputs, normalisation included."""
    rng = np.random.default_rng(0)
    dims = 3 * 33 + 1
    head = build_head(dims, 16, rng.normal(size=dims).astype(np.float32),
                      rng.uniform(0.5, 2, dims).astype(np.float32))
    path = tmp_path / 'scene.keras'
    head.save(path)
    states = rng.normal(size=(3, 33)).astype(np.float32)
    expected = head.predict(scene_features(states, np.zeros(3), np.zeros(3)), verbose=0)[:, 0]
    np.testing.assert_allclose(SceneHead(str(path))(states), expected, rtol=1e-4, atol=1e-5)


def test_classifier_rescores_with_a_scene_head(tmp_path):
    """A streamed causal model with a scene head scores all faces of a call jointly."""
    model = tmp_path / 'visual.keras'
    buildCausalFeatureLSTM(20).save(model)
    head = tmp_path / 'scene.keras'
    build_head(3 * 33 + 1, 8).save(head)
    vvad = ClassifyVVAD(str(model), landmarks='mesh', averaging_window_size=1,
                        scene_head=str(head))
    lips = [np.random.default_rng(k).normal(size=(20, 2)).astype(np.float32) for k in range(2)]
    scores = vvad(lips, ['a', 'b'])
    assert len(scores) == 2 and all(0.0 <= s <= 1.0 for s in scores)
    with pytest.raises(ValueError):
        ClassifyVVAD(str(model), causal_mode='window', scene_head=str(head))
