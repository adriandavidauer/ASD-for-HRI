"""Tests for the landmark normalisations and the face mesh ROI maths (#139)."""

import numpy as np
import pytest

from asd4hri.mesh import FaceMeshLandmarks
from asd4hri.models import buildCausalFeatureLSTM, normalize_shape_frames, shape_features


def _lips(seed=0, n=5):
    """Random lip-like points in dlib's order 48-67, mouth corners at 48 and 54.

    Returns:
        numpy.ndarray: ``(n, 20, 2)``.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(np.pi, -np.pi, 12, endpoint=False)
    outer = np.stack([np.cos(angles) * 30, np.sin(angles) * 10], -1)
    inner = outer[[0, 2, 3, 4, 6, 8, 9, 10]] * 0.6
    base = np.concatenate([outer, inner])
    return base + rng.normal(scale=1.5, size=(n, 20, 2))


def _move(points, angle, scale, shift):
    """Rotate, scale and shift points.

    Returns:
        numpy.ndarray: The moved points.
    """
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return points @ rot.T * scale + shift


@pytest.mark.parametrize('normalization', ['roll', 'distance'])
def test_roll_and_distance_ignore_position_scale_and_head_roll(normalization):
    """Rotating, scaling and moving the face leaves the features unchanged."""
    lips = _lips()
    moved = _move(lips, 0.4, 3.0, (100, -50))
    assert np.allclose(shape_features(lips, normalization=normalization),
                       shape_features(moved, normalization=normalization), atol=1e-4)


def test_max_changes_with_head_roll_and_equals_the_old_normalisation():
    """'max' is the old per-frame normalisation, which is not roll-invariant."""
    lips = _lips()
    assert np.array_equal(shape_features(lips), normalize_shape_frames(lips))
    assert not np.allclose(shape_features(lips), shape_features(_move(lips, 0.4, 1, 0)))


def test_roll_puts_the_mouth_corners_on_a_horizontal_line_of_unit_width():
    """After 'roll' the corners 48 and 54 have the same y and are 1 apart."""
    x = shape_features(_move(_lips(), -0.7, 2, 5), normalization='roll')
    assert np.allclose(x[:, 0, 1], x[:, 6, 1], atol=1e-5)
    assert np.allclose(x[:, 6, 0] - x[:, 0, 0], 1.0, atol=1e-5)


def test_68_points_give_the_lip_features_and_distance_one_value_per_point():
    """LipShape takes points 48-67 of 68; 'distance' has one value per point."""
    face = np.random.default_rng(1).normal(size=(3, 68, 2)) * 20
    face[:, 48:68] = _lips(n=3)
    for norm in ('max', 'roll', 'distance'):
        assert np.allclose(shape_features(face, 'LipShape', norm),
                           shape_features(face[:, 48:68], 'LipShape', norm))
    assert shape_features(face, 'FaceShape', 'distance').shape == (3, 68, 1)
    with pytest.raises(ValueError):
        shape_features(_lips(), 'FaceShape')
    with pytest.raises(ValueError):
        shape_features(_lips(), normalization='nope')


def test_model_takes_one_value_per_point():
    """``point_dims=1`` builds a model for the 'distance' features."""
    model = buildCausalFeatureLSTM(20, lstm_dims=4, dense_dims=8, point_dims=1)
    x = shape_features(_lips(n=7), normalization='distance')[None]
    assert model.predict(x, verbose=0).shape == (1, 7, 1)


def test_mesh_rois_map_their_centre_and_follow_the_roll():
    """The box ROI covers the box with its margin; the landmark ROI is centred and rolled."""
    roi = FaceMeshLandmarks._box_roi((10, 20, 110, 70), margin=0.25)
    corners = np.array([[0, 0], [256, 256]]) @ roi[:, :2].T + roi[:, 2]
    assert np.allclose(corners.mean(0), (60, 45)) and np.allclose(np.ptp(corners, 0), 125)
    points = np.random.default_rng(2).uniform(0, 1, (478, 2)) * 80 + 100
    points[33], points[263] = (110, 140), (170, 140 + 60 * np.tan(0.3))
    roi = FaceMeshLandmarks._landmark_roi(points)
    centre = np.array([128, 128]) @ roi[:, :2].T + roi[:, 2]
    (x0, y0), (x1, y1) = points.min(0), points.max(0)
    assert np.allclose(centre, ((x0 + x1) / 2, (y0 + y1) / 2))
    assert np.isclose(np.arctan2(roi[1, 0], roi[0, 0]), 0.3)
