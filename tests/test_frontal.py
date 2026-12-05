"""Tests of the 3D head-pose normalisation of the face mesh (#139).

``canonical_face`` downloads MediaPipe's face landmarker task on first use.
"""

import numpy as np
import pytest

from asd4hri.mesh import (FRONTAL_ANCHORS, MESH_LIPS, MESH_POINT_SETS, canonical_face,
                          frontalize, mesh_features)
from src.model_training.finetune_causal_shape_ava import npz_features


@pytest.fixture(scope='module')
def canonical():
    """MediaPipe's canonical face, padded to the 478 points of the mesh (irises at 0).

    Returns:
        numpy.ndarray: ``(478, 3)``.
    """
    face = canonical_face()
    assert face.shape == (468, 3)
    assert face[10, 1] < face[152, 1]           # forehead above the chin (y down)
    assert face[4, 2] < face[234, 2]            # nose tip nearer to the camera than a temple
    return np.vstack([face, np.zeros((10, 3), np.float32)])


def rotation(yaw, pitch, roll):
    """Rotation matrix from Euler angles in radians.

    Returns:
        numpy.ndarray: ``(3, 3)``.
    """
    cy, sy, cp, sp, cr, sr = (np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch),
                              np.cos(roll), np.sin(roll))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return rz @ rx @ ry


def test_frontalize_removes_rotation_scale_and_shift(canonical):
    """A posed copy of the canonical face is mapped back onto it."""
    rng = np.random.default_rng(0)
    posed = []
    for _ in range(4):
        r = rotation(*rng.uniform(-0.6, 0.6, 3))
        posed.append(canonical @ r.T * rng.uniform(5, 30) + rng.uniform(0, 500, 3))
    out = frontalize(np.stack(posed), canonical[:468])
    expected = canonical - canonical[FRONTAL_ANCHORS].mean(0)
    np.testing.assert_allclose(out[:, :468], np.broadcast_to(expected[:468], out[:, :468].shape),
                               atol=1e-3)
    np.testing.assert_allclose(frontalize(posed[0], canonical[:468]), out[0], atol=1e-5)


def test_mesh_features_shapes_and_centre(canonical):
    """Point sets and dimensions; the frontal features are centred on the 20 lip points."""
    mesh = np.stack([canonical * 10 + 100] * 3)
    for name, idx in MESH_POINT_SETS.items():
        assert mesh_features(mesh, name, 'frontal', canonical[:468]).shape == (3, len(idx), 2)
        assert mesh_features(mesh, name, 'frontal3d', canonical[:468]).shape == (3, len(idx), 3)
    x = mesh_features(mesh, 'lips20', 'frontal3d', canonical[:468])
    np.testing.assert_allclose(x.mean(1), 0, atol=1e-4)
    np.testing.assert_allclose(mesh_features(mesh, 'lips20', 'max'),
                               npz_features({'landmarks': mesh[:, MESH_LIPS, :2]}, 'LipShape'),
                               atol=1e-6)
    with pytest.raises(ValueError):
        mesh_features(mesh, 'lips40', 'roll')
    with pytest.raises(ValueError):
        npz_features({'landmarks': mesh[:, MESH_LIPS, :2]}, 'LipShape', 'frontal')
