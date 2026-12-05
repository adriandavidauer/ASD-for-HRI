"""The face mesh lips in the pipeline (#139): tracker, model file, ASD with landmarks='mesh'.

The network (``face_landmarks_detector.tflite``) is downloaded from MediaPipe on first use.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from paz.abstract.messages import Box2D

from asd4hri import asd as asd_module
from asd4hri.mesh import MeshLipTracker
from asd4hri.models import buildCausalFeatureLSTM

IMAGE = Path(__file__).parent / 'researcher_faces.jpeg'


@pytest.fixture(scope='module')
def image_and_box():
    """The test image and a face box found by YuNet.

    Returns:
        tuple: ``(RGB image, (x0, y0, x1, y1))``.
    """
    image = cv2.cvtColor(cv2.imread(str(IMAGE)), cv2.COLOR_BGR2RGB)
    from asd4hri.processors import FaceDetectorYN
    box = FaceDetectorYN()(image.copy())['boxes2D'][0]
    return image, tuple(float(v) for v in box.coordinates)


def test_tracker_finds_lips_in_the_box_and_tracks_them(image_and_box):
    """A new face gets the full start; in the next frame it is tracked to the same points."""
    image, box = image_and_box
    tracker = MeshLipTracker()
    calls = []
    track = tracker.mesh.track
    tracker.mesh.track = lambda *a: calls.append(1) or track(*a)
    (lips,), (presence,) = tracker(image, [box], ['a'], frame=0)
    assert lips.shape == (20, 2) and presence > 0.5
    x0, y0, x1, y1 = box
    assert np.all((lips[:, 0] > x0) & (lips[:, 0] < x1) & (lips[:, 1] > y0) & (lips[:, 1] < y1))
    (again,), _ = tracker(image, [box], ['a'], frame=1)
    assert calls == [1]
    assert np.abs(again - lips).max() < 0.05 * (x1 - x0)
    tiny, prob = tracker(image, [(0, 0, 1, 1)], ['b'], frame=2)
    assert tiny == [None] and prob == [0.0]


def test_asd_runs_a_mesh_model_file(image_and_box, tmp_path):
    """ASD with landmarks='mesh' and a roll-normalised causal model file scores every frame."""
    image, box = image_and_box
    path = str(tmp_path / 'visual.keras')
    buildCausalFeatureLSTM(20).save(path)
    pipeline = asd_module.ASD(architecture=path, landmarks='mesh', shape_normalization='roll',
                              averaging_window_size=1, profile=False)
    scores = [pipeline(image, [Box2D(box, 1.0, 'Face')], ['e'])['boxes2D'][0].score
              for _ in range(3)]
    assert all(0.0 <= s <= 1.0 for s in scores)
    detected = pipeline(image)['boxes2D']          # detector boxes, tracked by position
    assert detected and all(b.score is not None for b in detected)
    with pytest.raises(ValueError):
        asd_module.ASD(architecture='CNN2Plus1D_Light', landmarks='mesh')
