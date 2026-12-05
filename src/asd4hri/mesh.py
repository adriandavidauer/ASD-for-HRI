"""Face mesh landmarks from MediaPipe's landmark network, run on a given face box (#139).

dlib's 68-point model on AVA's face crops carries little lip motion (#139): it runs on small
crops at native resolution with integer output and fails on turned or tilted faces. MediaPipe's
face landmark network (Face Mesh V2, the ``face_landmarks_detector.tflite`` of
``face_landmarker.task``, Apache-2.0) gives 478 sub-pixel points and is robust to pose. It
expects a face crop that is centred, rotated upright and scaled like MediaPipe's own tracking
ROI, so it is run like MediaPipe tracks a face: a first pass on the given box with some margin,
then ``refinements`` passes on the ROI from the previous landmarks (centre and size of their
bounding box times 1.5, rolled so that the eyes are level). MediaPipe's face detector is not
needed, which also keeps faces it would miss (small, blurred). In a video, ``track`` starts
from the previous frame's landmarks instead, one pass per frame, as MediaPipe's video mode.

Only TensorFlow Lite is needed (``tf.lite`` or ``ai_edge_litert``), not the ``mediapipe``
package. The network is taken from MediaPipe's own ``face_landmarker.task`` (pinned version 1),
downloaded on first use (``mesh_model_path``).
"""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# the 20 lip points in the order of dlib's points 48-67 (outer 48-59, inner 60-67)
MESH_LIPS = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
             78, 81, 13, 311, 308, 402, 14, 178]
LEFT_EYE, RIGHT_EYE = 33, 263          # outer eye corners, for the roll of the ROI
INPUT_SIDE = 256
MODEL_FILE = 'face_landmarks_detector.tflite'
MODEL_SHA256 = 'c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5'
TASK_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/'
            'float16/1/face_landmarker.task')


def mesh_model_path(models_dir=None):
    """Path of the face landmark network, downloaded from MediaPipe's model storage if missing.

    The ``.task`` file is a zip archive; only ``face_landmarks_detector.tflite`` is kept, and
    its SHA-256 is checked.

    Args:
        models_dir: Folder of the model files; None for ``src/models``.

    Returns:
        pathlib.Path: The ``.tflite`` file.

    Raises:
        RuntimeError: If the downloaded network does not have the expected hash.
    """
    folder = Path(models_dir) if models_dir else Path(__file__).absolute().parent.parent / 'models'
    path = folder / MODEL_FILE
    if path.is_file():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    task = folder / 'face_landmarker.task.part'
    urllib.request.urlretrieve(TASK_URL, task)
    try:
        with zipfile.ZipFile(task) as archive:
            data = archive.read(MODEL_FILE)
    finally:
        task.unlink(missing_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError(f'{MODEL_FILE} from {TASK_URL} has SHA-256 {digest}, '
                           f'expected {MODEL_SHA256}')
    tmp = path.with_suffix('.part')
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def _interpreter(model_path, num_threads):
    """A TFLite interpreter from ``ai_edge_litert`` or TensorFlow.

    Returns:
        The allocated interpreter.
    """
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    interpreter = Interpreter(model_path=str(model_path), num_threads=num_threads)
    interpreter.allocate_tensors()
    return interpreter


class FaceMeshLandmarks:
    """478 face mesh landmarks of the face in a given box.

    Args:
        model_path: ``face_landmarks_detector.tflite``; None for ``mesh_model_path()``.
        margin: Margin of the first crop around the square box, as a fraction of its side.
        refinements: ROI passes from the previous landmarks after the first one.
        num_threads: TFLite threads.
    """

    def __init__(self, model_path=None, margin=0.25, refinements=2, num_threads=1):
        """Load the network."""
        if model_path is None:
            model_path = mesh_model_path()
        self.interpreter = _interpreter(model_path, num_threads)
        self.input = self.interpreter.get_input_details()[0]['index']
        outputs = {d['name']: d['index'] for d in self.interpreter.get_output_details()}
        self.points_out, self.presence_out = outputs['Identity'], outputs['Identity_1']
        self.margin, self.refinements = margin, refinements
        self.last_z = None          # (478,) depth of the last pass, in image pixels

    def _run(self, image, roi_to_image):
        """Run the network on one ROI.

        Args:
            image: RGB image (uint8).
            roi_to_image: 2x3 affine map from ROI pixels (256 x 256) to image pixels.

        Returns:
            tuple: ``(points, presence)``: ``(478, 2)`` image coordinates and the face presence
            logit. The depth of the points goes to ``self.last_z``.
        """
        import cv2
        to_roi = cv2.invertAffineTransform(roi_to_image)
        roi = cv2.warpAffine(image, to_roi, (INPUT_SIDE, INPUT_SIDE), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
        self.interpreter.set_tensor(self.input, (roi.astype(np.float32) / 255.0)[None])
        self.interpreter.invoke()
        points = self.interpreter.get_tensor(self.points_out).reshape(-1, 3)
        scale = np.sqrt(abs(np.linalg.det(roi_to_image[:, :2])))
        self.last_z = (points[:, 2] * scale).astype(np.float32)
        points = points[:, :2]
        presence = float(self.interpreter.get_tensor(self.presence_out).reshape(-1)[0])
        return points @ roi_to_image[:, :2].T + roi_to_image[:, 2], presence

    @staticmethod
    def _box_roi(box, margin):
        """Affine map of the square ROI around a box (no roll).

        Args:
            box: ``(x_min, y_min, x_max, y_max)`` in image pixels.
            margin: Margin as a fraction of the longer side.

        Returns:
            numpy.ndarray: 2x3 map from ROI to image pixels.
        """
        x0, y0, x1, y1 = box
        side = max(x1 - x0, y1 - y0) * (1 + margin)
        scale = side / INPUT_SIDE
        return np.array([[scale, 0, (x0 + x1 - side) / 2], [0, scale, (y0 + y1 - side) / 2]])

    @staticmethod
    def _landmark_roi(points, scale_roi=1.5):
        """Affine map of MediaPipe's tracking ROI from landmarks (centre, size, roll).

        Args:
            points: ``(478, 2)`` image coordinates.
            scale_roi: Side of the ROI relative to the landmarks' bounding box.

        Returns:
            numpy.ndarray: 2x3 map from ROI to image pixels.
        """
        (x0, y0), (x1, y1) = points.min(0), points.max(0)
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        eye = points[RIGHT_EYE] - points[LEFT_EYE]
        angle = np.arctan2(eye[1], eye[0])
        scale = max(x1 - x0, y1 - y0) * scale_roi / INPUT_SIDE
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * scale
        shift = centre - rot @ np.array([INPUT_SIDE / 2, INPUT_SIDE / 2])
        return np.hstack([rot, shift[:, None]])

    def track(self, image, points):
        """Landmarks from the previous frame's landmarks: one pass on their ROI (video mode).

        Args:
            image: RGB image (uint8).
            points: ``(478, 2)`` landmarks of the same face in the previous frame.

        Returns:
            tuple: ``(points, presence)`` as ``__call__``.
        """
        points, presence = self._run(image, self._landmark_roi(points))
        return points.astype(np.float32), float(1.0 / (1.0 + np.exp(-presence)))

    def __call__(self, image, box):
        """Landmarks of the face in ``box``.

        Args:
            image: RGB image (uint8).
            box: ``(x_min, y_min, x_max, y_max)`` in image pixels.

        Returns:
            tuple: ``(points, presence)``: ``(478, 2)`` float32 image coordinates and the face
            presence probability of the last pass.
        """
        points, presence = self._run(image, self._box_roi(box, self.margin))
        for _ in range(self.refinements):
            points, presence = self._run(image, self._landmark_roi(points))
        return points.astype(np.float32), float(1.0 / (1.0 + np.exp(-presence)))


class MeshLipTracker:
    """The 20 mesh lip points of the faces of a video, frame by frame, tracked per face.

    A face seen in the last ``max_gap`` frames is tracked from its previous landmarks (one
    network pass, MediaPipe's video mode); a new face, or a tracked one whose landmarks left its
    box or lost the face (presence < 0.5), gets the full start on its box (``FaceMeshLandmarks``).
    The training landmarks (``extract_ava_landmarks --method mesh``) are made the same way.

    Args:
        mesh: A ``FaceMeshLandmarks``, or None to create one.
        max_gap: Frames a face may be missing and still be tracked.
    """

    def __init__(self, mesh=None, max_gap=2):
        """Keep the network and start without tracks."""
        self.mesh = FaceMeshLandmarks() if mesh is None else mesh
        self.max_gap = max_gap
        self.tracks = {}                    # key -> (frame, 478 points)
        self.full = []                      # per box of the last call: (478, 3) mesh or None

    @staticmethod
    def inside(points, box, slack=0.25):
        """Whether the centre of the landmarks lies in the box widened by ``slack``.

        Args:
            points: ``(N, 2)`` image coordinates.
            box: ``(x_min, y_min, x_max, y_max)``.
            slack: Widening as a fraction of the box size on every side.

        Returns:
            bool: True if inside.
        """
        x0, y0, x1, y1 = box
        cx, cy = np.asarray(points).mean(0)
        dx, dy = (x1 - x0) * slack, (y1 - y0) * slack
        return x0 - dx <= cx <= x1 + dx and y0 - dy <= cy <= y1 + dy

    def __call__(self, image, boxes, keys=None, frame=0):
        """Lip points of every box of one RGB frame.

        Args:
            image: RGB frame (uint8).
            boxes: ``(x_min, y_min, x_max, y_max)`` per face, in pixels.
            keys: One hashable key per box (entity ids); None for no tracking.
            frame: Frame index (increasing), for the tracking gap.

        Returns:
            tuple: ``(lips, presence)``: ``(20, 2)`` float32 points per box (None for a box
            smaller than 2 pixels) and the face presence probability per box (0 for None).
            The full meshes (``(478, 3)``: x, y and depth in image pixels) are in ``self.full``.
        """
        lips, presence, self.full = [], [], []
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            if x1 - x0 < 2 or y1 - y0 < 2:
                self.full.append(None)
                lips.append(None)
                presence.append(0.0)
                continue
            key = None if keys is None else keys[i]
            last = self.tracks.get(key)
            points = None
            if last is not None and frame - last[0] <= self.max_gap:
                points, prob = self.mesh.track(image, last[1])
                if prob < 0.5 or not self.inside(points, (x0, y0, x1, y1)):
                    points = None
            if points is None:
                points, prob = self.mesh(image, (x0, y0, x1, y1))
            if key is not None:
                self.tracks[key] = (frame, points)
            self.full.append(np.concatenate([points, self.mesh.last_z[:, None]], axis=1))
            lips.append(points[MESH_LIPS])
            presence.append(prob)
        return lips, presence

    def reset(self):
        """Forget all tracks (a new video)."""
        self.tracks = {}
