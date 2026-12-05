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
GEOMETRY_FILE = 'geometry_pipeline_metadata_landmarks.binarypb'
GEOMETRY_SHA256 = 'bdbcda96dfcb7da883da124aaa2c55dee49770d934f0fcc71747f8c21bdc75b4'
# rigid points for the head pose: eye corners, nose bridge and tip, forehead, temples
FRONTAL_ANCHORS = [33, 133, 362, 263, 168, 6, 197, 195, 4, 10, 151, 9, 234, 454]
# MediaPipe's lip contours (outer, then inner) and the jaw line
MESH_LIPS40 = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37,
               39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311,
               312, 13, 82, 81, 80, 191]
MESH_JAW = [132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361,
            199, 175]
MESH_POINT_SETS = {'lips20': MESH_LIPS, 'lips40': MESH_LIPS40, 'lips_jaw': MESH_LIPS40 + MESH_JAW}
TASK_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/'
            'float16/1/face_landmarker.task')


def _task_file(name, sha256, models_dir=None):
    """A file of MediaPipe's face landmarker task, downloaded and hash-checked if missing.

    The ``.task`` file is a zip archive; only the requested member is kept.

    Args:
        name: Member of the archive.
        sha256: Its expected SHA-256.
        models_dir: Folder of the model files; None for ``src/models``.

    Returns:
        pathlib.Path: The file.

    Raises:
        RuntimeError: If the downloaded file does not have the expected hash.
    """
    folder = Path(models_dir) if models_dir else Path(__file__).absolute().parent.parent / 'models'
    path = folder / name
    if path.is_file():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    task = folder / f'face_landmarker.task.{name}.part'
    urllib.request.urlretrieve(TASK_URL, task)
    try:
        with zipfile.ZipFile(task) as archive:
            data = archive.read(name)
    finally:
        task.unlink(missing_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f'{name} from {TASK_URL} has SHA-256 {digest}, expected {sha256}')
    tmp = path.with_suffix('.part')
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def mesh_model_path(models_dir=None):
    """Path of the face landmark network, downloaded from MediaPipe's model storage if missing.

    Args:
        models_dir: Folder of the model files; None for ``src/models``.

    Returns:
        pathlib.Path: The ``.tflite`` file.
    """
    return _task_file(MODEL_FILE, MODEL_SHA256, models_dir)


def _varint(data, i):
    """Decode a protobuf varint.

    Returns:
        tuple: ``(value, next index)``.
    """
    value = shift = 0
    while True:
        byte = data[i]
        i += 1
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return value, i


def canonical_face(models_dir=None):
    """MediaPipe's canonical face mesh, in image axes (x right, y down, z away from the camera).

    Read from the vertex buffer (x, y, z, u, v per vertex, in cm) of the geometry pipeline
    metadata in the task file.

    Args:
        models_dir: Folder of the model files; None for ``src/models``.

    Returns:
        numpy.ndarray: ``(468, 3)`` float32.
    """
    import struct
    data = _task_file(GEOMETRY_FILE, GEOMETRY_SHA256, models_dir).read_bytes()
    _, i = _varint(data, 0)                       # field 1: the canonical mesh message
    size, i = _varint(data, i)
    mesh, j, values = data[i:i + size], 0, []
    while j < len(mesh):
        key, j = _varint(mesh, j)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _, j = _varint(mesh, j)
        elif wire == 5:
            if field == 3:                        # vertex_buffer, unpacked floats
                values.append(struct.unpack('<f', mesh[j:j + 4])[0])
            j += 4
        elif wire == 2:
            n, j = _varint(mesh, j)
            if field == 3:                        # vertex_buffer, packed floats
                values.extend(struct.unpack(f'<{n // 4}f', mesh[j:j + n]))
            j += n
        else:
            j += 8
    vertices = np.asarray(values, np.float32).reshape(-1, 5)[:, :3]
    return vertices * np.array([1, -1, -1], np.float32)


def _similarity(m, canonical):
    """Per-frame similarity transform from meshes to the canonical face (Kabsch).

    Args:
        m: ``(N, 478, 3)`` float64 meshes.
        canonical: From ``canonical_face``.

    Returns:
        tuple: ``(mean (N, 1, 3), rotation (N, 3, 3), scale (N,))``; the aligned mesh is
        ``(m - mean) @ rotation * scale``.
    """
    target = np.asarray(canonical, np.float64)[FRONTAL_ANCHORS]
    target = target - target.mean(0)
    src = m[:, FRONTAL_ANCHORS]
    src_mean = src.mean(1, keepdims=True)
    src = src - src_mean
    u, sv, vt = np.linalg.svd(np.einsum('npi,pj->nij', src, target))
    d = np.sign(np.linalg.det(u @ vt))
    flip = np.ones((len(m), 3))
    flip[:, 2] = d
    rot = u @ (flip[:, :, None] * vt)
    scale = (sv * flip).sum(1) / (src ** 2).sum((1, 2))
    return src_mean, rot, scale


def head_pose(mesh, canonical):
    """Head pose and face size per frame, as two extra 2-D "points" for the shape models.

    Args:
        mesh: ``(N, 478, 3)`` meshes (image pixels).
        canonical: From ``canonical_face``.

    Returns:
        numpy.ndarray: ``(N, 2, 2)`` float32: ``[[yaw, pitch], [roll, log face scale]]``, the
        angles as sines from the rotation to the canonical face, the scale as log pixels per
        canonical cm minus 2.
    """
    _, rot, scale = _similarity(np.asarray(mesh, np.float64), canonical)
    out = np.stack([rot[:, 0, 2], rot[:, 2, 1], rot[:, 1, 0], -np.log(scale) - 2.0], axis=1)
    return out.reshape(-1, 2, 2).astype(np.float32)


def frontalize(mesh, canonical):
    """Remove the head pose: align every mesh to the canonical face (rotation, scale, shift).

    Fits a similarity transform per frame on the rigid points ``FRONTAL_ANCHORS`` (Kabsch) and
    applies it to all points, so the result is in the canonical face's frame and units (cm).

    Args:
        mesh: ``(N, 478, 3)`` or ``(478, 3)`` meshes (x, y and depth in image pixels).
        canonical: From ``canonical_face``.

    Returns:
        numpy.ndarray: Aligned meshes of the same shape, float32.
    """
    single = np.ndim(mesh) == 2
    m = np.asarray(mesh, np.float64)[None] if single else np.asarray(mesh, np.float64)
    src_mean, rot, scale = _similarity(m, canonical)
    out = np.einsum('npi,nij->npj', m - src_mean, rot) * scale[:, None, None]
    out = out.astype(np.float32)
    return out[0] if single else out


def mesh_features(mesh, points='lips20', normalization='frontal', canonical=None):
    """Per-frame model features from whole meshes.

    Args:
        mesh: ``(N, 478, 3)`` meshes (``MeshLipTracker.full``).
        points: Key of ``MESH_POINT_SETS``.
        normalization: 'frontal' (x, y after ``frontalize``, centred on the lips), 'frontal3d'
            (x, y, z) or one of ``asd4hri.models.NORMALIZATIONS`` on the image x, y. A suffix
            '+pose' appends ``head_pose`` as two extra points (2-D normalisations only).
        canonical: From ``canonical_face``; None to load it.

    Returns:
        numpy.ndarray: ``(N, len(points) (+ 2 with '+pose'), 2 or 3)`` float32.

    Raises:
        ValueError: For an unknown point set or normalisation.
    """
    from .models import NORMALIZATIONS, shape_features
    if normalization.endswith('+pose'):
        canonical = canonical_face() if canonical is None else canonical
        x = mesh_features(mesh, points, normalization[:-5], canonical)
        if x.shape[-1] != 2:
            raise ValueError("'+pose' needs a 2-D normalisation")
        return np.concatenate([x, head_pose(mesh, canonical)], axis=1)
    if points not in MESH_POINT_SETS:
        raise ValueError(f'points must be one of {list(MESH_POINT_SETS)}, not {points!r}')
    idx = MESH_POINT_SETS[points]
    mesh = np.asarray(mesh, np.float32)
    if normalization in ('frontal', 'frontal3d'):
        aligned = frontalize(mesh, canonical_face() if canonical is None else canonical)
        lips = aligned[:, MESH_LIPS]
        x = aligned[:, idx] - lips.mean(1, keepdims=True)
        return x if normalization == 'frontal3d' else x[..., :2].copy()
    if normalization not in NORMALIZATIONS:
        raise ValueError(f'unknown normalization {normalization!r}')
    if points == 'lips20':
        return shape_features(mesh[:, idx, :2], 'LipShape', normalization)
    if normalization != 'max':
        raise ValueError(f"point set {points!r} only supports 'max' or 'frontal*'")
    from .models import normalize_shape_frames
    return normalize_shape_frames(mesh[:, idx, :2])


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
