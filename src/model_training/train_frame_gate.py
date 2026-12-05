r"""Learned frame gate: whether a *visible* face speaks in a frame (#139).

Silero only says whether there is speech. In AVA much of the speech comes from people who are
not visible (or not annotated), and gating with Silero cannot tell these frames apart: with
a perfect "a visible face speaks" gate the per-face mesh AV model would reach ~91 instead of 80
mAP on AVA val. This gate is a small causal GRU over the frames of a video. Per frame it gets the
per-face states of a frozen per-face model pooled over the faces (mean and max), the number of
faces and the frame's audio features; its target is whether any face of the frame speaks.

The final score of a face is its (scene head) score times the gate.

Usage (from the repo root, in the image)::

    python -m src.model_training.train_frame_gate /train/mesh_runs/LipShapeAV_ava_mesh_max.keras \
        --train /train/ava_train_mesh_t:/train/ava_train_audio_mesh \
        --val /train/ava_val_mesh_t:/train/ava_val_audio_mesh /data/ava -o /train/gate \
        --scene_head /train/mesh_runs/scene/LipShapeAV_ava_mesh_max_scene_head.keras
"""

import argparse
import json
from pathlib import Path

import numpy as np

from asd4hri.models import scene_features

from .finetune_causal_shape_ava import split_videos
from .score_landmarks_ava import read_ground_truth
from .train_scene_head import official_scores, state_model, video_states


def frame_sequences(data, audio_dir, files):
    """Per video: the pooled per-frame inputs and the frame targets.

    Args:
        data: From ``video_states`` (``states``, ``video``, ``frame``, ``label``).
        audio_dir: Cached audio features (``frame``, ``features``).
        files: The landmark files (``data['video']`` indexes them).

    Returns:
        list: Per video ``(frames (T,), x (T, 2 D + 1 + audio dims), y (T,))``.
    """
    out = []
    for v in np.unique(data['video']):
        rows = np.flatnonzero(data['video'] == v)
        frames, inverse = np.unique(data['frame'][rows], return_inverse=True)
        s = data['states'][rows]
        n = np.bincount(inverse).astype(np.float32)[:, None]
        mean = np.zeros((len(frames), s.shape[1]), np.float32)
        np.add.at(mean, inverse, s)
        mean /= n
        top = np.full((len(frames), s.shape[1]), -np.inf, np.float32)
        np.maximum.at(top, inverse, s)
        y = np.zeros(len(frames), np.float32)
        np.maximum.at(y, inverse, (data['label'][rows] > 0).astype(np.float32))
        audio = np.load(Path(audio_dir) / f'{files[v].stem}.npz')
        a = audio['features'][np.minimum(np.searchsorted(audio['frame'], frames),
                                         len(audio['frame']) - 1)]
        out.append((frames, np.concatenate([mean, top, np.log1p(n - 1), a], axis=1), y))
    return out


def build_gate(dims, units=64, mean=None, std=None):
    """The causal frame gate.

    Args:
        dims: Inputs per frame.
        units: GRU units.
        mean: Input means for the normalisation (default 0).
        std: Input standard deviations (default 1).

    Returns:
        keras.Model: ``(B, T, dims)`` -> ``(B, T, 1)`` probability that a visible face speaks.
    """
    import keras
    from keras import layers
    mean = np.zeros(dims, np.float32) if mean is None else mean
    std = np.ones(dims, np.float32) if std is None else std
    x = inputs = keras.Input((None, dims))
    x = layers.Normalization(mean=mean, variance=np.square(std), name='gate_norm')(x)
    x = layers.Dense(units, activation='relu')(x)
    x = layers.GRU(units, return_sequences=True, name='gru')(x)
    return keras.Model(inputs, layers.Dense(1, activation='sigmoid')(x), name='frame_gate')


def chunks(seqs, length, rng):
    """Random training crops of ``length`` frames from the video sequences.

    Args:
        seqs: From ``frame_sequences``.
        length: Frames per crop.
        rng: numpy Generator.

    Returns:
        tuple: ``(x (N, length, dims), y (N, length, 1))``, about one crop per ``length`` frames.
    """
    xs, ys = [], []
    for _, x, y in seqs:
        for _ in range(max(1, len(x) // length)):
            start = rng.integers(0, max(1, len(x) - length + 1))
            cx, cy = x[start:start + length], y[start:start + length]
            pad = length - len(cx)
            xs.append(np.pad(cx, ((0, pad), (0, 0))))
            ys.append(np.pad(cy, (0, pad)))
    return np.stack(xs), np.stack(ys)[..., None]


def predict_gate(gate, seqs):
    """Gate per frame of whole videos.

    Args:
        gate: From ``build_gate``.
        seqs: From ``frame_sequences``.

    Returns:
        list: ``(T,)`` gate per video.
    """
    return [gate.predict(x[None], verbose=0)[0, :, 0] for _, x, _ in seqs]


def main():
    """Extract the states, train the gate, report the official val mAP with each gate."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('model', help='per-face causal .keras model (with a layer "lstm")')
    p.add_argument('--train', required=True, metavar='LANDMARKS:AUDIO')
    p.add_argument('--val', required=True, metavar='LANDMARKS:AUDIO')
    p.add_argument('ava_dir', help='AVA val: videos/ and annotations/')
    p.add_argument('-o', '--out_dir', default='.')
    p.add_argument('--normalization', default='max')
    p.add_argument('--scene_head', help='scene head .keras of train_scene_head (also report it)')
    p.add_argument('--vad_dir', help='Silero cache of score_landmarks_ava (also report gated)')
    p.add_argument('--units', type=int, default=64)
    p.add_argument('--length', type=int, default=256, help='frames per training crop')
    p.add_argument('-e', '--epochs', type=int, default=30)
    p.add_argument('-s', '--seed', type=int, default=42)
    args = p.parse_args()

    import keras
    from sklearn.metrics import average_precision_score

    import asd4hri.models  # noqa: F401  (registers the custom layers)
    from asd4hri.models import SceneHead
    from src.experiments.stats import official_map
    keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    states = state_model(keras.models.load_model(args.model))

    def load(spec):
        lm, audio = spec.split(':', 1)
        files = sorted(f for f in Path(lm).glob('*.npz') if '.part' not in f.name)
        data = video_states(states, files, audio, args.normalization)
        return files, data, frame_sequences(data, audio, files)

    train_files, _, train_seqs = load(args.train)
    _, held_files = split_videos(train_files)
    held = {train_files.index(f) for f in held_files}
    fit = [s for v, s in enumerate(train_seqs) if v not in held]
    hold = [s for v, s in enumerate(train_seqs) if v in held]
    x_all = np.concatenate([x for _, x, _ in fit])
    gate = build_gate(x_all.shape[1], args.units, x_all.mean(0), x_all.std(0) + 1e-6)
    gate.compile(loss='binary_crossentropy', optimizer=keras.optimizers.Adam(1e-3))
    y_hold = np.concatenate([y for _, _, y in hold])
    best, best_ap, history = None, -1.0, []
    for epoch in range(args.epochs):
        x, y = chunks(fit, args.length, rng)
        gate.fit(x, y, batch_size=32, epochs=1, verbose=0, shuffle=True)
        ap = float(average_precision_score(y_hold, np.concatenate(predict_gate(gate, hold))))
        history.append(ap)
        print(f'epoch {epoch + 1} held-out frame AP {ap:.4f}', flush=True)
        if ap > best_ap:
            best_ap, best = ap, gate.get_weights()
    gate.set_weights(best)

    _, val, val_seqs = load(args.val)
    gt = read_ground_truth(Path(args.ava_dir) / 'annotations', sorted({k[0] for k in val['keys']}))
    # gate of each val row: the gate of its video and frame
    row_gate = np.zeros(len(val['frame']), np.float32)
    for (frames, _, _), g, v in zip(val_seqs, predict_gate(gate, val_seqs),
                                    np.unique(val['video'])):
        rows = np.flatnonzero(val['video'] == v)
        row_gate[rows] = g[np.searchsorted(frames, val['frame'][rows])]
    scores = {'per_face': val['states'][:, -1]}
    if args.scene_head:
        x = scene_features(val['states'], val['video'], val['frame'])
        scores['scene'] = SceneHead(args.scene_head).rows(x)
    speech = None
    if args.vad_dir:
        speech = np.ones(len(gt), np.float32)
        for vid, rows in gt.groupby('video_id').groups.items():
            d = np.load(Path(args.vad_dir) / f'{vid}.npz')
            speech[gt.index.get_indexer(rows)] = d['speech'][np.searchsorted(d['ts'],
                                                                            gt.loc[rows, 'ts'])]
    result = {'held_out_frame_ap': best_ap, 'history': history, 'args': vars(args)}
    for name, s in scores.items():
        base = official_scores(gt, val['keys'], s)
        gated = official_scores(gt, val['keys'], s * row_gate)
        result[f'val_map_{name}'] = official_map(gt.assign(score=base))
        result[f'val_map_{name}_gate'] = official_map(gt.assign(score=gated))
        if speech is not None:
            result[f'val_map_{name}_silero'] = official_map(gt.assign(score=base * speech))
            result[f'val_map_{name}_gate_silero'] = official_map(
                gt.assign(score=gated * speech))
    stem = Path(args.model).stem
    gate.save(out_dir / f'{stem}_gate.keras')
    (out_dir / f'{stem}_gate_report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'history'}), flush=True)


if __name__ == '__main__':
    main()
