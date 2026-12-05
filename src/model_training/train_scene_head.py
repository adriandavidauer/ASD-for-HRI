r"""Scene head for a per-face causal landmark model: weigh each face against the others (#139).

AVA frames show 2.1 faces on average and mostly one speaker. A per-face model cannot know that
another face in the same frame explains the audio better. The scene head looks, at each frame,
at every face's per-face state (the LSTM output and the score of a frozen per-face model) and at
the mean and maximum over the *other* faces of the same frame, and outputs a new score. It only
uses the current frame of all faces, so it stays causal.

Two stages: the per-face model is frozen and run over all tracks once; the head is a small MLP
trained on these features. The per-face model has seen the training videos, so its states there
are a bit more confident than on new videos; the official mAP on AVA val tells whether the head
still helps.

Usage (from the repo root, in the image)::

    python -m src.model_training.train_scene_head /train/sweep_xattn/LipShapeAV_ava_x.keras \
        --train /train/ava_train_landmarks_p2:/train/ava_train_audio \
        --val /train/ava_val_landmarks:/train/ava_val_audio /data/ava -o /train/scene
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .finetune_causal_shape_ava import split_videos
from asd4hri.models import scene_features

from .score_landmarks_ava import load_video_tracks, predict_tracks, read_ground_truth


def state_model(model):
    """A model that outputs the per-face LSTM state and the score of a per-face model.

    Args:
        model: Per-face causal Keras model with a layer ``lstm`` and the score as output.

    Returns:
        keras.Model: Same inputs, output ``(B, T, lstm units + 1)``.
    """
    import keras
    lstm = model.get_layer('lstm').output
    return keras.Model(model.inputs, keras.layers.Concatenate()([lstm, model.output]))


def video_states(model, files, audio_dir, normalization='max'):
    """Per-face states of every landmark row of some videos.

    Args:
        model: From ``state_model``.
        files: Landmark ``.npz`` files.
        audio_dir: Cached audio features.
        normalization: See ``finetune_causal_shape_ava.npz_features``.

    Returns:
        dict: ``states (N, D)``, ``video (N,)`` (index into ``files``), ``frame``, ``label``
        (from the landmark files; -1 if absent) and ``keys`` (``(video id, timestamp, entity)``).
    """
    parts = {'states': [], 'video': [], 'frame': [], 'label': [], 'keys': []}
    for v, f in enumerate(files):
        d = np.load(f)
        tracks = load_video_tracks(f, 'LipShape', Path(audio_dir) / f'{f.stem}.npz', normalization)
        # rows of the tracks in the order of load_video_tracks, to look up frame and label
        rows = []
        for entity in np.unique(d['entity']):
            r = np.flatnonzero(d['entity'] == entity)
            rows.append(r[np.argsort(d['frame'][r], kind='stable')])
        rows = np.concatenate(rows)
        states = np.concatenate(predict_tracks(model, tracks, channels=True))
        parts['states'].append(states)
        parts['video'].append(np.full(len(rows), v))
        parts['frame'].append(d['frame'][rows])
        parts['label'].append(d['label'][rows] if 'label' in d else np.full(len(rows), -1))
        parts['keys'] += [(f.stem,) + k for t in tracks for k in t[2]]
        print(f'states {v + 1}/{len(files)} {f.stem}', flush=True)
    return {k: (v if k == 'keys' else np.concatenate(v)) for k, v in parts.items()}


def build_head(dims, hidden=64, mean=None, std=None):
    """The scene head MLP.

    Args:
        dims: Input features (``asd4hri.models.scene_features``).
        hidden: Units of the hidden layers.
        mean: Feature means for the input normalisation (default 0).
        std: Feature standard deviations (default 1).

    Returns:
        keras.Model: ``(B, dims)`` -> speaking probability ``(B, 1)``; runs in the pipeline with
        ``asd4hri.models.SceneHead``.
    """
    import keras
    from keras import layers
    mean = np.zeros(dims, np.float32) if mean is None else mean
    std = np.ones(dims, np.float32) if std is None else std
    x = inputs = keras.Input((dims,))
    x = layers.Normalization(mean=mean, variance=np.square(std), name='scene_norm')(x)
    x = layers.Dense(hidden, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(hidden, activation='relu')(x)
    return keras.Model(inputs, layers.Dense(1, activation='sigmoid')(x), name='scene_head')


def official_scores(gt, keys, scores):
    """Assign row scores to the AVA GT rows (missing ones get 0).

    Args:
        gt: From ``read_ground_truth``.
        keys: ``(video id, timestamp, entity)`` per row.
        scores: Score per row.

    Returns:
        numpy.ndarray: Score per GT row.
    """
    lookup = {(k[0], k[1], k[2]): float(s) for k, s in zip(keys, scores)}
    return np.array([lookup.get(k, 0.0) for k in
                     zip(gt['video_id'], gt['ts'], gt['entity_id'].astype(str))])


def main():
    """Extract the states, train the head, report the official val mAP before and after."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('model', help='per-face causal .keras model (with a layer "lstm")')
    p.add_argument('--train', required=True, metavar='LANDMARKS:AUDIO')
    p.add_argument('--val', required=True, metavar='LANDMARKS:AUDIO')
    p.add_argument('ava_dir', help='AVA val: videos/ and annotations/')
    p.add_argument('-o', '--out_dir', default='.')
    p.add_argument('--normalization', default='max')
    p.add_argument('--vad_dir', help='Silero cache of score_landmarks_ava (also report gated)')
    p.add_argument('--fold_models', nargs='+',
                   help='per-face models trained without fold k (train_av_shape_ava --folds K '
                        '--exclude_fold k), in fold order: the training states are out of fold')
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('-e', '--epochs', type=int, default=20)
    p.add_argument('-s', '--seed', type=int, default=42)
    args = p.parse_args()

    import keras
    from sklearn.metrics import average_precision_score

    import asd4hri.models  # noqa: F401  (registers the custom layers)
    from src.experiments.stats import official_map
    keras.utils.set_random_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_face = keras.models.load_model(args.model)
    states = state_model(per_face)

    def load(spec, folds=None):
        lm, audio = spec.split(':', 1)
        files = sorted(f for f in Path(lm).glob('*.npz') if '.part' not in f.name)
        if folds is None:
            data = video_states(states, files, audio, args.normalization)
        else:       # fold k from the model that has not seen it; video indices into files
            parts = []
            for k, path in enumerate(folds):
                fold = [i for i in range(len(files)) if i % len(folds) == k]
                part = video_states(state_model(keras.models.load_model(path)),
                                    [files[i] for i in fold], audio, args.normalization)
                part['video'] = np.array(fold)[part['video']]
                parts.append(part)
            data = {key: (sum((q[key] for q in parts), []) if key == 'keys'
                          else np.concatenate([q[key] for q in parts])) for key in parts[0]}
        data['x'] = scene_features(data['states'], data['video'], data['frame'])
        return files, data

    train_files, train = load(args.train, args.fold_models)
    fit_files, held_files = split_videos(train_files)
    held = np.isin(train['video'], [train_files.index(f) for f in held_files])
    y = (train['label'] > 0).astype(np.float32)
    mean, std = train['x'][~held].mean(0), train['x'][~held].std(0) + 1e-6
    head = build_head(train['x'].shape[1], args.hidden, mean, std)
    head.compile(loss='binary_crossentropy', optimizer=keras.optimizers.Adam(1e-3))
    best, best_ap, history = None, -1.0, []
    for epoch in range(args.epochs):
        head.fit(train['x'][~held], y[~held], batch_size=4096, epochs=1, verbose=0,
                 shuffle=True)
        ap = float(average_precision_score(y[held], head.predict(train['x'][held],
                                                                  batch_size=65536, verbose=0)))
        history.append(ap)
        print(f'epoch {epoch + 1} held-out AP {ap:.4f}', flush=True)
        if ap > best_ap:
            best_ap, best = ap, head.get_weights()
    head.set_weights(best)
    base_held = float(average_precision_score(y[held], train['states'][held, -1]))

    _, val = load(args.val)
    gt = read_ground_truth(Path(args.ava_dir) / 'annotations',
                           sorted({k[0] for k in val['keys']}))
    scene = head.predict(val['x'], batch_size=65536, verbose=0)[:, 0]
    result = {'held_out_ap_per_face': base_held, 'held_out_ap_scene': best_ap,
              'history': history, 'args': vars(args)}
    for name, s in (('per_face', val['states'][:, -1]), ('scene', scene)):
        result[f'val_map_{name}'] = official_map(gt.assign(score=official_scores(gt, val['keys'], s)))
    if args.vad_dir:
        speech = np.ones(len(gt), np.float32)
        for vid, rows in gt.groupby('video_id').groups.items():
            d = np.load(Path(args.vad_dir) / f'{vid}.npz')
            speech[gt.index.get_indexer(rows)] = d['speech'][np.searchsorted(d['ts'],
                                                                            gt.loc[rows, 'ts'])]
        for name, s in (('per_face', val['states'][:, -1]), ('scene', scene)):
            result[f'val_map_{name}_gated'] = official_map(
                gt.assign(score=official_scores(gt, val['keys'], s) * speech))
    stem = Path(args.model).stem
    head.save(out_dir / f'{stem}_scene.keras')
    (out_dir / f'{stem}_scene_report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'history'}), flush=True)


if __name__ == '__main__':
    main()
