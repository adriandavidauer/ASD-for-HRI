r"""Score landmark models on AVA-ActiveSpeaker from cached landmarks, with the official mAP (#139).

A fast stand-in for the full pipeline with ``--boxes gt`` while developing models: the
landmarks of the GT face tracks are extracted once (``extract_ava_landmarks``, same crops as the
pipeline) and the audio features once (``train_av_shape_ava.cache_audio``). Each model then runs
causally over every face track (a gap of more than ``MAX_GAP`` frames starts a new track, as the
pipeline forgets a face after ``max_consecutive_empty`` frames), and every GT row (video,
timestamp, entity) gets the score of the last video frame mapped to it. The mAP is the official
AVA scorer's (``stats.official_map``).

Differences to the pipeline: the landmarks come from the extraction's dlib passes (default 2;
the pipeline uses ``--shape_passes``/``--shape_start_box``), and there is no score averaging
over frames (``averaging_window_size``). So the number is close to, not equal to, the pipeline's
GT-box mAP; final numbers come from ``run_evaluation``.

With ``--vad_dir`` every model is also scored with the pipeline's ``--audio_gate silero``
(``gate_mode='product'``): each score times the causal Silero speech probability at the GT
timestamp, computed once per video and cached.

Usage (from the repo root, in the image)::

    python -m src.model_training.score_landmarks_ava /train/ava_val_landmarks /data/ava \
        --audio_dir /train/ava_val_audio -m LipShapeCausal_ava /train/sweep/LipShapeAV_x.keras
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .finetune_causal_shape_ava import MAX_GAP


def load_video_tracks(npz, feature_type, audio_npz=None, normalization='max'):
    """Split one video's landmark rows into causal face tracks.

    Args:
        npz: Landmark ``.npz`` of ``extract_ava_landmarks``.
        feature_type: 'LipShape' or 'FaceShape'.
        audio_npz: Cached audio features of the video, or None for visual models.
        normalization: See ``asd4hri.models.shape_features``.

    Returns:
        list: ``(x, a, keys)`` per track: normalised landmarks ``(T, landmarks, 2)``, audio
        features ``(T, dims)`` or None, and the ``(timestamp, entity)`` of each row.
    """
    from asd4hri.models import shape_features
    d = np.load(npz)
    x_all = shape_features(d['landmarks'], feature_type, normalization)
    a_all = None
    if audio_npz is not None:
        audio = np.load(audio_npz)
        a_all = audio['features'][np.searchsorted(audio['frame'], d['frame'])]
    tracks = []
    for entity in np.unique(d['entity']):
        rows = np.flatnonzero(d['entity'] == entity)
        rows = rows[np.argsort(d['frame'][rows], kind='stable')]
        cuts = np.flatnonzero(np.diff(d['frame'][rows]) > MAX_GAP) + 1
        for part in np.split(rows, cuts):
            keys = [(round(float(t), 3), str(entity)) for t in d['timestamp'][part]]
            tracks.append((x_all[part], None if a_all is None else a_all[part], keys))
    return tracks


def predict_tracks(model, tracks, batch_frames=200_000, channels=False):
    """Causal per-frame scores of whole tracks, in the order of ``tracks``.

    Args:
        model: Visual (one input) or audio-visual (two inputs) causal Keras model.
        tracks: From ``load_video_tracks``.
        batch_frames: Upper bound of padded frames per model call.
        channels: Keep all output channels (``(T, C)`` per track) instead of the score.

    Returns:
        list: One ``(T,)`` score array per track (``(T, C)`` with ``channels``).
    """
    audio = len(model.inputs) == 2
    order = np.argsort([len(t[2]) for t in tracks])
    out = [None] * len(tracks)
    i = 0
    while i < len(order):
        n = 1
        while i + n < len(order) and (n + 1) * len(tracks[order[i + n]][2]) <= batch_frames:
            n += 1
        group = order[i:i + n]
        longest = len(tracks[group[-1]][2])
        x = np.zeros((len(group), longest) + tracks[group[0]][0].shape[1:], np.float32)
        a = np.zeros((len(group), longest, tracks[group[0]][1].shape[1]), np.float32) \
            if audio else None
        for k, j in enumerate(group):
            x[k, :len(tracks[j][2])] = tracks[j][0]
            if audio:
                a[k, :len(tracks[j][2])] = tracks[j][1]
        pred = model.predict([x, a] if audio else x, batch_size=len(group), verbose=0)
        pred = pred if channels else pred[..., 0]
        for k, j in enumerate(group):
            out[j] = pred[k, :len(tracks[j][2])]
        i += n
    return out


def read_ground_truth(annotation_dir, videos):
    """The AVA GT rows of some videos.

    Args:
        annotation_dir: Folder with ``<video>-activespeaker.csv``.
        videos: Video ids.

    Returns:
        pandas.DataFrame: AVA columns plus a rounded ``ts`` key.
    """
    from src.experiments.stats import _AVA_COLUMNS
    frames = [pd.read_csv(Path(annotation_dir) / f'{v}-activespeaker.csv', header=None,
                          names=_AVA_COLUMNS) for v in videos]
    gt = pd.concat(frames, ignore_index=True)
    gt['ts'] = gt['frame_timestamp'].round(3)
    return gt


def vad_speech(video_path, timestamps, cache):
    """Causal Silero speech probability at each timestamp, as the pipeline's audio gate.

    Args:
        video_path: The video.
        timestamps: Sorted unique timestamps in seconds.
        cache: ``.npz`` file to read or write.

    Returns:
        numpy.ndarray: Probability per timestamp; 1 where the VAD has no audio (no gating).
    """
    cache = Path(cache)
    if cache.is_file():
        d = np.load(cache)
        if np.array_equal(d['ts'], timestamps):
            return d['speech']
    from asd4hri.av import load_audio
    from asd4hri.vad import VoiceActivity
    vad = VoiceActivity('silero')
    vad.set_audio(load_audio(video_path))
    speech = np.array([1.0 if (v := vad(t)) is None else v for t in timestamps], np.float32)
    np.savez(cache, ts=timestamps, speech=speech)
    return speech


def score_model(model, feature_type, files, audio_dir, gt, speech=None, normalization='max',
                dump=None):
    """Official mAP of one model on the given videos.

    Args:
        model: Causal Keras model.
        feature_type: 'LipShape' or 'FaceShape'.
        files: Landmark ``.npz`` files.
        audio_dir: Cached audio features (needed for audio-visual models).
        gt: From ``read_ground_truth``.
        speech: Per GT row speech probability (``vad_speech``), or None.
        normalization: See ``asd4hri.models.shape_features``.
        dump: ``.csv.gz`` file for the GT rows with ``score`` (and ``speech``), or None.

    Returns:
        dict: ``map`` (official), ``coverage`` (GT rows with a score), ``per_frame_ap`` and,
        with ``speech``, ``map_gated``.
    """
    from sklearn.metrics import average_precision_score

    from src.experiments.stats import _AVA_POSITIVE, official_map
    audio = len(model.inputs) == 2
    scores = {}
    for f in files:
        tracks = load_video_tracks(f, feature_type,
                                   Path(audio_dir) / f'{f.stem}.npz' if audio else None,
                                   normalization)
        for track, s in zip(tracks, predict_tracks(model, tracks)):
            for key, value in zip(track[2], s):
                scores[(f.stem,) + key] = float(value)       # the last frame of a GT row wins
    keys = zip(gt['video_id'], gt['ts'], gt['entity_id'].astype(str))
    found = np.array([k in scores for k in keys])
    keys = zip(gt['video_id'], gt['ts'], gt['entity_id'].astype(str))
    gt = gt.assign(score=[scores.get(k, 0.0) for k in keys])
    positive = (gt['label'] == _AVA_POSITIVE).to_numpy()
    result = {'map': official_map(gt), 'coverage': float(found.mean()),
              'per_frame_ap': float(average_precision_score(positive, gt['score']))}
    if speech is not None:
        result['map_gated'] = official_map(gt.assign(score=gt['score'] * speech))
    if dump is not None:
        out = gt.assign(speech=speech) if speech is not None else gt
        out.to_csv(dump, index=False)
    return result


def main():
    """Score each model, print and optionally save a JSON table."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('landmark_dir', help='.npz files of extract_ava_landmarks')
    p.add_argument('ava_dir', help='folder with videos/ and annotations/')
    p.add_argument('--audio_dir', required=True, help='cache of the audio features')
    p.add_argument('-m', '--models', nargs='+', required=True,
                   help='architecture names (e.g. LipShapeCausal_ava) or .keras paths')
    p.add_argument('-o', '--out', help='JSON file for the results')
    p.add_argument('--normalization', default='max',
                   help='landmark normalisation of all models (asd4hri.models.shape_features)')
    p.add_argument('--vad_dir', help='also score with the Silero audio gate; VAD cache folder')
    p.add_argument('--dump_dir', help='save the scored GT rows of each model (<model>.csv.gz)')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()

    from .train_av_shape_ava import cache_audio
    files = sorted(f for f in Path(args.landmark_dir).glob('*.npz') if '.part' not in f.name)
    cache_audio(files, Path(args.ava_dir) / 'videos', args.audio_dir, args.workers)

    import keras

    import asd4hri.models  # noqa: F401  (registers the custom layers)
    from asd4hri.asd import load_vvad_classifier
    gt = read_ground_truth(Path(args.ava_dir) / 'annotations', [f.stem for f in files])
    speech = None
    if args.vad_dir:
        Path(args.vad_dir).mkdir(parents=True, exist_ok=True)
        videos = {v.stem: v for v in (Path(args.ava_dir) / 'videos').iterdir()}
        speech = np.ones(len(gt), np.float32)
        for vid, rows in gt.groupby('video_id').groups.items():
            ts = np.unique(gt.loc[rows, 'ts'].to_numpy())
            prob = vad_speech(videos[vid], ts, Path(args.vad_dir) / f'{vid}.npz')
            speech[gt.index.get_indexer(rows)] = prob[np.searchsorted(ts, gt.loc[rows, 'ts'])]
            print(f'vad {vid}', flush=True)
    results = {}
    for name in args.models:
        if name.endswith('.keras'):
            model = keras.models.load_model(name)
        else:
            model, _ = load_vvad_classifier(name)
        feature_type = 'LipShape' if model.inputs[0].shape[-2] == 20 else 'FaceShape'
        dump = None
        if args.dump_dir:
            Path(args.dump_dir).mkdir(parents=True, exist_ok=True)
            dump = Path(args.dump_dir) / f'{Path(name).stem}.csv.gz'
        results[name] = score_model(model, feature_type, files, args.audio_dir, gt, speech,
                                    args.normalization, dump)
        print(json.dumps({Path(name).stem: results[name]}), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
