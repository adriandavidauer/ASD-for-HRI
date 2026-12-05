r"""Train the audio-visual landmark models on AVA-ActiveSpeaker (#139, stage 2 of #103).

Input: the ``<video_id>.npz`` landmark files of ``extract_ava_landmarks`` (#92) and the AVA
train videos for their audio. Every row (video frame, face) gets the audio features of its
frame (``asd4hri.av.frame_audio_features``: the audio that ends at the frame time), computed once
per video and cached in ``--audio_dir``.

The model (``buildCausalAVFeatureLSTM``) starts from the fine-tuned visual model
(``<Lip|Face>ShapeCausal_ava``) with the audio switched off (``init_av_from_visual``), so it
starts exactly at the visual model. Training is as in ``finetune_causal_shape_ava`` (random-length
crops of the tracks, same held-out videos, early stopping on held-out per-frame AP), plus:

* **mismatched audio:** with probability ``--neg_prob`` a crop gets other audio and all its
  labels become 0: mostly (``--same_video``) the same recording shifted by 1 to 10 s, so level
  and room give nothing away, otherwise a random other track. A face only speaks if its lips
  move *with this audio*, which forces the model to learn synchrony, not "speech present".
* **gain:** a random offset on the log-energy coefficient of every audio row, as from a
  louder or quieter recording (``--gain_std`` 3 is about +-13 dB; EasyCom is ~18 dB quieter
  than AVA). The other coefficients don't depend on the level.

Besides the held-out AP with the true audio, the report gives the AP with mismatched audio
(should drop if the model uses synchrony) and the visual model's AP.

Usage (from the repo root, in the image, GPU optional)::

    python -m src.model_training.train_av_shape_ava /train/ava_train_landmarks_p2 \
        /data/ava_train/videos -f LipShape -o out/ --audio_dir /train/ava_train_audio
"""

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np

from asd4hri.av import FRAME_AUDIO_CEPS, FRAME_AUDIO_DIMS, frame_audio_features, load_audio

from .finetune_causal_shape_ava import MAX_GAP, TrackCrops, split_videos

ENERGY = np.arange(0, FRAME_AUDIO_DIMS, FRAME_AUDIO_CEPS)    # log-energy column of each row


def video_audio_features(video_path, frames, fps):
    """Audio features of the given video frames.

    Args:
        video_path: The video.
        frames: Video frame indices.
        fps: Video frame rate.

    Returns:
        numpy.ndarray: ``(len(frames), FRAME_AUDIO_DIMS)`` float32.
    """
    audio = load_audio(video_path)
    return np.stack([frame_audio_features(audio, f / fps, fps) for f in frames])


def _cache_one(job):
    """Compute and save the audio features of one video (worker of ``cache_audio``).

    Args:
        job: ``(landmark_npz, video_path, out_path)``.

    Returns:
        str: The video id.
    """
    npz, video, out = job
    d = np.load(npz)
    frames = np.unique(d['frame'])
    feats = video_audio_features(video, frames, float(d['fps']))
    np.savez(out, frame=frames, features=feats)
    return Path(npz).stem


def cache_audio(files, video_dir, audio_dir, workers=8):
    """Audio features of every video with landmarks, cached as ``<audio_dir>/<id>.npz``.

    Args:
        files: Landmark ``.npz`` files.
        video_dir: Folder with the videos (any extension).
        audio_dir: Cache folder.
        workers: Parallel processes.

    Raises:
        FileNotFoundError: If a video is missing.
    """
    audio_dir = Path(audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    videos = {p.stem: p for p in Path(video_dir).iterdir()}
    jobs = []
    for f in files:
        out = audio_dir / f'{f.stem}.npz'
        if out.is_file():
            continue
        if f.stem not in videos:
            raise FileNotFoundError(f'no video for {f.stem} in {video_dir}')
        jobs.append((str(f), str(videos[f.stem]), str(out)))
    with multiprocessing.Pool(workers) as pool:
        for n, vid in enumerate(pool.imap_unordered(_cache_one, jobs), 1):
            print(f'audio {n}/{len(jobs)} {vid}', flush=True)


def load_av_tracks(files, feature_type, audio_dir, normalization='max'):
    """Split the rows of some videos into per-entity tracks with their audio.

    Args:
        files: Landmark ``.npz`` files.
        feature_type: 'LipShape' (points 48-67) or 'FaceShape' (all 68).
        audio_dir: Folder of ``cache_audio``.
        normalization: See ``asd4hri.models.shape_features``.

    Returns:
        tuple: ``(tracks, videos)``. ``tracks``: ``(x, a, y, video, frames)`` per track:
        normalised landmarks ``(T, landmarks, 2)``, audio features ``(T, FRAME_AUDIO_DIMS)``,
        labels ``(T,)`` (float32, in frame order), the index of its video in ``videos`` and
        its video frame indices. ``videos``: ``(frames, features)`` of the whole audio of
        each video, for mismatched audio from the same recording.
    """
    from asd4hri.models import shape_features
    tracks, videos = [], []
    for path in files:
        d = np.load(path)
        audio = np.load(Path(audio_dir) / f'{Path(path).stem}.npz')
        videos.append((audio['frame'], audio['features']))
        lookup = np.searchsorted(audio['frame'], d['frame'])
        a_all = audio['features'][lookup]
        x_all = shape_features(d['landmarks'], feature_type, normalization)
        for entity in np.unique(d['entity']):
            rows = np.flatnonzero(d['entity'] == entity)
            rows = rows[np.argsort(d['frame'][rows], kind='stable')]
            cuts = np.flatnonzero(np.diff(d['frame'][rows]) > MAX_GAP) + 1
            for part in np.split(rows, cuts):
                tracks.append((x_all[part], a_all[part], d['label'][part].astype(np.float32),
                               len(videos) - 1, d['frame'][part]))
    return tracks, videos


class AVTrackCrops(TrackCrops):
    """``TrackCrops`` with the audio of each crop, mismatched audio as negatives and gain.

    Mismatched audio comes, with probability ``same_video``, from the same recording, shifted
    by 1 to 10 s: same level, room and channel, so only the lip-audio synchrony tells it apart.
    Otherwise it is the audio of a random other track.

    Args:
        tracks: ``(x, a, y)`` or ``(x, a, y, video, frames)`` per track (``load_av_tracks``).
        batch_size: Crops per batch.
        max_len: Longest crop.
        neg_prob: Probability that a crop gets mismatched audio (labels 0).
        gain_std: Standard deviation of the log-energy offset (1 is ~4 dB).
        videos: ``(frames, features)`` per video (``load_av_tracks``), or None.
        same_video: Share of the mismatched audio taken from the same recording.
        seed: Seed of the generator.
    """

    def __init__(self, tracks, batch_size=64, max_len=256, neg_prob=0.3, gain_std=3.0,
                 videos=None, same_video=0.75, seed=0):
        """Sort the tracks by length for the per-length sampling."""
        super().__init__([((t[0], t[1], t[3:]), t[2]) for t in tracks], batch_size, max_len,
                         seed)
        self.neg_prob, self.gain_std = neg_prob, gain_std
        self.videos, self.same_video = videos, same_video

    def _shifted_audio(self, meta, start, length):
        """Audio of the same recording, 1 to 10 s before or after the crop.

        Args:
            meta: ``(video, frames)`` of the track.
            start: First frame of the crop in the track.
            length: Crop length.

        Returns:
            numpy.ndarray: ``(length, FRAME_AUDIO_DIMS)`` float32.
        """
        video, frames = meta
        vf, vfeat = self.videos[video]
        shift = int(self.rng.integers(25, 251)) * (1 if self.rng.random() < 0.5 else -1)
        target = frames[start:start + length] + shift
        if target[0] < vf[0] or target[-1] > vf[-1]:
            target = frames[start:start + length] - shift
        index = np.clip(np.searchsorted(vf, target), 0, len(vf) - 1)
        return vfeat[index].copy()

    def _crop(self, length, exclude=None):
        """A random track index of at least ``length`` frames and a start in it.

        Args:
            length: Crop length.
            exclude: A track index not to pick.

        Returns:
            tuple: ``(track index, start)``.
        """
        rng = self.rng
        first = int(np.searchsorted(self.lengths, length))
        weights = (self.lengths[first:] - length + 1).astype(np.float64)
        while True:
            i = first + int(rng.choice(len(weights), p=weights / weights.sum()))
            if i != exclude or len(weights) == 1:
                return i, int(rng.integers(0, self.lengths[i] - length + 1))

    def batch(self):
        """One batch.

        Returns:
            tuple: ``((x, a), y)`` of shapes ``(B, L, landmarks, 2)``, ``(B, L, audio)`` and
            ``(B, L, 1)``.
        """
        rng = self.rng
        length = int(np.exp(rng.uniform(0, np.log(self.max_len + 1))))
        length = max(1, min(length, self.max_len))
        xb, ab, yb = [], [], []
        for _ in range(self.batch_size):
            i, start = self._crop(length)
            (x, a, meta), y = self.tracks[i]
            x, a, y = x[start:start + length], a[start:start + length].copy(), y[start:start + length]
            if rng.random() < self.neg_prob:
                if self.videos is not None and meta and rng.random() < self.same_video:
                    a = self._shifted_audio(meta, start, length)
                else:
                    j, other = self._crop(length, exclude=i)
                    a = self.tracks[j][0][1][other:other + length].copy()
                y = np.zeros_like(y)
            if self.gain_std:
                a[:, ENERGY] += rng.normal(0, self.gain_std)
            xb.append(x)
            ab.append(a)
            yb.append(y)
        return (np.stack(xb), np.stack(ab)), np.stack(yb)[..., None]


def predict_av_tracks(model, tracks, batch_frames=200_000, mismatch_seed=None):
    """Causal per-frame scores of whole tracks.

    Args:
        model: Causal audio-visual Keras model.
        tracks: ``(x, a, y)`` per track.
        batch_frames: Upper bound of frames (padded) per model call.
        mismatch_seed: If given, every track gets the audio of another track of at least its
            length (its labels are kept, to measure how much the score depends on the audio).

    Returns:
        tuple: ``(scores, labels)``: concatenated per-frame scores and labels.
    """
    audio = [t[1] for t in tracks]
    if mismatch_seed is not None:
        rng = np.random.default_rng(mismatch_seed)
        lengths = np.array([len(a) for a in audio])
        swapped = []
        for k, a in enumerate(audio):
            longer = np.flatnonzero((lengths >= len(a)) & (np.arange(len(audio)) != k))
            j = int(rng.choice(longer)) if len(longer) else k
            start = int(rng.integers(0, lengths[j] - len(a) + 1))
            swapped.append(audio[j][start:start + len(a)])
        audio = swapped
    order = np.argsort([len(t[2]) for t in tracks])
    scores, labels = [], []
    i = 0
    while i < len(order):
        n = 1
        while i + n < len(order) and (n + 1) * len(tracks[order[i + n]][2]) <= batch_frames:
            n += 1
        group = order[i:i + n]
        longest = len(tracks[group[-1]][2])
        x = np.zeros((len(group), longest) + tracks[group[0]][0].shape[1:], np.float32)
        a = np.zeros((len(group), longest, audio[0].shape[1]), np.float32)
        for k, j in enumerate(group):
            x[k, :len(tracks[j][2])] = tracks[j][0]
            a[k, :len(tracks[j][2])] = audio[j]
        out = model.predict([x, a], batch_size=len(group), verbose=0)[..., 0]
        for k, j in enumerate(group):
            scores.append(out[k, :len(tracks[j][2])])
            labels.append(tracks[j][2])
        i += n
    return np.concatenate(scores), np.concatenate(labels)


def main():
    """Train, keep the best model by held-out per-frame AP, write a JSON report.

    Raises:
        SystemExit: If --lstm_dims differs from the LSTM units of the visual model it starts
            from (without --from_scratch).
    """
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('landmark_dir', help='folder with the .npz files of extract_ava_landmarks')
    p.add_argument('video_dir', help='AVA train videos (for the audio)')
    p.add_argument('-f', '--feature_type', choices=['LipShape', 'FaceShape'], default='LipShape')
    p.add_argument('-o', '--out_dir', default='.')
    p.add_argument('--audio_dir', required=True, help='cache of the audio features')
    p.add_argument('-e', '--epochs', type=int, default=60)
    p.add_argument('--steps', type=int, default=1000, help='batches per epoch')
    p.add_argument('-b', '--batch_size', type=int, default=64)
    p.add_argument('--max_len', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--neg_prob', type=float, default=0.3)
    p.add_argument('--gain_std', type=float, default=3.0, help='log-energy offset (1 ~ 4 dB)')
    p.add_argument('--same_video', type=float, default=0.75,
                   help='share of mismatched audio from the same recording')
    p.add_argument('--audio_embed', type=int, default=16)
    p.add_argument('--fusion', choices=['concat', 'xattn', 'xattn+concat'], default='concat',
                   help='how the audio enters the LSTM (buildCausalAVFeatureLSTM)')
    p.add_argument('--attn_units', type=int, default=32)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--attn_span', type=int, default=10,
                   help='frames of the other stream each frame attends to (cross-attention)')
    p.add_argument('--lstm_dims', type=int, default=32,
                   help='LSTM units; the same as the visual model unless --from_scratch')
    p.add_argument('--normalization', choices=['max', 'roll', 'distance'], default='max',
                   help='landmark normalisation (asd4hri.models.shape_features)')
    p.add_argument('--visual', help='.keras visual causal model to start from (default: the '
                                    'released <Lip|Face>ShapeCausal_ava)')
    p.add_argument('--from_scratch', action='store_true',
                   help='random start instead of the visual *_ava weights')
    p.add_argument('--tag', default='', help='suffix of the output names (variant sweeps)')
    p.add_argument('--dev', action='append', default=[], metavar='NAME=LANDMARKS:AUDIO',
                   help='also report the per-frame AP of the best model on these landmark and '
                        'cached-audio folders (not used for model selection); repeatable')
    p.add_argument('--folds', type=int, default=0,
                   help='with --exclude_fold: split the videos into this many folds')
    p.add_argument('--exclude_fold', type=int, default=None,
                   help='leave this fold out (out-of-fold states for train_scene_head)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('-s', '--seed', type=int, default=42)
    args = p.parse_args()

    files = sorted(f for f in Path(args.landmark_dir).glob('*.npz') if '.part' not in f.name)
    cache_audio(files, args.video_dir, args.audio_dir, args.workers)
    if args.exclude_fold is not None:
        files = [f for i, f in enumerate(files) if i % args.folds != args.exclude_fold]

    import keras
    from sklearn.metrics import average_precision_score

    from asd4hri.asd import load_vvad_classifier
    from asd4hri.models import buildCausalAVFeatureLSTM, init_av_from_visual

    keras.utils.set_random_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f'{args.feature_type}AV_ava' + (f'_{args.tag}' if args.tag else '')
    train_files, val_files = split_videos(files)
    train, train_videos = load_av_tracks(train_files, args.feature_type, args.audio_dir,
                                         args.normalization)
    val, _ = load_av_tracks(val_files, args.feature_type, args.audio_dir, args.normalization)
    num_landmarks = train[0][0].shape[1]
    print(f'{len(train_files)} train videos / {len(train)} tracks / '
          f'{sum(len(t[2]) for t in train)} frames; {len(val_files)} held-out videos / '
          f'{len(val)} tracks', flush=True)

    train_audio = np.concatenate([t[1] for t in train])
    visual = None
    if not args.from_scratch:
        if args.visual:
            visual = keras.models.load_model(args.visual)
        else:
            visual, _ = load_vvad_classifier(f'{args.feature_type}Causal_ava')
        units = visual.get_layer('lstm').units
        if args.lstm_dims != units:
            raise SystemExit(f'--lstm_dims {args.lstm_dims} differs from the visual model '
                             f'({units}); use --lstm_dims {units} or --from_scratch')
    model = buildCausalAVFeatureLSTM(num_landmarks, FRAME_AUDIO_DIMS, args.audio_embed,
                                     lstm_dims=args.lstm_dims, point_dims=train[0][0].shape[-1],
                                     audio_mean=train_audio.mean(0), audio_var=train_audio.var(0),
                                     fusion=args.fusion, attn_units=args.attn_units,
                                     heads=args.heads, span=args.attn_span)
    if visual is not None:
        init_av_from_visual(model, visual)
    model.compile(loss='binary_crossentropy', optimizer=keras.optimizers.Adam(args.lr),
                  metrics=['accuracy'])
    best_path = out_dir / f'{name}.keras'

    def held_out_ap(mismatch_seed=None, tracks=None):
        """Per-frame average precision on the held-out tracks.

        Args:
            mismatch_seed: Mismatched audio (see ``predict_av_tracks``).
            tracks: Other tracks than the held-out ones.

        Returns:
            float: The AP.
        """
        scores, labels = predict_av_tracks(model, val if tracks is None else tracks,
                                           mismatch_seed=mismatch_seed)
        return float(average_precision_score(labels, scores))

    dev = {}
    for spec in args.dev:
        dev_name, dirs = spec.split('=', 1)
        lm_dir, audio_dir = dirs.split(':', 1)
        dev[dev_name], _ = load_av_tracks(sorted(Path(lm_dir).glob('*.npz')), args.feature_type,
                                          audio_dir, args.normalization)

    class HeldOutAP(keras.callbacks.Callback):
        """Logs ``val_ap``, ``val_ap_mismatched`` and ``dev_ap_<name>`` after every epoch.

        The dev APs are only logged (to see how training on AVA transfers), never monitored.
        """

        def on_epoch_end(self, epoch, logs=None):
            """Add the held-out and dev per-frame APs to the logs."""
            logs['val_ap'] = held_out_ap()
            logs['val_ap_mismatched'] = held_out_ap(mismatch_seed=0)
            for dev_name, tracks in dev.items():
                logs[f'dev_ap_{dev_name}'] = held_out_ap(tracks=tracks)

    initial = held_out_ap()
    print(f'held-out AP at the start (= visual model unless --from_scratch): {initial:.4f}',
          flush=True)
    callbacks = [
        HeldOutAP(),
        keras.callbacks.ReduceLROnPlateau(monitor='val_ap', mode='max', factor=0.3, patience=5,
                                          min_lr=1e-5),
        keras.callbacks.EarlyStopping(monitor='val_ap', mode='max', patience=12,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(str(best_path), monitor='val_ap', mode='max',
                                        save_best_only=True),
        keras.callbacks.CSVLogger(str(out_dir / f'{name}_history.csv')),
    ]
    crops = AVTrackCrops(train, args.batch_size, args.max_len, args.neg_prob, args.gain_std,
                         videos=train_videos, same_video=args.same_video, seed=args.seed)
    model.fit(iter(crops), steps_per_epoch=args.steps, epochs=args.epochs,
              callbacks=callbacks, verbose=2)

    model = keras.models.load_model(str(best_path))
    report = {
        'feature_type': args.feature_type, 'params': int(model.count_params()),
        'train_videos': len(train_files), 'held_out_videos': [f.stem for f in val_files],
        'held_out_ap_visual': initial, 'held_out_ap': held_out_ap(),
        'held_out_ap_mismatched_audio': held_out_ap(mismatch_seed=0), 'args': vars(args),
    }
    for dev_name, tracks in dev.items():
        report[f'dev_ap_{dev_name}'] = held_out_ap(tracks=tracks)
    with open(out_dir / f'{name}_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'held_out_videos'}), flush=True)


if __name__ == '__main__':
    main()
