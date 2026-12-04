"""Tests for the audio-visual landmark models (#139, stage 2 of #103)."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from paz.abstract.messages import Box2D

from asd4hri import asd as asd_module
from asd4hri.av import FRAME_AUDIO_DIMS, _frame_mfcc, frame_audio_features
from asd4hri.models import (StreamingFeatureLSTM, buildCausalAVFeatureLSTM,
                            buildCausalFeatureLSTM, init_av_from_visual)

IMAGE = Path(__file__).parent / 'researcher_faces.jpeg'


def _audio(seconds=3, seed=0):
    """Random int16 audio at 16 kHz.

    Returns:
        numpy.ndarray: The samples.
    """
    return (np.random.default_rng(seed).normal(size=16000 * seconds) * 3000).astype(np.int16)


@pytest.mark.parametrize('fps', [25.0, 29.97, 20.0])
def test_frame_audio_features_are_python_speech_features_mfcc(fps):
    """The cached numpy MFCC gives the numbers of python_speech_features.mfcc."""
    psf = pytest.importorskip('python_speech_features')
    audio, t = _audio(), 1.234
    m = _frame_mfcc(fps, 16000)
    end = int(round(t * 16000))
    ref = psf.mfcc(audio[end - m.length:end], 16000, numcep=13, winlen=m.winlen / 16000,
                   winstep=m.step / 16000, nfft=m.nfft)
    assert ref.shape[0] == 4
    feats = frame_audio_features(audio, t, fps)
    assert feats.shape == (FRAME_AUDIO_DIMS,)
    assert np.allclose(feats, ref.reshape(-1), atol=1e-4)


def test_frame_audio_features_are_causal():
    """The features of a frame don't change with the audio after its time."""
    audio = _audio()
    later = audio.copy()
    later[int(1.0 * 16000):] = 0
    assert np.array_equal(frame_audio_features(audio, 1.0, 25.0),
                          frame_audio_features(later, 1.0, 25.0))
    assert not np.array_equal(frame_audio_features(audio, 1.04, 25.0),
                              frame_audio_features(later, 1.04, 25.0))
    # before the start and after the end of the track: silence
    assert np.array_equal(frame_audio_features(audio, 0.0, 25.0),
                          frame_audio_features(np.zeros(0, np.int16), 0.0, 25.0))
    assert np.array_equal(frame_audio_features(audio, 9.0, 25.0),
                          frame_audio_features(np.zeros(0, np.int16), 9.0, 25.0))


def _av_model(seed=0, perturb=0.0, fusion='concat'):
    """A small audio-visual model started from a random visual one.

    Returns:
        tuple: ``(av_model, visual_model)``.
    """
    import keras
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    visual = buildCausalFeatureLSTM(20, lstm_dims=8, dense_dims=16)
    av = buildCausalAVFeatureLSTM(20, audio_embed=4, lstm_dims=8, dense_dims=16,
                                  audio_mean=rng.normal(size=FRAME_AUDIO_DIMS).astype('f4'),
                                  audio_var=rng.uniform(0.5, 2, FRAME_AUDIO_DIMS).astype('f4'),
                                  fusion=fusion, attn_units=8, heads=2, span=4)
    init_av_from_visual(av, visual)
    if 'xattn' in fusion:
        for name in ('xattn_v2a', 'xattn_a2v'):
            layer = av.get_layer(name)
            weights = layer.get_weights()
            weights[-1] = rng.normal(size=weights[-1].shape).astype('f4')   # offset bias
            layer.set_weights(weights)
    if perturb:
        kernel, recurrent, bias = av.get_layer('lstm').get_weights()
        av.get_layer('lstm').set_weights(
            [kernel + rng.normal(size=kernel.shape).astype('f4') * perturb, recurrent, bias])
    return av, visual


@pytest.mark.parametrize('fusion', ['concat', 'xattn', 'xattn+concat'])
def test_av_model_starts_as_the_visual_model(fusion):
    """With the audio rows at 0, the outputs are those of the visual model, for any audio."""
    av, visual = _av_model(fusion=fusion)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 12, 20, 2)).astype('f4')
    a = rng.normal(size=(2, 12, FRAME_AUDIO_DIMS)).astype('f4') * 10
    assert np.allclose(av.predict([x, a], verbose=0), visual.predict(x, verbose=0), atol=1e-6)


@pytest.mark.parametrize('fusion', ['concat', 'xattn', 'xattn+concat'])
def test_streaming_av_model_equals_keras_on_whole_sequences(fusion):
    """One numpy step per frame, the audio embedded once per frame, gives the Keras outputs.

    With cross-attention the 15 frames are longer than the attention span of 4, so the span slides.
    """
    av, _ = _av_model(perturb=0.3, fusion=fusion)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 15, 20, 2)).astype('f4')
    a = np.repeat(rng.normal(size=(1, 15, FRAME_AUDIO_DIMS)).astype('f4'), 3, axis=0)
    ref = av.predict([x, a], verbose=0)[..., 0]
    stream = StreamingFeatureLSTM(av)
    out = np.stack([stream.step(x[:, t], ['a', 'b', 'c'], stream.embed_audio(a[0, t]))
                    for t in range(15)], axis=1)
    assert np.allclose(out, ref, atol=1e-5)
    with pytest.raises(ValueError):
        stream.step(x[:, 0], ['a', 'b', 'c'])


@pytest.mark.parametrize('fusion', ['xattn', 'xattn+concat'])
def test_cross_attention_is_causal_and_survives_saving(fusion, tmp_path):
    """Changing later frames leaves earlier outputs alone; a saved model loads and agrees."""
    import keras
    av, _ = _av_model(perturb=0.3, fusion=fusion)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 12, 20, 2)).astype('f4')
    a = rng.normal(size=(2, 12, FRAME_AUDIO_DIMS)).astype('f4')
    later_x, later_a = x.copy(), a.copy()
    later_x[:, 7:] += 3
    later_a[:, 7:] -= 3
    ref = av.predict([x, a], verbose=0)
    assert np.allclose(av.predict([later_x, later_a], verbose=0)[:, :7], ref[:, :7], atol=1e-6)
    assert not np.allclose(av.predict([later_x, later_a], verbose=0)[:, 7:], ref[:, 7:])
    av.save(tmp_path / 'av.keras')
    loaded = keras.models.load_model(tmp_path / 'av.keras')
    assert np.allclose(loaded.predict([x, a], verbose=0), ref, atol=1e-6)


def test_unknown_fusion_is_rejected():
    """A typo in the fusion name fails at build time."""
    with pytest.raises(ValueError):
        buildCausalAVFeatureLSTM(20, fusion='cross')


def test_training_crops_mismatch_audio_with_zero_labels():
    """A crop with another track's audio has only 0 labels; the others keep their labels."""
    from src.model_training.train_av_shape_ava import ENERGY, AVTrackCrops
    rng = np.random.default_rng(3)
    tracks = []
    for k in range(6):
        n = 40 + 10 * k
        audio = np.full((n, FRAME_AUDIO_DIMS), float(k), np.float32)   # audio tells the track
        tracks.append((rng.normal(size=(n, 20, 2)).astype('f4'), audio, np.ones(n, np.float32)))
    crops = AVTrackCrops(tracks, batch_size=200, max_len=30, neg_prob=0.5, gain_std=0.0, seed=0)
    (x, a), y = crops.batch()
    assert x.shape[:2] == a.shape[:2] == y.shape[:2] and a.shape[2] == FRAME_AUDIO_DIMS
    mismatched = y[:, 0, 0] == 0
    assert 0.3 < mismatched.mean() < 0.7
    assert np.all(y[~mismatched] == 1) and np.all(y[mismatched] == 0)
    gained = AVTrackCrops(tracks, batch_size=8, max_len=30, neg_prob=0.0, gain_std=1.0, seed=0)
    (_, a), _ = gained.batch()
    other = np.setdiff1d(np.arange(FRAME_AUDIO_DIMS), ENERGY)
    assert np.allclose(a[:, :, other], np.round(a[:, :, other]))      # only the energy moves
    assert not np.allclose(a[:, :, ENERGY], np.round(a[:, :, ENERGY]))


def test_asd_runs_an_av_landmark_model_with_the_frame_audio(monkeypatch):
    """ASD gives the frame's audio to an AV landmark model, times it, and its scores use it."""
    av, _ = _av_model(perturb=2.0)
    monkeypatch.setattr(asd_module, 'load_vvad_classifier', lambda arch: (av, (None, 20, 2)))
    image = cv2.cvtColor(cv2.imread(str(IMAGE)), cv2.COLOR_BGR2RGB)
    box = (60, 40, 200, 180)

    def run(audio):
        pipeline = asd_module.ASD(architecture='LipShapeAV_ava', averaging_window_size=1,
                                  max_consecutive_empty=5)
        assert pipeline.needs_audio
        pipeline.set_audio(audio, 25.0)
        scores = []
        for i in range(5):
            out = pipeline(image, [Box2D(box, 1.0, 'Face')], ['e'], timestamp=1.0 + i / 25)
            scores.append(out['boxes2D'][0].score)
        return scores, pipeline.timer

    loud, timer = run(_audio(seed=4))
    silent, _ = run(np.zeros(16000 * 3, np.int16))
    assert all(0.0 <= s <= 1.0 for s in loud)
    assert not np.allclose(loud, silent)
    assert 'audio' in [row['stage'] for row in timer.summary()]
    with pytest.raises(ValueError):
        asd_module.ClassifyVVAD(architecture='LipShapeAV_ava', causal_mode='window')


def test_mismatched_audio_from_the_same_recording_is_shifted():
    """Same-recording negatives take the video's audio 1 to 10 s away from the crop."""
    from src.model_training.train_av_shape_ava import AVTrackCrops
    frames = np.arange(1000)
    feats = np.repeat(frames[:, None], FRAME_AUDIO_DIMS, axis=1).astype(np.float32)  # = frame
    track_frames = np.arange(400, 460)
    x = np.repeat(track_frames[:, None, None], 20, axis=1).repeat(2, axis=2).astype(np.float32)
    track = (x, feats[track_frames], np.ones(60, np.float32), 0, track_frames)
    crops = AVTrackCrops([track], batch_size=50, max_len=20, neg_prob=1.0, gain_std=0.0,
                         videos=[(frames, feats)], same_video=1.0, seed=0)
    for _ in range(5):
        (x, a), y = crops.batch()
        assert np.all(y == 0)
        shift = a[:, :, 0] - x[:, :, 0, 0]             # audio frame - video frame
        assert np.all(shift == shift[:, :1])           # one shift per crop, contiguous audio
        assert np.all((np.abs(shift[:, 0]) >= 25) & (np.abs(shift[:, 0]) <= 250))
