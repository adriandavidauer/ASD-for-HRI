"""Model Architectures for VVAD."""

# System imports



# 3rd party imports

import keras
import numpy as np
from keras.models import load_model, Sequential
from keras.layers import Dense, Input, LSTM, TimeDistributed, BatchNormalization, Flatten

# local imports


# end file header
__author__      = 'Adrian Auer'





def buildFeatureLSTM(input_shape, num_lstm_layers=1, lstm_dims=32, num_dense_layers=1, dense_dims=512, **kwargs):
        """Build and compile the LSTM classifier used for facial landmark (shape) features.

        Adjusted from https://github.com/adriandavidauer/VVAD/tree/main to rebuild the model with
        weights in Keras 3 format.

        Args:
            input_shape: Shape of one sample, ``(timesteps, num_landmarks, 2)``.
            num_lstm_layers: Number of stacked LSTM layers.
            lstm_dims: Number of units per LSTM layer.
            num_dense_layers: Number of ReLU dense layers after the LSTM layers.
            dense_dims: Number of units per dense layer.
            **kwargs: Ignored.

        Returns:
            tuple: ``(model, model_name)``, the compiled Keras ``Sequential`` model and a name
            encoding its hyperparameters.
        """
        model = Sequential()
        # handels input shape for Keras 3
        model.add(Input(shape=input_shape))        
        model.add(TimeDistributed(
            Flatten(input_shape=(input_shape[-2], input_shape[-1]))))
        if num_lstm_layers > 1:
            for i in range(num_lstm_layers - 1):
                # if not i:
                #     model.add(LSTM(lstm_dims, input_shape=input_shape, return_sequences=True))
                #     model.add(BatchNormalization())
                # else:
                model.add(LSTM(lstm_dims, return_sequences=True))
                model.add(BatchNormalization())

        # if model.layers:
        model.add(LSTM(lstm_dims))
        model.add(BatchNormalization())
        # else:
        #     model.add(LSTM(lstm_dims,input_shape=input_shape))
        #     model.add(BatchNormalization())

        # Add some more dense here
        for i in range(num_dense_layers):
            model.add(Dense(dense_dims, activation='relu'))

        model.add(Dense(1, activation="sigmoid"))
        model.compile(loss="binary_crossentropy",
                      optimizer='sgd',
                      metrics=["accuracy"])

        modelName = 'FeatureLSTM{}_'.format(input_shape) + str(num_lstm_layers) + '_' + str(
            lstm_dims) + '_' + str(num_dense_layers) + '_' + str(dense_dims)
        # model.build(input_shape)
        return model, modelName    

def buildCausalFeatureLSTM(num_landmarks, lstm_dims=32, dense_dims=512, point_dims=2, **kwargs):
    """Build the causal (per-frame) landmark LSTM for variable-length input (#45).

    Same layers and size as ``buildFeatureLSTM`` with one LSTM and one dense layer, but the LSTM
    returns its output at every time step and the dense layers are applied per step. The output
    at frame *t* therefore uses only frames 0..t (zero look-ahead), and the input can have any
    length, from a single frame upwards.

    Args:
        num_landmarks: Number of landmarks per frame (20 for lips, 68 for the whole face).
        point_dims: Values per landmark (2 for coordinates, 1 for ``shape_features``'s
            'distance').
        lstm_dims: Number of LSTM units.
        dense_dims: Number of units of the ReLU dense layer.
        **kwargs: Ignored.

    Returns:
        keras.Model: Input ``(batch, time, num_landmarks, 2)``, output ``(batch, time, 1)``
        speaking probabilities. Compiled with Adam and binary cross-entropy.
    """
    import keras
    from keras import layers

    inputs = keras.Input(shape=(None, num_landmarks, point_dims))
    x = layers.Reshape((-1, num_landmarks * point_dims))(inputs)
    x = layers.LSTM(lstm_dims, return_sequences=True, name='lstm')(x)
    x = layers.BatchNormalization(name='bn')(x)
    x = layers.Dense(dense_dims, activation='relu', name='dense')(x)
    outputs = layers.Dense(1, activation='sigmoid', name='out')(x)
    model = keras.Model(inputs, outputs, name=f'CausalFeatureLSTM_{num_landmarks}')
    model.compile(loss='binary_crossentropy', optimizer=keras.optimizers.Adam(1e-3),
                  metrics=['accuracy'])
    return model


@keras.saving.register_keras_serializable(package='asd4hri')
class CausalCrossAttention(keras.layers.Layer):
    """Causal cross-attention over the recent frames of another stream (#139).

    Every frame *t* of the query stream attends to frames *t-span+1 .. t* of the key/value
    stream (multi-head, scaled dot product, plus a learned bias per head and offset in the
    span). Frames before the start are masked. Costs O(span) per frame, so a whole track
    needs no T x T matrix, and a stream needs only the last ``span`` key/value frames.

    Args:
        units: Size of the query, key, value and output projections.
        heads: Attention heads (``units`` must be divisible by it).
        span: Frames of the key/value stream each frame sees, the current one included (the
            attention span; not the pipeline's ``window_size``).
    """

    def __init__(self, units=32, heads=4, span=10, **kwargs):
        """Store the sizes.

        Raises:
            ValueError: If ``units`` is not divisible by ``heads``.
        """
        span = kwargs.pop('window', span)          # models saved before the rename
        super().__init__(**kwargs)
        if units % heads:
            raise ValueError(f'units {units} not divisible by heads {heads}')
        self.units, self.heads, self.span = units, heads, span

    def build(self, input_shape):
        """Create the projections and the offset bias.

        Args:
            input_shape: ``[query_shape, kv_shape]``.
        """
        dq, dk = input_shape[0][-1], input_shape[1][-1]
        self.wq = self.add_weight(name='wq', shape=(dq, self.units))
        self.wk = self.add_weight(name='wk', shape=(dk, self.units))
        self.wv = self.add_weight(name='wv', shape=(dk, self.units))
        self.wo = self.add_weight(name='wo', shape=(self.units, self.units))
        self.offset_bias = self.add_weight(name='offset_bias', shape=(self.heads, self.span),
                                           initializer='zeros')

    def call(self, inputs):
        """Attend.

        Args:
            inputs: ``[query (B, T, dq), kv (B, T, dk)]``.

        Returns:
            Tensor ``(B, T, units)``.
        """
        from keras import ops
        q, kv = inputs
        w, h, dh = self.span, self.heads, self.units // self.heads
        b, t = ops.shape(q)[0], ops.shape(q)[1]
        qh = ops.reshape(ops.matmul(q, self.wq), (b, t, h, dh))
        k = ops.pad(ops.matmul(kv, self.wk), [[0, 0], [w - 1, 0], [0, 0]])
        v = ops.pad(ops.matmul(kv, self.wv), [[0, 0], [w - 1, 0], [0, 0]])
        # span position i is frame t - (w - 1) + i, the last one is frame t
        kw = ops.stack([k[:, i:i + t] for i in range(w)], axis=2)          # (B, T, W, units)
        vw = ops.stack([v[:, i:i + t] for i in range(w)], axis=2)
        kw = ops.reshape(kw, (b, t, w, h, dh))
        vw = ops.reshape(vw, (b, t, w, h, dh))
        logits = ops.einsum('bthd,btwhd->bthw', qh, kw) / float(np.sqrt(dh))
        logits = logits + self.offset_bias[None, None]                   # (B, T, H, W)
        frame = ops.arange(t)[:, None] + ops.arange(w)[None, :] - (w - 1)   # (T, W)
        valid = ops.cast(frame >= 0, logits.dtype)[None, :, None, :]
        logits = logits * valid + (1.0 - valid) * -1e9
        att = ops.softmax(logits, axis=-1)
        out = ops.einsum('bthw,btwhd->bthd', att, vw)
        return ops.matmul(ops.reshape(out, (b, t, self.units)), self.wo)

    def compute_output_shape(self, input_shape):
        """Output shape for the shapes of ``[query, key]``.

        Returns:
            tuple: ``(B, T, units)``.
        """
        return tuple(input_shape[0][:-1]) + (self.units,)

    def get_config(self):
        """The layer's configuration, for saving.

        Returns:
            dict: The base configuration plus ``units``, ``heads`` and ``span``.
        """
        return {**super().get_config(), 'units': self.units, 'heads': self.heads,
                'span': self.span}


@keras.saving.register_keras_serializable(package='asd4hri')
class CausalWindowCrossAttention(CausalCrossAttention):
    """Old name of ``CausalCrossAttention``, so that models saved before the rename load."""


FUSIONS = ('concat', 'xattn', 'xattn+concat')


def buildCausalAVFeatureLSTM(num_landmarks, audio_dims=52, audio_embed=16, lstm_dims=32,
                             dense_dims=512, audio_mean=None, audio_var=None, fusion='concat',
                             attn_units=32, heads=4, span=10, point_dims=2):
    """Build the causal audio-visual landmark LSTM (#139).

    ``buildCausalFeatureLSTM`` with a second input: the audio features of each frame
    (``asd4hri.av.frame_audio_features``), normalised with fixed statistics. The landmarks come
    first in the LSTM input, followed by the audio part, chosen by ``fusion``:

    * ``'concat'``: the audio embedded by a ReLU dense layer (``audio_embed`` units).
    * ``'xattn'``: causal cross-attention both ways (``CausalCrossAttention``): the
      embedded visual frame attends to the last ``span`` audio frames, the embedded audio
      frame to the last ``span`` visual frames of the same face.
    * ``'xattn+concat'``: both.

    Still causal and for any input length.

    Args:
        num_landmarks: Number of landmarks per frame (20 for lips, 68 for the whole face).
        point_dims: Values per landmark (2 for coordinates, 1 for ``shape_features``'s
            'distance').
        audio_dims: Audio features per frame.
        audio_embed: Units of the audio embedding.
        lstm_dims: Number of LSTM units.
        dense_dims: Number of units of the ReLU dense layer.
        audio_mean: Per-feature mean of the training audio, or None for 0.
        audio_var: Per-feature variance of the training audio, or None for 1.
        fusion: One of ``FUSIONS``.
        attn_units: Size of the visual/audio embeddings and the attention (cross-attention).
        heads: Attention heads.
        span: Frames each stream sees of the other one.

    Returns:
        keras.Model: Inputs ``(batch, time, num_landmarks, 2)`` and ``(batch, time,
        audio_dims)``, output ``(batch, time, 1)`` speaking probabilities. Compiled with Adam
        and binary cross-entropy.

    Raises:
        ValueError: If ``fusion`` is unknown.
    """
    import keras
    import numpy as np
    from keras import layers

    if fusion not in FUSIONS:
        raise ValueError(f'fusion must be one of {FUSIONS}, not {fusion!r}')
    mean = np.zeros(audio_dims, np.float32) if audio_mean is None else audio_mean
    var = np.ones(audio_dims, np.float32) if audio_var is None else audio_var
    landmarks = keras.Input(shape=(None, num_landmarks, point_dims), name='landmarks')
    audio = keras.Input(shape=(None, audio_dims), name='audio')
    x = layers.Reshape((-1, num_landmarks * point_dims))(landmarks)
    a = layers.Normalization(mean=mean, variance=var, name='audio_norm')(audio)
    parts = [x]
    if 'xattn' in fusion:
        ve = layers.Dense(attn_units, activation='relu', name='visual_embed')(x)
        ae = layers.Dense(attn_units, activation='relu', name='audio_embed')(a)
        parts.append(CausalCrossAttention(attn_units, heads, span,
                                                name='xattn_v2a')([ve, ae]))
        parts.append(CausalCrossAttention(attn_units, heads, span,
                                                name='xattn_a2v')([ae, ve]))
    if 'concat' in fusion:
        parts.append(layers.Dense(audio_embed, activation='relu', name='audio_dense')(a))
    x = layers.Concatenate(name='fuse')(parts)
    x = layers.LSTM(lstm_dims, return_sequences=True, name='lstm')(x)
    x = layers.BatchNormalization(name='bn')(x)
    x = layers.Dense(dense_dims, activation='relu', name='dense')(x)
    outputs = layers.Dense(1, activation='sigmoid', name='out')(x)
    model = keras.Model([landmarks, audio], outputs, name=f'CausalAVFeatureLSTM_{num_landmarks}')
    model.compile(loss='binary_crossentropy', optimizer=keras.optimizers.Adam(1e-3),
                  metrics=['accuracy'])
    return model


def init_av_from_visual(av_model, visual_model):
    """Start an audio-visual landmark LSTM from a trained visual one (#139).

    Copies the LSTM, batch-norm and dense weights. The LSTM's input rows of the audio embedding
    are set to 0, so the new model gives exactly the visual model's outputs until training
    changes them.

    Args:
        av_model: From ``buildCausalAVFeatureLSTM``.
        visual_model: A trained ``buildCausalFeatureLSTM`` with the same landmarks and units.
    """
    import numpy as np
    kernel, recurrent, bias = visual_model.get_layer('lstm').get_weights()
    av_kernel = av_model.get_layer('lstm').get_weights()[0]
    new_kernel = np.zeros_like(av_kernel)
    new_kernel[:kernel.shape[0]] = kernel
    av_model.get_layer('lstm').set_weights([new_kernel, recurrent, bias])
    for name in ('bn', 'dense', 'out'):
        av_model.get_layer(name).set_weights(visual_model.get_layer(name).get_weights())


def normalize_shape_frames(landmarks):
    """Normalize landmarks frame by frame, using no information from other frames (#45).

    Each frame is centred on the mean of its landmarks and scaled by its largest absolute
    coordinate, so it lies in [-1, 1]. Unlike ``NormalizeShapeSample``, which uses the first
    frame and the maximum over the whole sample, this is causal and independent of the length.

    Args:
        landmarks: Array of shape ``(..., num_landmarks, 2)``.

    Returns:
        numpy.ndarray: Float32 array of the same shape.
    """
    import numpy as np
    x = np.asarray(landmarks, dtype=np.float32)
    x = x - x.mean(axis=-2, keepdims=True)
    scale = np.abs(x).max(axis=(-2, -1), keepdims=True)
    return x / np.maximum(scale, 1e-6)


NORMALIZATIONS = ('max', 'roll', 'distance')


def shape_features(landmarks, feature_type='LipShape', normalization='max'):
    """Per-frame (causal) model input from landmarks (#45, #139).

    Args:
        landmarks: ``(..., 68, 2)`` dlib points or ``(..., 20, 2)`` lip points in dlib's order
            48-67 (e.g. the face mesh lips of ``asd4hri.mesh``).
        feature_type: 'LipShape' (the 20 lip points) or 'FaceShape' (all 68).
        normalization: One of ``NORMALIZATIONS``:

            * 'max': ``normalize_shape_frames`` (centred on the mean point, divided by the
              largest absolute coordinate).
            * 'roll': relative to the mouth centre (mean of the lip points), rotated so that the
              mouth corners (points 48 and 54) lie on a horizontal line, divided by the mouth
              width. Invariant to position, scale and head roll.
            * 'distance': Euclidean distance of every point to the mouth centre divided by the
              mouth width, one value per point.

    Returns:
        numpy.ndarray: Float32 ``(..., points, 2)``, or ``(..., points, 1)`` for 'distance'.

    Raises:
        ValueError: For an unknown normalization or FaceShape without 68 points.
    """
    x = np.asarray(landmarks, dtype=np.float32)
    n = x.shape[-2]
    if feature_type == 'FaceShape' and n != 68:
        raise ValueError(f'FaceShape needs 68 landmarks, not {n}')
    if feature_type == 'LipShape' and n == 68:
        x = x[..., 48:68, :]
    if normalization == 'max':
        return normalize_shape_frames(x)
    lips = x[..., 48:68, :] if x.shape[-2] == 68 else x
    centre = lips.mean(axis=-2, keepdims=True)
    corners = lips[..., 6, :] - lips[..., 0, :]                       # points 54 - 48
    width = np.maximum(np.linalg.norm(corners, axis=-1), 1e-6)[..., None, None]
    rel = (x - centre) / width
    if normalization == 'distance':
        return np.linalg.norm(rel, axis=-1, keepdims=True).astype(np.float32)
    if normalization == 'roll':
        angle = np.arctan2(corners[..., 1], corners[..., 0])[..., None]
        cos, sin = np.cos(angle), np.sin(angle)
        xr = rel[..., 0] * cos + rel[..., 1] * sin
        yr = -rel[..., 0] * sin + rel[..., 1] * cos
        return np.stack([xr, yr], axis=-1).astype(np.float32)
    raise ValueError(f'normalization must be one of {NORMALIZATIONS}, not {normalization!r}')


class StreamingFeatureLSTM:
    """Run a ``buildCausalFeatureLSTM`` model one frame at a time, in numpy (#45).

    Keeps one LSTM state per entity, so each new frame costs one LSTM step regardless of how
    many frames came before. Gives the same outputs as running the Keras model on the whole
    sequence.

    Args:
        model: A trained ``buildCausalFeatureLSTM`` Keras model.
    """

    def __init__(self, model):
        """Copy the weights out of the Keras model."""
        import numpy as np
        lstm = model.get_layer('lstm')
        self.kernel, self.recurrent, self.bias = (np.asarray(w) for w in lstm.get_weights())
        self.units = self.recurrent.shape[0]
        gamma, beta, mean, var = model.get_layer('bn').get_weights()
        eps = model.get_layer('bn').epsilon
        self.bn_scale = gamma / np.sqrt(var + eps)
        self.bn_shift = beta - mean * self.bn_scale
        self.w1, self.b1 = model.get_layer('dense').get_weights()
        self.w2, self.b2 = model.get_layer('out').get_weights()
        self.states = {}
        # audio-visual model (#139): the audio embedding of the frame, shared by all faces
        names = [layer.name for layer in model.layers]
        self.concat = 'audio_dense' in names
        self.xattn = 'xattn_v2a' in names
        self.audio = self.concat or self.xattn
        if self.audio:
            norm = model.get_layer('audio_norm')
            mean = np.asarray(norm.mean, np.float32).reshape(-1)
            std = np.sqrt(np.asarray(norm.variance, np.float32).reshape(-1))
            self.audio_mean, self.audio_std = mean, np.maximum(std, 1e-7)
        if self.concat:
            self.wa, self.ba = model.get_layer('audio_dense').get_weights()
        if self.xattn:
            # cross-attention: per entity the last `span` (visual, audio) embeddings
            self.wve, self.bve = model.get_layer('visual_embed').get_weights()
            self.wae, self.bae = model.get_layer('audio_embed').get_weights()
            self.attn = {}
            for name in ('xattn_v2a', 'xattn_a2v'):
                layer = model.get_layer(name)
                wq, wk, wv, wo, bias = (np.asarray(w, np.float32) for w in layer.get_weights())
                self.attn[name] = (wq, wk, wv, wo, bias)
                self.span, self.heads = layer.span, layer.heads
            self.history = {}

    def embed_audio(self, features):
        """Audio embedding of one frame, computed once and shared by all its faces.

        Args:
            features: ``(audio_dims,)`` audio features of the frame.

        Returns:
            numpy.ndarray: ``(audio_embed,)`` float32.
        """
        import numpy as np
        x = (np.asarray(features, np.float32) - self.audio_mean) / self.audio_std
        parts = []
        if self.xattn:
            parts.append(np.maximum(0.0, x @ self.wae + self.bae))
        if self.concat:
            parts.append(np.maximum(0.0, x @ self.wa + self.ba))
        return np.concatenate(parts).astype(np.float32)

    def _attend(self, name, query, keys):
        """One ``CausalCrossAttention`` step.

        Args:
            name: The layer.
            query: ``(units,)`` embedding of the current frame.
            keys: ``(n, units)`` embeddings of the last ``n <= span`` frames, oldest first.

        Returns:
            numpy.ndarray: ``(units,)``.
        """
        import numpy as np
        wq, wk, wv, wo, bias = self.attn[name]
        h = self.heads
        dh = wq.shape[1] // h
        n = len(keys)
        q = (query @ wq).reshape(h, dh)
        k = (keys @ wk).reshape(n, h, dh)
        v = (keys @ wv).reshape(n, h, dh)
        logits = np.einsum('hd,nhd->hn', q, k) / np.sqrt(dh) + bias[:, self.span - n:]
        att = np.exp(logits - logits.max(axis=1, keepdims=True))
        att /= att.sum(axis=1, keepdims=True)
        return np.einsum('hn,nhd->hd', att, v).reshape(-1) @ wo

    @staticmethod
    def _sigmoid(x):
        import numpy as np
        return 1.0 / (1.0 + np.exp(-x))

    def step(self, frames, ids, audio=None):
        """Advance the given entities by one frame.

        Args:
            frames: Array ``(n, num_landmarks, 2)`` of normalized landmarks, one per entity.
            ids: Entity ids, one per frame.
            audio: For an audio-visual model, the frame's audio embedding (``embed_audio``),
                the same for every entity.

        Returns:
            numpy.ndarray: ``(n,)`` speaking probabilities for these frames.

        Raises:
            ValueError: If an audio-visual model gets no audio.
        """
        import numpy as np
        x = np.asarray(frames, dtype=np.float32).reshape(len(ids), -1)
        if self.audio:
            if audio is None:
                raise ValueError('the audio-visual landmark model needs the audio embedding')
            parts = [x]
            if self.xattn:
                units = self.wae.shape[1]
                ae = audio[:units]
                ve = np.maximum(0.0, x @ self.wve + self.bve)
                v2a, a2v = [], []
                for k, key in enumerate(ids):
                    hist = self.history.setdefault(key, [])
                    hist.append((ve[k], ae))
                    del hist[:-self.span]
                    v2a.append(self._attend('xattn_v2a', ve[k], np.stack([e[1] for e in hist])))
                    a2v.append(self._attend('xattn_a2v', ae, np.stack([e[0] for e in hist])))
                parts += [np.stack(v2a), np.stack(a2v)]
                audio = audio[units:]
            if self.concat:
                parts.append(np.broadcast_to(audio, (len(ids), len(audio))))
            x = np.concatenate(parts, axis=1).astype(np.float32)
        u = self.units
        h = np.stack([self.states.get(i, (np.zeros(u, np.float32),) * 2)[0] for i in ids])
        c = np.stack([self.states.get(i, (np.zeros(u, np.float32),) * 2)[1] for i in ids])
        z = x @ self.kernel + h @ self.recurrent + self.bias      # Keras gate order: i, f, c, o
        i_g = self._sigmoid(z[:, :u])
        f_g = self._sigmoid(z[:, u:2 * u])
        c = f_g * c + i_g * np.tanh(z[:, 2 * u:3 * u])
        h = self._sigmoid(z[:, 3 * u:]) * np.tanh(c)
        for k, key in enumerate(ids):
            self.states[key] = (h[k], c[k])
        self.last_h = h
        y = np.maximum(0.0, (h * self.bn_scale + self.bn_shift) @ self.w1 + self.b1)
        return self._sigmoid(y @ self.w2 + self.b2).reshape(-1)

    def forget(self, ids):
        """Drop the state of the given entities (e.g. faces that left the frame)."""
        for key in ids:
            self.states.pop(key, None)
            if self.xattn:
                self.history.pop(key, None)

    def reset(self):
        """Drop all states."""
        self.states = {}
        if self.xattn:
            self.history = {}


def scene_features(states, video, frame):
    """Per-row scene features: own state plus mean and max over the other faces of the frame (#139).

    Args:
        states: ``(N, D)`` per-face states (``StreamingFeatureLSTM.last_h`` and the score as
            last column).
        video: ``(N,)`` video index of each row.
        frame: ``(N,)`` frame of each row.

    Returns:
        numpy.ndarray: ``(N, 3 D + 1)`` float32: own state, mean and max of the others' states
        (zeros without others) and ``log1p`` of the number of other faces.
    """
    order = np.lexsort((frame, video))
    s = np.asarray(states, np.float32)[order]
    key = np.asarray(video)[order].astype(np.int64) * 10_000_000 + np.asarray(frame)[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    sizes = np.diff(np.r_[starts, len(key)])
    group = np.repeat(np.arange(len(starts)), sizes)
    n = sizes[group][:, None].astype(np.float32)
    total = np.add.reduceat(s, starts, axis=0)[group]
    mean_others = np.where(n > 1, (total - s) / np.maximum(n - 1, 1), 0)
    top = np.maximum.reduceat(s, starts, axis=0)[group]
    is_top = s >= top
    second = np.maximum.reduceat(np.where(is_top, -np.inf, s), starts, axis=0)[group]
    max_others = np.where(is_top, second, top)
    max_others = np.where((n > 1) & np.isfinite(max_others), max_others, 0)
    out = np.concatenate([s, mean_others, max_others, np.log1p(n - 1)], axis=1)
    result = np.empty_like(out)
    result[order] = out
    return result


class SceneHead:
    """Rescore all faces of one frame against each other, in numpy (#139).

    Runs a scene head of ``train_scene_head`` (``Normalization`` and ``Dense`` layers) on the
    ``scene_features`` of the faces of one frame.

    Args:
        model: The scene head Keras model, or the path of its ``.keras`` file.
    """

    def __init__(self, model):
        """Copy the weights out of the Keras model."""
        if not isinstance(model, keras.Model):
            model = load_model(model)
        self.layers = []
        for layer in model.layers:
            if isinstance(layer, keras.layers.Normalization):
                mean = np.asarray(layer.mean, np.float32).reshape(-1)
                std = np.sqrt(np.asarray(layer.variance, np.float32).reshape(-1))
                self.layers.append(('norm', mean, np.maximum(std, 1e-7)))
            elif isinstance(layer, Dense):
                w, b = layer.get_weights()
                self.layers.append((layer.activation.__name__, w, b))
        self.dims = model.inputs[0].shape[-1]

    def __call__(self, states):
        """New scores for the faces of one frame.

        Args:
            states: ``(n, D)`` per-face states of the frame, the score as last column.

        Returns:
            numpy.ndarray: ``(n,)`` speaking probabilities.
        """
        n = len(states)
        return self.rows(scene_features(states, np.zeros(n), np.zeros(n)))

    def rows(self, x):
        """Scores of precomputed ``scene_features`` rows.

        Args:
            x: ``(N, dims)`` scene features.

        Returns:
            numpy.ndarray: ``(N,)`` speaking probabilities.
        """
        for kind, a, b in self.layers:
            if kind == 'norm':
                x = (x - a) / b
            else:
                x = x @ a + b
                x = np.maximum(x, 0.0) if kind == 'relu' else (
                    1.0 / (1.0 + np.exp(-x)) if kind == 'sigmoid' else x)
        return x.reshape(-1)
