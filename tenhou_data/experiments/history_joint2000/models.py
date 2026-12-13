"""Public-event Transformer and a normalized, constrained joint hand decoder."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import tensorflow as tf
from common import EVENTS, SEED
from data import EXTRA


def log_choose(a, k):
    a = tf.maximum(a, 0.)
    k = tf.minimum(tf.maximum(k, 0.), a)
    return tf.math.lgamma(a+1)-tf.math.lgamma(k+1)-tf.math.lgamma(a-k+1)


def hypergeometric(copies, total, need):
    k = tf.cast(tf.range(5), tf.float32)
    copies, total, need = copies[..., None], total[..., None], need[..., None]
    valid = (k <= copies) & (k <= need) & (need-k <= total-copies) & (need >= 0)
    prior = log_choose(copies, k)+log_choose(total-copies, need-k)-log_choose(total, need)
    return tf.where(valid, prior, tf.constant(-1e9, tf.float32))


def constrained_teacher_prior(x, extra, y):
    """Private prefixes are used only to score/teach P(y), never for predictions."""
    remaining = tf.cast(x[:, -35:-1], tf.float32)
    y = tf.cast(y, tf.float32)
    earlier_players = tf.cumsum(y, axis=1, exclusive=True)
    pool = remaining[:, None, :]-earlier_players
    before = tf.cumsum(y, axis=2, exclusive=True)
    need = extra[:, :3, None]-before
    total = tf.reverse(tf.cumsum(tf.reverse(pool, [-1]), axis=2), [-1])
    return tf.reshape(hypergeometric(pool, total, need), [-1, 102, 5])


class EventBlock(tf.keras.layers.Layer):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.attention = tf.keras.layers.MultiHeadAttention(4, width//4, dropout=dropout)
        self.drop1 = tf.keras.layers.Dropout(dropout)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.ff1 = tf.keras.layers.Dense(width*2, activation='gelu')
        self.ff2 = tf.keras.layers.Dense(width)
        self.drop2 = tf.keras.layers.Dropout(dropout)

    def call(self, x, valid, training=False):
        h = self.norm1(x)
        x = x+self.drop1(self.attention(h, h, attention_mask=valid[:, None, :], training=training), training=training)
        h = self.ff2(self.ff1(self.norm2(x)))
        return x+self.drop2(h, training=training)


class ResearchModel(tf.keras.Model):
    def __init__(self, variant, mean, variance, width=64, blocks=2):
        super().__init__(name=variant)
        self.variant = variant
        self.history = variant.startswith('history_joint')
        self.auxiliary = variant != 'history_joint'
        self.width = width
        self.feature_mean = tf.constant(np.asarray(mean, np.float32))
        self.feature_scale = tf.constant(1/np.sqrt(np.maximum(np.asarray(variance, np.float32), 1e-4)))
        self.static1 = tf.keras.layers.Dense(128, activation='gelu')
        self.static2 = tf.keras.layers.Dense(width, activation='gelu')
        self.dropout = tf.keras.layers.Dropout(.1)
        if self.history:
            self.embeddings = [tf.keras.layers.Embedding(n, width) for n in (5, 13, 35, 8, 5, 25)]
            self.position = tf.keras.layers.Embedding(EVENTS, width)
            self.blocks = [EventBlock(width, .1) for _ in range(blocks)]
            self.event_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
            self.combine = tf.keras.layers.Dense(width, activation='gelu')
            self.count_embedding = tf.keras.layers.Embedding(6, 16)
            self.tile_embedding = tf.keras.layers.Embedding(34, 16)
            self.seat_embedding = tf.keras.layers.Embedding(3, 8)
            self.decoder_context = tf.keras.layers.Dense(width, activation='tanh')
            self.decoder = tf.keras.layers.GRU(width, return_sequences=True, return_state=True,
                                             recurrent_initializer='glorot_uniform')
            self.decoder_output = tf.keras.layers.Dense(5, kernel_initializer='zeros', bias_initializer='zeros')
        self.marginal = tf.keras.layers.Dense(510, kernel_initializer='zeros', bias_initializer='zeros')
        self.shanten_head = tf.keras.layers.Dense(21)
        self.ron_head = tf.keras.layers.Dense(102, bias_initializer=tf.keras.initializers.Constant(-4.))
        self.union_head = tf.keras.layers.Dense(34, bias_initializer=tf.keras.initializers.Constant(-4.))

    def encode(self, inputs, training=False):
        x, extra, events = inputs['x'], inputs['extra'], inputs['events']
        normalized = (tf.concat([x, extra], -1)-self.feature_mean)*self.feature_scale
        h = self.static2(self.dropout(self.static1(normalized), training=training))
        if self.history:
            events = tf.cast(events, tf.int32)
            valid = events[:, :, 1] != 0
            e = sum(layer(events[:, :, i]) for i, layer in enumerate(self.embeddings))
            e = e+self.position(tf.range(tf.shape(events)[1]))[None, :, :]
            for block in self.blocks:
                e = block(e, valid, training=training)
            e = self.event_norm(e)
            pooled = tf.reduce_sum(e*tf.cast(valid[:, :, None], e.dtype), 1)/tf.maximum(1., tf.reduce_sum(tf.cast(valid, e.dtype), 1, keepdims=True))
            h = self.combine(tf.concat([h, pooled], -1))
        return h

    def outputs_from_context(self, h, x, extra):
        remaining = tf.broadcast_to(x[:, None, -35:-1], [tf.shape(x)[0], 3, 34])
        total = tf.reduce_sum(remaining, axis=2, keepdims=True)
        size = extra[:, :3, None]
        prior = hypergeometric(remaining, tf.broadcast_to(total, tf.shape(remaining)), tf.broadcast_to(size, tf.shape(remaining)))
        logits = tf.reshape(self.marginal(h), [-1, 3, 34, 5])+prior
        safe = tf.reshape(extra[:, 20:122]+extra[:, 122:224], [-1, 3, 34]) > 0
        ron_logits = tf.where(safe, -20., tf.reshape(self.ron_head(h), [-1, 3, 34]))
        union_logits = tf.where(tf.reduce_all(safe, axis=1), -20., self.union_head(h))
        return {'probabilities': tf.nn.softmax(logits, -1), 'shanten_logits': tf.reshape(self.shanten_head(h), [-1, 3, 7]),
                'ron_logits': ron_logits, 'union_logits': union_logits}

    def call(self, inputs, training=False):
        h = self.encode(inputs, training=training)
        outputs = self.outputs_from_context(h, inputs['x'], inputs['extra'])
        if self.history and 'teacher' in inputs:
            y = tf.cast(inputs['teacher'], tf.int32)
            flat = tf.reshape(y, [-1, 102])
            previous = tf.concat([tf.fill([tf.shape(flat)[0], 1], 5), flat[:, :-1]], 1)
            steps = tf.range(102)
            e = tf.concat([self.count_embedding(previous),
                          tf.broadcast_to(self.tile_embedding(steps%34)[None], [tf.shape(flat)[0], 102, 16]),
                          tf.broadcast_to(self.seat_embedding(steps//34)[None], [tf.shape(flat)[0], 102, 8]),
                          tf.broadcast_to(h[:, None], [tf.shape(flat)[0], 102, self.width])], -1)
            decoded, _ = self.decoder(e, initial_state=self.decoder_context(h), training=training)
            outputs['joint_logits'] = self.decoder_output(decoded)+constrained_teacher_prior(inputs['x'], inputs['extra'], y)
        return outputs

    @tf.function(reduce_retracing=True)
    def sample(self, x, extra, events, samples, seed):
        """Free-running decoder: previous predictions only, no true hand argument."""
        h = self.encode({'x': x, 'extra': extra, 'events': events}, training=False)
        batch = tf.shape(x)[0]
        h = tf.repeat(h, samples, axis=0)
        remaining = tf.repeat(x[:, -35:-1], samples, axis=0)
        sizes = tf.repeat(extra[:, :3], samples, axis=0)
        state = self.decoder_context(h)
        previous = tf.fill([tf.shape(h)[0]], 5)
        answers = tf.TensorArray(tf.int32, size=102)
        pool = remaining
        need = sizes[:, 0]
        current = tf.zeros_like(pool)
        for step in tf.range(102):
            tile = step%34
            seat = step//34
            if tf.equal(tile, 0):
                need = sizes[:, seat]
                current = tf.zeros_like(pool)
            e = tf.concat([self.count_embedding(previous),
                           tf.broadcast_to(self.tile_embedding(tile)[None], [tf.shape(h)[0], 16]),
                           tf.broadcast_to(self.seat_embedding(seat)[None], [tf.shape(h)[0], 8]), h], -1)
            decoded, states = self.decoder.cell(e, [state], training=False)
            state = states[0]
            prior = hypergeometric(pool[:, tile], tf.reduce_sum(pool[:, tile:], 1), need)
            logits = self.decoder_output(decoded)+prior
            pick = tf.random.stateless_categorical(logits, 1, seed=tf.stack([tf.cast(seed, tf.int32), step]))[:, 0]
            pick = tf.cast(pick, tf.int32)
            answers = answers.write(step, pick)
            current = current+tf.cast(pick[:, None], tf.float32)*tf.one_hot(tile, 34)[None]
            need -= tf.cast(pick, tf.float32)
            previous = pick
            if tf.equal(tile, 33):
                tf.debugging.assert_equal(need, tf.zeros_like(need))
                pool -= current
                tf.debugging.assert_greater_equal(pool, 0.)
        result = tf.transpose(answers.stack(), [1, 0])
        return tf.reshape(result, [batch, samples, 3, 34])


def losses(model, truth, outputs):
    y = tf.cast(truth['y'], tf.int32)
    p = outputs['probabilities']
    marginal = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y, p))
    joint = tf.constant(0.)
    if model.history:
        joint = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(tf.reshape(y, [-1, 102]), outputs['joint_logits'], from_logits=True))
    shanten = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(tf.cast(truth['shanten'], tf.int32), outputs['shanten_logits'], from_logits=True))
    mask = tf.cast(truth['candidates'], tf.float32)
    ron_truth = tf.cast(truth['ron'], tf.float32)
    union_truth = tf.cast(truth['union'], tf.float32)
    # Unweighted proper log loss; rare positives are not distorted by oversampling.
    ron = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=ron_truth, logits=outputs['ron_logits'])*mask[:, None])/tf.maximum(1., 3*tf.reduce_sum(mask))
    union = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=union_truth, logits=outputs['union_logits'])*mask)/tf.maximum(1., tf.reduce_sum(mask))
    total = marginal+joint+(.25*shanten+.5*ron+.5*union if model.auxiliary else 0.)
    return {'total': total, 'marginal_nll': marginal, 'joint_nll': joint, 'shanten_nll': shanten,
            'ron_nll': ron, 'union_nll': union}
