"""Context-conditioned 0..4-copy calibration, with a matched six-signal control."""
import numpy as np
import tensorflow as tf
from pifw_probability_calibration import PublicDiscardSignals, FiveClassCalibration

CONDITION_NAMES = ['riichi', 'meld_count_over4', 'concealed_size_over14',
                   'river_count_over24', 'remaining_pool_over136', 'river_at_least12']
SIGNAL_WIDTH = 48
CACHED_SIGNAL_WIDTH = 12


def expand_interactions(signals):
    interactions = tf.reshape(signals[:, :, :6, None]*signals[:, :, None, 6:12], [-1, 34, 36])
    return tf.concat([signals, interactions], axis=-1)


@tf.keras.utils.register_keras_serializable(package='PIFW')
class ContextInteractions(tf.keras.layers.Layer):
    def call(self, signals):
        return expand_interactions(signals)


@tf.keras.utils.register_keras_serializable(package='PIFW')
class PublicContextSignals(tf.keras.layers.Layer):
    def __init__(self, feature_names, **kwargs):
        super().__init__(**kwargs)
        self.feature_names = list(feature_names)
        self.original = PublicDiscardSignals(feature_names)
        self.target = self.feature_names.index('target_relative_1')
        self.river_starts = [self.feature_names.index(f'seat{s}_river_1') for s in range(1, 4)]
        self.riichi_indices = [self.feature_names.index(f'seat{s}_riichi') for s in range(1, 4)]
        self.meld_indices = [self.feature_names.index(f'seat{s}_meld_count') for s in range(1, 4)]

    def build(self, input_shape):
        self.original.build(input_shape)
        super().build(input_shape)

    def call(self, rows):
        original = self.original(rows)
        seat = tf.argmax(rows[:, self.target:self.target+3], axis=1, output_type=tf.int32)
        tile = tf.range(34)[None, :]
        rivers = tf.gather(rows, tf.gather(tf.constant(self.river_starts), seat)[:, None]+tile, batch_dims=1)
        river_count = tf.reduce_sum(rivers, axis=1)
        riichi = tf.gather(rows, tf.gather(tf.constant(self.riichi_indices), seat), batch_dims=1)
        melds = tf.gather(rows, tf.gather(tf.constant(self.meld_indices), seat), batch_dims=1)
        conditions = tf.stack([riichi, melds/4., rows[:, -1]/14.,
            tf.minimum(river_count, 24.)/24., tf.reduce_sum(rows[:, -35:-1], axis=1)/136.,
            tf.cast(river_count >= 12, tf.float32)], axis=-1)
        broadcast = tf.broadcast_to(conditions[:, None, :], [tf.shape(rows)[0], 34, 6])
        return expand_interactions(tf.concat([original, broadcast], axis=-1))

    def get_config(self):
        return {**super().get_config(), 'feature_names': self.feature_names}


def compile_pair(model, optimizer):
    model.compile(optimizer=optimizer,
        loss={k: tf.keras.losses.SparseCategoricalCrossentropy() for k in ['control', 'context']},
        metrics={k: [tf.keras.metrics.SparseCategoricalAccuracy(name='count_accuracy'),
                     tf.keras.metrics.SparseCategoricalCrossentropy(name='nll')]
                 for k in ['control', 'context']})
    return model


def build_pair(base, feature_names, learning_rate=.001, regularization=1e-5):
    base.trainable = False
    inputs = tf.keras.Input((len(feature_names),), name='features')
    probabilities = base(inputs, training=False)
    signals = PublicContextSignals(feature_names, name='public_context_signals')(inputs)
    control = FiveClassCalibration(regularization, name='control_calibration')([probabilities, signals[:, :, :6]])
    context = FiveClassCalibration(regularization, name='context_calibration')([probabilities, signals])
    model = tf.keras.Model(inputs, dict(control=control, context=context), name='matched_context_calibration')
    return compile_pair(model, tf.keras.optimizers.Adam(learning_rate))


def cached_pair_head(model):
    p = tf.keras.Input((34, 5), name='fixed_probabilities')
    cached = tf.keras.Input((34, CACHED_SIGNAL_WIDTH), name='fixed_context_signals')
    signals = ContextInteractions()(cached)
    output = dict(control=model.get_layer('control_calibration')([p, signals[:, :, :6]]),
                  context=model.get_layer('context_calibration')([p, signals]))
    return compile_pair(tf.keras.Model([p, cached], output), model.optimizer)


def signal_names():
    original = ['same_tile_discard', 'nearby_discard', 'river_suit_bias', 'meld_suit_bias',
                'river_suit_bias_phase', 'meld_suit_bias_phase']
    return original + CONDITION_NAMES + [f'{s}*{c}' for s in original for c in CONDITION_NAMES]
