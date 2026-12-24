"""Learn the conditional probability of 0..4 concealed copies for each tile."""
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='PIFW')
class TileCountDistribution(tf.keras.layers.Layer):
    """Hypergeometric public-information prior plus learned logits; mask impossible counts."""
    def call(self, inputs):
        features, adjustment = inputs
        remaining = features[:, -35:-1, None]
        total = tf.reduce_sum(remaining, axis=1, keepdims=True)
        size = features[:, -1:, None]
        count = tf.reshape(tf.range(5, dtype=features.dtype), (1, 1, 5))
        def log_choose(a, k):
            safe_a = tf.maximum(a, 0.)
            safe_k = tf.minimum(tf.maximum(k, 0.), safe_a)
            return (tf.math.lgamma(safe_a + 1.) - tf.math.lgamma(safe_k + 1.)
                    - tf.math.lgamma(safe_a - safe_k + 1.))
        log_prior = (log_choose(remaining, count)
                     + log_choose(total - remaining, size - count)
                     - log_choose(total, size))
        valid = ((count <= remaining) & (count <= size)
                 & (size - count <= total - remaining))
        logits = tf.reshape(adjustment, (-1, 34, 5)) + log_prior
        return tf.nn.softmax(tf.where(valid, logits, tf.cast(-1e9, features.dtype)), axis=-1)


def expected_counts(probabilities):
    return np.asarray(probabilities) @ np.arange(5, dtype=np.float32)


def build_distribution_model(mean, variance, width=64, learning_rate=0.001):
    keras = tf.keras
    inputs = keras.Input((len(mean),), name='features')
    x = keras.layers.Normalization(mean=mean, variance=variance)(inputs)
    for units in (width, max(8, width // 2)):
        x = keras.layers.Dense(units, activation='relu', kernel_regularizer=keras.regularizers.L2(.001))(x)
        x = keras.layers.Dropout(.15)(x)
    adjustment = keras.layers.Dense(34 * 5, kernel_initializer='zeros', bias_initializer='zeros')(x)
    probabilities = TileCountDistribution(name='count_probabilities')([inputs, adjustment])
    model = keras.Model(inputs, probabilities)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss=keras.losses.SparseCategoricalCrossentropy(),
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name='count_accuracy')])
    return model
