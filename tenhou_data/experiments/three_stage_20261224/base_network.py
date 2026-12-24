import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'; os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(1)
from shared import *


def make(config, seed):
    """本研究モデルの土台。河考慮モデル（river）の計算に、捨て方と進行度に応じた追加分（phase）を足す。"""
    tf.keras.utils.set_random_seed(seed); norm = json.load(open(BASE / 'normalization.json'))
    kinds = np.arange(34)[:, None]; near = kinds + np.array([-2, -1, 1, 2])[None]
    valid = (kinds < 27) & (near >= 0) & (near < 27) & (near // 9 == kinds // 9)
    clipped = np.clip(near, 0, 33); indices = np.array([s + clipped for s in (139, 210, 281)])
    D = tf.keras.layers.Dense

    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='count_mlp')
            self.a = D(256, activation='gelu'); self.d1 = tf.keras.layers.Dropout(.1)
            self.b = D(256, activation='gelu'); self.d2 = tf.keras.layers.Dropout(.1)
            self.out = D(510)
            self.local_hidden = D(16, activation='gelu', use_bias=False)
            self.local_out = D(5, use_bias=False, kernel_initializer='zeros')
            if config == 'phase':
                self.late_hidden = D(16, activation='gelu', use_bias=False)
                self.late_out = D(5, use_bias=False, kernel_initializer='zeros')

        def call(self, inputs, training=False):
            g, timing, state = inputs
            h = (g - tf.constant(norm['mean'], tf.float32)) * tf.constant(norm['scale'], tf.float32)
            h = self.d1(self.a(h), training=training); h = self.d2(self.b(h), training=training)
            logits = tf.reshape(self.out(h), [-1, 3, 34, 5])
            local = tf.gather(g, tf.constant(indices, tf.int32), axis=1) / 4. * tf.constant(valid[None, None], tf.float32)
            logits += self.local_out(self.local_hidden(local))
            if config == 'phase':
                t = tf.gather(tf.cast(timing, tf.float32) / 4., tf.constant(clipped, tf.int32), axis=2)
                t = tf.reshape(t * tf.constant(valid[None, None, :, :, None], tf.float32), [-1, 3, 34, 32])
                s = state[:, :, None, :]                        # 進行度・リーチ・鳴き
                t = tf.concat([t, t * s[..., 1:2], t * s[..., 2:3]], -1)
                logits += s[..., :1] * self.late_out(self.late_hidden(t))
            r = g[:, 355:389][:, None, :, None]; size = g[:, 390:393][:, :, None, None]; k = tf.cast(tf.range(5), tf.float32)[None, None, None]
            total = tf.reduce_sum(r, axis=2, keepdims=True)
            allowed = (k <= r) & (k <= size) & (size - k <= total - r) & (size >= 0)
            return tf.nn.log_softmax(tf.where(allowed, logits, tf.constant(-1e9)), -1)
    return Model()
