"""手牌予測。python hand.py train 種類 初期値 / python hand.py predict 種類 初期値 局面"""
from core import *
import math, time
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4); tf.config.threading.set_inter_op_parallelism_threads(1)


def pack(a, ix, config):
    t = np.asarray(a['timing'][ix]); t = nocut(t) if config == 'nocut' else t
    return np.concatenate([a['x'][ix].astype(np.float32), a['extra'][ix][:, :20]], 1), t, np.asarray(a['state'][ix])


def common_np(t, s):
    t = t.astype(np.float32); c = np.stack([t[..., 0::2].sum(-1), t[..., 1::2].sum(-1)], -1); s = s[:, :, None, None]
    return np.concatenate([v.reshape(len(t), -1) for v in (t, c * s[..., 1], c * s[..., 2])], 1)


def norms(config):
    p = HERE / f"cache/norm_{'nocut' if config == 'nocut' else 'full'}.json"
    if not p.exists():
        a = load('hand_train'); _, t, s = pack(a, slice(None), config); v = common_np(t, s)
        save(p, dict(mean=v.mean(0, dtype=np.float64).tolist(), scale=(1 / np.maximum(v.std(0, dtype=np.float64), .1)).tolist()))
    return read(p)


def load(role):
    if role.startswith('hand_'): d = PHASE / 'cache' / role[5:]
    else: d = HERE / 'cache' / role
    return {k: np.load(d / f'{k}.npy', mmap_mode='r') for k in ('x', 'extra', 'timing', 'state') + (('y',) if (d / 'y.npy').exists() else ())}


def make(config, seed):
    tf.keras.utils.set_random_seed(seed); norm = read(BASE / 'normalization.json'); cn = norms(config)
    kinds = np.arange(34)[:, None]; near = kinds + np.array([-2, -1, 1, 2])[None]
    valid = (kinds < 27) & (near >= 0) & (near < 27) & (near // 9 == kinds // 9); clipped = np.clip(near, 0, 33)
    indices = np.array([s + clipped for s in (139, 210, 281)]); D = tf.keras.layers.Dense; C = lambda v: tf.constant(v, tf.float32)

    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='hand')
            self.a = D(256, activation='gelu'); self.d1 = tf.keras.layers.Dropout(.1); self.b = D(256, activation='gelu'); self.d2 = tf.keras.layers.Dropout(.1); self.out = D(510)
            if config != 'standard':
                self.local_hidden = D(16, activation='gelu', use_bias=False); self.local_out = D(5, use_bias=False, kernel_initializer='zeros')
            if config in ('research', 'nocut'):
                self.late_hidden = D(16, activation='gelu', use_bias=False); self.late_out = D(5, use_bias=False, kernel_initializer='zeros')

        def call(self, inputs, training=False):
            g, timing, state = inputs; T = tf.cast(timing, tf.float32); n = tf.shape(g)[0]
            c = tf.stack([tf.reduce_sum(T[..., 0::2], -1), tf.reduce_sum(T[..., 1::2], -1)], -1); s = state[:, :, None, None]
            common = tf.concat([tf.reshape(v, [n, w]) for v, w in ((T, 816), (c * s[..., 1], 204), (c * s[..., 2], 204))], 1)
            h = tf.concat([(g - C(norm['mean'])) * C(norm['scale']), (common - C(cn['mean'])) * C(cn['scale'])], 1)
            h = self.d1(self.a(h), training=training); h = self.d2(self.b(h), training=training); logits = tf.reshape(self.out(h), [-1, 3, 34, 5])
            if config != 'standard':
                logits += self.local_out(self.local_hidden(tf.gather(g, tf.constant(indices, tf.int32), axis=1) / 4. * C(valid[None, None])))
            if config in ('research', 'nocut'):
                t = tf.reshape(tf.gather(T / 4., tf.constant(clipped, tf.int32), axis=2) * C(valid[None, None, :, :, None]), [-1, 3, 34, 32]); z = state[:, :, None, :]
                logits += z[..., :1] * self.late_out(self.late_hidden(tf.concat([t, t * z[..., 1:2], t * z[..., 2:3]], -1)))
            r = g[:, 355:389][:, None, :, None]; size = g[:, 390:393][:, :, None, None]; k = tf.cast(tf.range(5), tf.float32)[None, None, None]
            total = tf.reduce_sum(r, axis=2, keepdims=True); allowed = (k <= r) & (k <= size) & (size - k <= total - r) & (size >= 0)
            return tf.nn.log_softmax(tf.where(allowed, logits, tf.constant(-1e9)), -1)
    m = Model(); a = load('hand_train'); m(pack(a, slice(0, 4), config)); return m


SPEC = (tf.TensorSpec([None, 410], tf.float32), tf.TensorSpec([None, 3, 34, 8], tf.uint8), tf.TensorSpec([None, 3, 3], tf.float32))


def train(config, seed, epochs=EPOCHS, limit=None, out=None):
    out = out or HERE / f'models/hand_{config}_{seed}'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists(): return
    a, v = load('hand_train'), load('hand_development'); m = make(config, seed)
    a = {k: np.asarray(z[:limit]) for k, z in a.items()}
    opt = tf.keras.optimizers.AdamW(.001, weight_decay=.0001); opt.build(m.trainable_variables)
    @tf.function(input_signature=[SPEC, tf.TensorSpec([None, 3, 34], tf.uint8)])
    def step(f, y):
        with tf.GradientTape() as tape: loss = -tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y, tf.int32), 5) * m(f, training=True), -1))
        grad, _ = tf.clip_by_global_norm(tape.gradient(loss, m.trainable_variables), 1.); opt.apply_gradients(zip(grad, m.trainable_variables)); return loss
    pred = tf.function(lambda f: m(f, training=False), input_signature=[SPEC]); history = []; best = None; start = time.time()
    for epoch in range(epochs):
        opt.learning_rate.assign(.001 * (.05 + .95 * .5 * (1 + math.cos(math.pi * epoch / 119)))); order = np.random.default_rng(seed + epoch).permutation(len(a['y'])); loss = 0.
        for i in range(0, len(order), 128): ix = order[i:i + 128]; loss += float(step(pack(a, ix, config), a['y'][ix])) * len(ix)
        total = cells = 0
        for i in range(0, len(v['y']), 256):
            y = np.asarray(v['y'][i:i + 256]); lp = pred(pack(v, slice(i, i + 256), config)).numpy(); total -= np.take_along_axis(lp, y[..., None].astype(int), -1).sum(dtype=np.float64); cells += y.size
        score = float(total / cells); assert math.isfinite(score); history.append(dict(epoch=epoch + 1, train=loss / len(order), development=score))
        if best is None or score < best[0]: best = (score, epoch + 1); m.save_weights(out / 'best.weights.h5')
    save(out / 'complete.json', dict(best_epoch=best[1], development=best[0], seconds=time.time() - start, parameters=m.count_params(), weights_sha256=sha(out / 'best.weights.h5'), history=history))
    print('手牌予測', config, seed, '最良', best[1], '周目', round(best[0], 5), round(time.time() - start), '秒', flush=True)


def predict(config, seed, role, folder=None):
    out = folder or HERE / f'models/hand_{config}_{seed}'; target = HERE / f'cache/{role}/hand_{config}_{seed}.npy'
    if target.exists(): return
    assert sha(out / 'best.weights.h5') == read(out / 'complete.json')['weights_sha256']
    m = make(config, seed); m.load_weights(out / 'best.weights.h5'); a = load(role); f = tf.function(lambda z: tf.exp(m(z)), input_signature=[SPEC])
    write(target, np.concatenate([f(pack(a, slice(i, i + 512), config)).numpy().astype(np.float16) for i in range(0, len(a['x']), 512)]))


if __name__ == '__main__':
    if sys.argv[1] == 'train': train(sys.argv[2], int(sys.argv[3]))
    else: predict(sys.argv[2], int(sys.argv[3]), sys.argv[4])
