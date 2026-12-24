"""危険牌の直接予測。python danger.py 種類 初期値"""
from core import *
import time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(RON)); from features import Rows, NEAR, VALID; sys.path.remove(str(RON))
import tensorflow as tf
if __name__ == '__main__': tf.config.threading.set_intra_op_parallelism_threads(8); tf.config.threading.set_inter_op_parallelism_threads(1)
NAMES = np.array(read(RON / 'cache/columns.json')); NEW = ['time_self'] * 24 + ['time_near'] * 32 + ['hand2'] * 12 + ['tenpai']


def mask(config):
    names = np.concatenate([NAMES, NEW]); on = np.ones(len(names), np.float32); st = np.flatnonzero(names == 'state'); tb = np.flatnonzero(names == 'table')
    on[names == 'hand'] = 0; on[st[5]] = 0; on[tb[4:6]] = 0                   # 前回の手牌予測・親・本場と供託は使わない
    if config != 'score': on[st[[3, 4, 9]]] = 0                              # 一発・ダブルリーチ・点数差
    if config == 'standard': on[np.isin(names, ('river_near', 'time_near', 'hand2', 'tenpai'))] = 0
    if config == 'nocut': on[names == 'cut'] = 0
    return on


class Data:
    def __init__(self, role, config, seed):
        d = HERE / 'cache' / role; self.f = Rows((HERE if role == 'final' else RON) / f'cache/{role}_f.npy'); self.t = np.load(d / 'timing.npy'); hand = 'nocut' if config == 'nocut' else 'old' if config == 'oldhand' else 'research'
        if config == 'nocut': self.t = nocut(self.t)
        self.h = np.load(d / f'hand_{hand}_{seed}.npy') if config != 'standard' else None
        self.p = np.load(d / f"tenpai_{'nocut' if config == 'nocut' else 'research'}_{seed}.npy") if config != 'standard' else None
        self.y = {k: np.load(d / f'{k}.npy') for k in ('ron', 'union', 'candidates', 'game')}; x = np.load(d / 'x.npy', mmap_mode='r'); s = NAMES.tolist().index('safe')
        safe = np.concatenate([self.f.get(i, i + 2048)[..., s] > 0 for i in range(0, len(self.f), 2048)]); assert not (self.y['ron'].astype(bool) & safe).any()
        self.use = ~safe & ((x[:, :34] + x[:, 355:389]) > 0)[:, None]

    def rows(self, ids, base, u):
        """ids: 局面番号、base: 前回の特徴量、u: 使う（相手,牌）"""
        i, o, k = np.nonzero(u); g = ids[i]; near = NEAR[k]; ok = VALID[k]; t = self.t[g[:, None], o[:, None], near] * ok[..., None] / 2.
        parts = [base[i, o, k].astype(np.float32), t[:, [0, 3, 6]].reshape(len(i), 24), t[:, [1, 2, 4, 5]].reshape(len(i), 32)]
        if self.h is None: parts.append(np.zeros((len(i), 13), np.float32))
        else: h = self.h[g[:, None], o[:, None], near].astype(np.float32); parts += [h[:, 3], (h * np.arange(5)).sum(-1) * ok / 2, self.p[g, o][:, None]]
        return np.concatenate(parts, 1).astype(np.float32)


def network(config, width, seed):
    tf.keras.utils.set_random_seed(seed); i = tf.keras.Input((width,)); h = i * mask(config)
    for u in (128, 64): h = tf.keras.layers.Dropout(.1)(tf.keras.layers.Dense(u, activation='gelu')(h))
    return tf.keras.Model(i, tf.keras.layers.Dense(1, bias_initializer=tf.keras.initializers.Constant(-4.))(h)[:, 0])


def predict(m, d):
    p = np.zeros(d.use.shape, np.float32); fn = tf.function(lambda v: tf.sigmoid(m(v, training=False)), input_signature=[tf.TensorSpec([None, len(NAMES) + len(NEW)], tf.float32)])
    for i in range(0, len(p), 512): u = d.use[i:i + 512]; p[i:i + 512][u] = fn(d.rows(np.arange(i, i + len(u)), d.f.get(i, i + 512), u)).numpy()
    return p


def union_loss(p, y):
    c = y['candidates'].astype(bool); q = np.clip(1 - np.prod(1 - p, 1), 1e-6, 1 - 1e-6)[c]; t = y['union'][c]; return float(-(t * np.log(q) + (1 - t) * np.log(1 - q)).mean())


def fit(config, seed, epochs=EPOCHS, limit=None):
    out = HERE / f'models/danger_{config}_{seed}'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists(): return
    d, v = Data('train', config, seed), Data('development', config, seed); n = limit or len(d.f); B = 256; m = network(config, len(NAMES) + len(NEW), seed)
    opt = tf.keras.optimizers.AdamW(tf.keras.optimizers.schedules.CosineDecay(.001, epochs * -(-n // B), .05), weight_decay=1e-4, clipnorm=1.)
    @tf.function(input_signature=[tf.TensorSpec([None, len(NAMES) + len(NEW)], tf.float32), tf.TensorSpec([None], tf.float32)])
    def step(x, t):
        with tf.GradientTape() as tape: loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(t, m(x, training=True)))
        opt.apply_gradients(zip(tape.gradient(loss, m.trainable_variables), m.trainable_variables)); return loss
    best = None; history = []; start = time.time()
    for e in range(epochs):
        rng = np.random.default_rng(seed + e); blocks = rng.permutation(-(-n // 32)); losses = []
        def batches():
            for k in range(0, len(blocks), 64):
                pool = [np.arange(q * 32, min(q * 32 + 32, n)) for q in blocks[k:k + 64]]; ids = np.concatenate(pool); x = np.concatenate([d.f.get(q[0], q[-1] + 1) for q in pool]); order = rng.permutation(len(ids))
                for i in range(0, len(order), B): o = order[i:i + B]; u = d.use[ids[o]]; yield d.rows(ids[o], x[o], u), d.y['ron'][ids[o]][u].astype(np.float32)
        source = batches()
        with ThreadPoolExecutor(1) as ahead:
            job = ahead.submit(next, source, None)
            while (b := job.result()) is not None: job = ahead.submit(next, source, None); losses.append(float(step(*b)))
        p = predict(m, v); dev = union_loss(p, v.y); history.append(dict(epoch=e + 1, train=float(np.mean(losses)), development=dev))
        if best is None or dev < best[0]: best = (dev, e + 1); m.save_weights(out / 'best.weights.h5'); write(out / 'development.npy', p)
        if e in (0, 9): print('  危険牌', config, seed, e + 1, '周', round(dev, 5), round(time.time() - start), '秒', flush=True)
    save(out / 'complete.json', dict(best_epoch=best[1], development=best[0], seconds=time.time() - start, parameters=m.count_params(), weights_sha256=sha(out / 'best.weights.h5'), history=history))
    print('危険牌', config, seed, '最良', best[1], '周目', round(best[0], 5), round(time.time() - start), '秒', flush=True)


if __name__ == '__main__': fit(sys.argv[1], int(sys.argv[2]))
