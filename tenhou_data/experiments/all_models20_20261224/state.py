"""手牌状態（シャンテン数 0/1/2/3以上）。python state.py 種類 初期値 [half0|half1]"""
from core import *
import time
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4); tf.config.threading.set_inter_op_parallelism_threads(1)


def inputs(role, config, seed):
    d = HERE / 'cache' / role; f = np.load(d / 'sf.npy').astype(np.float32); cols = read(HERE / 'cache/cut_columns.json'); n = len(f)
    if config == 'nocut': f[:, :, cols] = 0
    hand = np.zeros((n, 3, 170), np.float32)
    if config != 'standard': hand = np.load(d / f"hand_{'nocut' if config == 'nocut' else 'research'}_{seed}.npy").reshape(n, 3, 170).astype(np.float32)
    score = np.load(d / 'score.npy') / np.float32([10, 10, 10, 1, 1])
    if config != 'score': score = np.zeros_like(score)
    return np.concatenate([f, hand, score], -1)


def net(width, seed, mean, scale):
    tf.keras.utils.set_random_seed(seed); i = tf.keras.Input((width,)); h = (i - tf.constant(mean)) * tf.constant(scale)
    for u in (128, 64): h = tf.keras.layers.Dropout(.1)(tf.keras.layers.Dense(u, activation='gelu')(h))
    return tf.keras.Model(i, tf.keras.layers.Dense(4)(h))


def logp(m, f):
    g = tf.function(lambda v: tf.nn.log_softmax(m(v, training=False)), input_signature=[tf.TensorSpec([None, f.shape[-1]], tf.float32)])
    z = f.reshape(-1, f.shape[-1]); return np.concatenate([g(z[i:i + 8192]).numpy() for i in range(0, len(z), 8192)]).reshape(f.shape[:2] + (4,))


def target(role): return np.minimum(np.load(HERE / f'cache/{role}/shanten.npy'), 3).astype(np.int32), np.load(HERE / f'cache/{role}/x.npy', mmap_mode='r')[:, [208, 279, 350]] == 0


def run(config, seed, half=None, epochs=EPOCHS):
    out = HERE / f"models/state_{config}_{seed}{'_' + half if half else ''}"; out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists(): return
    f, (y, use) = inputs('train', config, seed), target('train'); fd, (yd, ud) = inputs('development', config, seed), target('development')
    other = None
    if half:
        first = np.load(HERE / 'cache/train/game.npy') < 2000; mine = first if half == 'half0' else ~first; other = ~mine; use = use & mine[:, None]
    X, Y = f[use], y[use]; mean = X.mean(0); scale = 1 / np.maximum(X.std(0), .05); m = net(f.shape[-1], seed, mean, scale)
    steps = epochs * -(-len(X) // 768); opt = tf.keras.optimizers.AdamW(tf.keras.optimizers.schedules.CosineDecay(.001, steps, .05), weight_decay=1e-4, clipnorm=1.)
    @tf.function(input_signature=[tf.TensorSpec([None, f.shape[-1]], tf.float32), tf.TensorSpec([None], tf.int32)])
    def step(v, t):
        with tf.GradientTape() as tape: loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(t, m(v, training=True)))
        opt.apply_gradients(zip(tape.gradient(loss, m.trainable_variables), m.trainable_variables)); return loss
    best = None; history = []; start = time.time()
    for e in range(epochs):
        o = np.random.default_rng(seed + e).permutation(len(X)); loss = np.mean([float(step(X[o[i:i + 768]], Y[o[i:i + 768]])) for i in range(0, len(o), 768)])
        lp = logp(m, fd); dev = float(-np.take_along_axis(lp, yd[..., None], -1)[..., 0][ud].mean()); history.append(dict(epoch=e + 1, train=float(loss), development=dev))
        if best is None or dev < best[0]: best = (dev, e + 1); m.save_weights(out / 'best.weights.h5')
    m.load_weights(out / 'best.weights.h5'); np.savez(out / 'norm.npz', mean=mean, scale=scale); write(out / 'development.npy', logp(m, fd))
    if half: write(out / 'other_half.npy', np.exp(logp(m, f[other])[..., 0]))
    save(out / 'complete.json', dict(best_epoch=best[1], development=best[0], seconds=time.time() - start, parameters=m.count_params(), weights_sha256=sha(out / 'best.weights.h5'), history=history))
    print('手牌状態', config, seed, half or '', '最良', best[1], '周目', round(best[0], 5), round(time.time() - start), '秒', flush=True)


def apply(config, seed, role, half=None):
    out = HERE / f"models/state_{config}_{seed}{'_' + half if half else ''}"; assert sha(out / 'best.weights.h5') == read(out / 'complete.json')['weights_sha256']
    f = inputs(role, config, seed); n = np.load(out / 'norm.npz'); m = net(f.shape[-1], seed, n['mean'], n['scale']); m.load_weights(out / 'best.weights.h5'); return logp(m, f)


def tenpai(config, seed, role):
    """危険牌モデルに渡すテンパイ確率。学習局面には、その対局を学習していない方の半分のモデルを使う。"""
    p = HERE / f'cache/{role}/tenpai_{config}_{seed}.npy'
    if p.exists(): return
    if role == 'train':
        first = np.load(HERE / 'cache/train/game.npy') < 2000; t = np.zeros((len(first), 3), np.float32)
        t[~first] = np.load(HERE / f'models/state_{config}_{seed}_half0/other_half.npy'); t[first] = np.load(HERE / f'models/state_{config}_{seed}_half1/other_half.npy')
    else: t = np.mean([np.exp(apply(config, seed, role, h)[..., 0]) for h in ('half0', 'half1')], 0).astype(np.float32)
    t[~target(role)[1]] = 1; write(p, t)


if __name__ == '__main__':
    if sys.argv[1] == 'tenpai': tenpai(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else: run(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
