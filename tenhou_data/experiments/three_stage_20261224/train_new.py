"""学習設定・順序・学習率は前回と同じ。調整用の対局で悪化した周で止め、最良の周を使う。"""
from new_model import *
import math, time
def fit(seed, out, a, v):
    m = make(seed); m(pack(a, slice(0, 8))); opt = tf.keras.optimizers.AdamW(.001, weight_decay=.0001); var = m.trainable_variables; opt.build(var)
    @tf.function(input_signature=[SPEC, tf.TensorSpec([None, 3, 34], tf.uint8)])
    def step(f, y):
        with tf.GradientTape() as tape: loss = -tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y, tf.int32), 5) * m(f, training=True), -1))
        grad, _ = tf.clip_by_global_norm(tape.gradient(loss, var), 1.); opt.apply_gradients(zip(grad, var)); return loss
    pred = tf.function(lambda f: m(f, training=False), input_signature=[SPEC]); hist = []; best = None; start = time.time()
    for e in range(120):
        opt.learning_rate.assign(.001 * (.05 + .95 * .5 * (1 + math.cos(math.pi * e / 119)))); order = np.random.default_rng(seed + e).permutation(len(a['y'])); loss = 0.
        for i in range(0, len(order), 128): ix = order[i:i + 128]; loss += float(step(pack(a, ix), np.asarray(a['y'][ix]))) * len(ix)
        t = c = 0
        for i in range(0, len(v['y']), 256): y = v['y'][i:i + 256]; t -= np.take_along_axis(pred(pack(v, slice(i, i + 256))).numpy(), y[..., None], -1).sum(dtype=np.float64); c += y.size
        s = float(t / c); assert math.isfinite(s); hist.append(dict(epoch=e + 1, train=loss / len(order), development=s))
        if best is None or s < best[0]:
            best = (s, e + 1)
            if out: m.save_weights(out / 'best.weights.h5')
        else: break
    return best, hist, time.time() - start, m.count_params()
if __name__ == '__main__':
    a, v = data('train'), data('development')
    for s in SEEDS:
        out = OUT / f'models/{s}'; out.mkdir(parents=True, exist_ok=True)
        if (out / 'complete.json').exists(): continue
        b, h, sec, n = fit(s, out, a, v); save_json(out / 'complete.json', dict(best_epoch=b[1], development=b[0], seconds=sec, parameters=n, weights_sha256=sha(out / 'best.weights.h5'), history=h)); print(s, '最良', b[1], '周目', round(b[0], 5), '学習した周', len(h), round(sec), '秒', flush=True)
