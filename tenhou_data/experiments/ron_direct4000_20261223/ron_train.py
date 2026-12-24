"""Shared per-(opponent,tile) network. Variants differ only by which inputs are zeroed."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from features import OUT, Rows, read, save
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(9); tf.config.threading.set_inter_op_parallelism_threads(1)
EPOCHS, BATCH = 12, 256
RULES = ('river_self3', 'safe', 'kind', 'state')


def keep(variant):
    names = np.array(read(OUT / 'cache/columns.json'))
    if variant == 'R':
        return np.isin(names, RULES).astype(np.float32)
    drop = {'A': ('river_near', 'hand'), 'B': ('hand',), 'C': ()}[variant]
    return (~np.isin(names, drop)).astype(np.float32)


def network(variant, width):
    inp = tf.keras.Input((width,))
    h = inp * keep(variant)
    if variant != 'R':
        for units in (128, 64):
            h = tf.keras.layers.Dropout(.1)(tf.keras.layers.Dense(units, activation='gelu')(h))
    out = tf.keras.layers.Dense(1, bias_initializer=tf.keras.initializers.Constant(-4.))(h)
    return tf.keras.Model(inp, out[:, 0])


def load(role):
    d = np.load(OUT / 'cache' / f'{role}_y.npz')
    return Rows(OUT / 'cache' / f'{role}_f.npy'), {k: d[k] for k in ('ron', 'use', 'candidates', 'union', 'game')}


def predict(model, f, use):
    p = np.zeros(use.shape, np.float32)
    fn = tf.function(lambda v: tf.sigmoid(model(v, training=False)), input_signature=[tf.TensorSpec([None, f.shape[-1]], tf.float32)])
    for i in range(0, len(f), 1024):
        u = use[i:i + 1024]
        p[i:i + 1024][u] = fn(tf.constant(f.get(i, i + 1024)[u].astype(np.float32))).numpy()
    return p


def union_loss(p, y):
    c = y['candidates'].astype(bool)
    q = np.clip(1 - np.prod(1 - p, 1), 1e-6, 1 - 1e-6)[c]
    t = y['union'][c]
    return float(-(t * np.log(q) + (1 - t) * np.log(1 - q)).mean())


def fit(variant, seed, epochs=EPOCHS):
    out = OUT / 'models' / f'{variant}_{seed}'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        return
    f, y = load('train'); fd, yd = load('development')
    tf.keras.utils.set_random_seed(seed)
    model = network(variant, f.shape[-1])
    steps = epochs * -(-len(f) // BATCH)
    opt = tf.keras.optimizers.AdamW(tf.keras.optimizers.schedules.CosineDecay(.01 if variant == 'R' else .001, steps, .05), weight_decay=1e-4, clipnorm=1.)

    @tf.function(input_signature=[tf.TensorSpec([None, f.shape[-1]], tf.float32), tf.TensorSpec([None], tf.float32)])
    def step(v, t):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(t, model(v, training=True)))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss
    best, history, start = 9., [], time.time()
    for epoch in range(epochs):
        # Shuffle 32-row blocks (about one game), pool 64 blocks, then shuffle rows in the pool.
        rng = np.random.default_rng(seed + epoch); losses = []
        blocks = rng.permutation(-(-len(f) // 32))
        def batches():
            for k in range(0, len(blocks), 64):
                pool = [np.arange(q * 32, min(q * 32 + 32, len(f))) for q in blocks[k:k + 64]]
                ids = np.concatenate(pool); x = np.concatenate([f.get(q[0], q[-1] + 1) for q in pool])
                order = rng.permutation(len(ids))
                for i in range(0, len(order), BATCH):
                    o = order[i:i + BATCH]; ix = ids[o]; u = y['use'][ix]
                    yield x[o][u].astype(np.float32), y['ron'][ix][u].astype(np.float32)
        source = batches()
        with ThreadPoolExecutor(1) as ahead:
            job = ahead.submit(next, source, None)
            while (batch := job.result()) is not None:
                job = ahead.submit(next, source, None)
                losses.append(float(step(tf.constant(batch[0]), tf.constant(batch[1]))))
        p = predict(model, fd, yd['use']); dev = union_loss(p, yd)
        history.append(dict(epoch=epoch + 1, train=float(np.mean(losses)), development=dev))
        if dev < best:
            best = dev; model.save_weights(out / 'best.weights.h5'); np.save(out / 'development.npy', p)
        print(variant, seed, epoch + 1, round(history[-1]['train'], 5), round(dev, 5), round(time.time() - start), 's', flush=True)
    save(out / 'complete.json', dict(best=best, history=history, parameters=model.count_params()))


if __name__ == '__main__':
    fit(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else EPOCHS)
