"""参考：2026-12-23の手牌予測モデルを、同じ最終評価の対局で計算（再学習なし）。"""
from core import *
sys.path.insert(0, str(PHASE)); from network import make, tf; import common_phase as cp
d = HERE / 'cache/final'; g = np.concatenate([np.load(d / 'x.npy').astype(np.float32), np.load(d / 'extra.npy')], 1); T, S = np.load(d / 'timing.npy'), np.load(d / 'state.npy')
for s in SEEDS:
    for c, name in (('plain', 'prev-standard'), ('river', 'prev-old'), ('phase', 'prev-research')):
        if c == 'phase':
            w = PHASE / f'models/phase/{s}/best.weights.h5'; assert sha(w) == read(w.parent / 'complete.json')['weights_sha256']; m = make('phase', s); m((g[:2], T[:2], S[:2])); m.load_weights(w); run = lambda i: tf.exp(m((g[i], T[i], S[i]))).numpy()
        else: fn = tf.saved_model.load(str(BASE / f'models/{c}/{s}/saved_model')).signatures['serving_default']; run = lambda i: fn(public_features=tf.constant(g[i]))['count_probabilities'].numpy()
        write(d / f'hand_{name}_{s}.npy', np.concatenate([run(slice(i, i + 512)).astype(np.float16) for i in range(0, len(g), 512)]))
print('前回モデルの計算終了')
