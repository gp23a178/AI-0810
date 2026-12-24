"""本研究モデルが同じ牌を複数枚予測する頻度と当たり方。学習はせず、結果ファイルも変えない。"""
import sys, json; from pathlib import Path
E = Path(__file__).resolve().parents[2] / 'experiments'; T3 = E / 'three_stage_20261224'; sys.path.insert(0, str(T3)); from new_model import *
from shared import features as tf_features; import importlib.util
sys.path[:0] = [str(E / 'history_joint2000'), str(E.parents[1])]
sp = importlib.util.spec_from_file_location('legacy_scoring', E / 'quick_rank_cnn100/run.py'); L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
P = {k: [] for k in ('x', 'extra', 'events', 'y')}; game = []
for i, g in enumerate(json.load(open(T3 / 'final_complete.json'))['games']):
    with np.load(T3 / f'data/{g}.npz') as z:
        for k in P: P[k].append(z[k])
        game += [i] * len(z['x'])
a = {k: np.concatenate(v) for k, v in P.items()}; game = np.array(game, np.int32); a['game'] = game; a['timing'], a['state'] = tf_features(a['x'], a['events']); a['g'] = np.concatenate([a['x'].astype(np.float32), a['extra'][:, :20]], 1); a['honor'] = honor_features(a['x'], a['extra'], a['events'])
y = a['y'].astype(int); t = a['timing'].sum((2, 3)); s = SEEDS[0]; m = make(s); m(pack(a, slice(0, 2))); m.load_weights(T3 / f'models/{s}/best.weights.h5')
p = np.concatenate([tf.exp(m(pack(a, slice(i, i + 512)))).numpy() for i in range(0, len(y), 512)]); h = np.asarray(L.evaluate_one(p, a, game, 400)[0]).astype(int)
print('照合', np.minimum(h, y).sum(-1).mean(), json.load(open(T3 / 'results.json'))['parts']['全体']['models']['new']['match'])
for n, u in {'全体': t >= 0, '0巡目': t == 0, '序盤': t <= 6, '中盤': (t > 6) & (t <= 12), '終盤': t > 12}.items():
    print(n, *[f'{k}枚以上を含む手牌: 予測{(h[u] >= k).any(-1).mean():.4f} 実際{(y[u] >= k).any(-1).mean():.4f}' for k in (2, 3, 4)])
for k in (2, 3, 4):
    q = h == k; print(f'{k}枚と予測', int(q.sum()), '件', *( [f'実際{k}枚以上 {(y[q] >= k).mean():.3f}', f'1枚以上 {(y[q] >= 1).mean():.3f}'] if q.any() else []))
for k in (2, 3):
    r = p[..., k:].sum(-1); print(f'{k}枚以上の確率 最大{r.max():.3f}', *[f'{lo:.1f}以上{int(((r >= lo)).sum())}件 実際{(y[r >= lo] >= k).mean():.3f}' for lo in (.1, .2, .3, .5) if (r >= lo).any()], '平均予測%.4f 実際%.4f' % (r.mean(), (y >= k).mean()))
i, o, kk = np.unravel_index(np.argmax(p[..., 3:].sum(-1)), h.shape); print('最も3枚以上らしい例 牌番号', kk, '確率0-4', np.round(p[i, o, kk], 3), '実際', y[i, o, kk], '打牌', t[i, o])
