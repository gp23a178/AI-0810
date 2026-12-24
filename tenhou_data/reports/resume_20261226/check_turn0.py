"""0巡目の一致枚数の確認。学習はせず、結果ファイルも変えない。"""
import sys, json; from pathlib import Path
E = Path(__file__).resolve().parents[2] / 'experiments'; T3 = E / 'three_stage_20261224'; sys.path.insert(0, str(T3)); from new_model import *
from shared import features as tf_features; import importlib.util
sys.path[:0] = [str(E / 'history_joint2000'), str(E.parents[1])]
sp = importlib.util.spec_from_file_location('legacy_scoring', E / 'quick_rank_cnn100/run.py'); L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
P = {k: [] for k in ('x', 'extra', 'events', 'y')}; game = []
for i, g in enumerate(json.load(open(T3 / 'final_complete.json'))['games']):
    with np.load(T3 / f'data/{g}.npz') as z:
        t = np.stack([((z['events'][:, :, 0] == s) & (z['events'][:, :, 1] == 3)).sum(1) for s in (1, 2, 3)], 1); u = (t == 0).any(1)
        for k in P: P[k].append(z[k][u])
        game += [i] * int(u.sum())
a = {k: np.concatenate(v) for k, v in P.items()}; game = np.array(game, np.int32); a['game'] = game; a['timing'], a['state'] = tf_features(a['x'], a['events']); a['g'] = np.concatenate([a['x'].astype(np.float32), a['extra'][:, :20]], 1); a['honor'] = honor_features(a['x'], a['extra'], a['events'])
y = a['y'].astype(int); x = a['x'].astype(int); turn = a['timing'].sum((2, 3)); rest = x[:, 355:389]
none = (x[:, 68:102].sum(1) + turn.sum(1) + x[:, [136, 207, 278, 349]].sum(1) == 0) & (y.sum(-1) == 13).all(1)      # 全員が1枚も捨てず、鳴きもない
z0 = (turn == 0) & (y.sum(-1) == 13); ng = int(game.max()) + 1; H = []
for s in SEEDS:
    m = make(s); m(pack(a, slice(0, 2))); m.load_weights(T3 / f'models/{s}/best.weights.h5'); p = np.concatenate([tf.exp(m(pack(a, slice(i, i + 512)))).numpy() for i in range(0, len(y), 512)]); H.append(np.asarray(L.evaluate_one(p, a, game, ng)[0]).astype(int))
match = lambda h, t: np.minimum(h, t).sum(-1)
rng = np.random.default_rng(0)
def rand_hand(n):                                                            # 見えていない牌から13枚を無作為に選ぶ
    o = np.zeros((n.shape[0], 34), int)
    for i, r in enumerate(n): o[i] = np.bincount(rng.choice(np.repeat(np.arange(34), r), 13, replace=False), minlength=34)
    return o
def kinds(n, key):                                                           # 13種類を1枚ずつ選ぶ
    o = np.zeros_like(n); j = np.argsort(-(key + rng.random(n.shape) * 1e-3), 1)[:, :13]; np.put_along_axis(o, j, 1, 1); return o
mid = np.array([[0, 2, 3, 3, 3, 3, 3, 2, 0][k % 9] if k < 27 else -1 for k in range(34)]) / 10
for name, u in (('相手が0回打牌', z0), ('全員が0回打牌', np.repeat(none[:, None], 3, 1))):
    r = np.repeat(rest[:, None], 3, 1)[u]; t = y[u]; print('==', name, '手牌', len(t))
    print('本研究', round(np.mean([match(h[u], t).mean() for h in H]), 3), '予測の種類数', round(np.mean([(h[u] > 0).sum(-1).mean() for h in H]), 2))
    print('無作為に13枚', round(np.mean([match(rand_hand(r), t).mean() for _ in range(5)]), 3)); print('残りの多い牌を13種類1枚ずつ', round(np.mean([match(kinds(r, r.astype(float)), t).mean() for _ in range(5)]), 3)); print('そのうち真ん中寄りの数牌を優先', round(match(kinds(r, r + mid), t).mean(), 3))
    print('実際の手牌の種類数', round((t > 0).sum(-1).mean(), 2), '予測した1種類を相手が持つ割合', round(np.mean([((h[u] > 0) & (t > 0)).sum() / (h[u] > 0).sum() for h in H]), 3))
h = H; n = none; own = np.mean([match(q[n], y[n]).mean() for q in h]); other = np.mean([match(q[n], y[n][:, [1, 2, 0]]).mean() for q in h] + [match(q[n], y[n][:, [2, 0, 1]]).mean() for q in h])
print('漏れの確認（全員0回）：本人の手牌と', round(own, 3), '別の相手の手牌と', round(other, 3))
