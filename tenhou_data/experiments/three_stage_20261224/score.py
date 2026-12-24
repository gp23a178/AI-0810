import sys; from new_model import *
sys.path.insert(0, str(EXP / 'all_models20_20261224')); from stats import draws, ci, ratio
from shared import features as tf_features
import importlib.util; sys.path.insert(0, str(EXP / 'history_joint2000')); sys.path.insert(0, str(EXP.parents[1]))
sp = importlib.util.spec_from_file_location('legacy_scoring', EXP / 'quick_rank_cnn100/run.py'); L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
G = json.load(open('final_complete.json'))['games']; P = {k: [] for k in ('x', 'extra', 'events', 'y')}; game = []
for i, g in enumerate(G):
    with np.load(f'data/{g}.npz') as z:
        for k in P: P[k].append(z[k])
        game += [i] * len(z['x'])
a = {k: np.concatenate(v) for k, v in P.items()}; game = np.array(game, np.int32); a['game'] = game; a['timing'], a['state'] = tf_features(a['x'], a['events']); a['g'] = np.concatenate([a['x'].astype(np.float32), a['extra'][:, :20]], 1); a['honor'] = honor_features(a['x'], a['extra'], a['events']); n = len(game); V = {'plain': '標準', 'river': '河考慮', 'new': '本研究'}
frozen = json.load(open('protocol.json'))['models']; M = {}; H = {}; NL = {}; y = a['y'].astype(int)
for s in SEEDS:
    for v in V:
        if v in ('plain', 'river'): fn = tf.saved_model.load(str(BASE / f'models/{v}/{s}/saved_model')).signatures['serving_default']; run = lambda i: fn(public_features=tf.constant(a['g'][i]))['count_probabilities'].numpy()
        else:
            m = make(s); w = OUT / f'models/{s}/best.weights.h5'
            assert sha(w) == frozen[str(s)]; m(pack(a, slice(0, 2))); m.load_weights(w); run = lambda i: tf.exp(m(pack(a, i))).numpy()
        p = np.concatenate([run(slice(i, i + 512)) for i in range(0, n, 512)]); assert np.allclose(p.sum(-1), 1, atol=1e-4)
        hands, _, _ = L.evaluate_one(p, a, game, len(G)); q = np.minimum(hands, y); M.setdefault(v, []).append(q.sum(-1)); H.setdefault(v, []).append(q[..., 27:].sum(-1)); NL.setdefault(v, []).append(float(-np.log(np.maximum(np.take_along_axis(p, y[..., None], -1), 1e-30)).mean())); print(v, s, round(float(q.sum(-1).mean()), 4), flush=True)
np.savez_compressed('scores.npz', game=game, **{f'{v}_{i}': M[v][i] for v in V for i in range(3)}, **{f'honor_{v}_{i}': H[v][i] for v in V for i in range(3)})
size = y.sum(-1); hs = y[..., 27:].sum(-1); turn = a['timing'].sum((2, 3)); ri = a['x'][:, [208, 279, 350]] > 0; me = a['x'][:, [207, 278, 349]] > 0; g3 = np.repeat(game[:, None], 3, 1); W = draws(len(G)); one = np.ones_like(ri)
S = {'全体': (one, M, size), '序盤': (turn <= 6, M, size), '中盤': ((turn > 6) & (turn <= 12), M, size), '終盤': (turn > 12, M, size), '字牌だけ': (one, H, hs), 'リーチ中': (ri, M, size), '鳴きあり': (me, M, size), '数牌だけ': (one, {v: [m - h for m, h in zip(M[v], H[v])] for v in V}, size - hs)}; R = dict(games=len(G), positions=n, nll={v: float(np.mean(NL[v])) for v in V}, parts={})
for name, (u, Z, tot) in S.items():
    o = dict(hands=int(u.sum()), mean_size=float(tot[u].mean()), models={}, contrasts={}); D = {}
    for v in V: r = [ratio(z[u].astype(float), np.ones(u.sum()), g3[u], W) for z in Z[v]]; D[v] = ([c for c, _ in r], np.mean([b for _, b in r], 0)); x = float(np.mean(D[v][0])); o['models'][v] = dict(match=x, percent=100 * x / o['mean_size'])
    for c, b in (('new', 'river'), ('new', 'plain'), ('river', 'plain')): o['contrasts'][f'{c}-{b}'] = dict(value=o['models'][c]['match'] - o['models'][b]['match'], ci=ci(D[c][1] - D[b][1], 1), per_seed=[p - q for p, q in zip(D[c][0], D[b][0])])
    R['parts'][name] = o; print(name, o['hands'], round(o['mean_size'], 2), {V[v]: (round(z['match'], 3), round(z['percent'], 1)) for v, z in o['models'].items()}); [print('   ', k, round(z['value'], 4), np.round(z['ci'], 4), np.round(z['per_seed'], 4)) for k, z in o['contrasts'].items()]
save_json('results.json', R); print(R['nll'])
