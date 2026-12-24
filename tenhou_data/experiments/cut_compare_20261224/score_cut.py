from train_nocut import *
sys.path.insert(0, str(EXP / 'all_models20_20261224')); from stats import draws, ci, ratio
from shared import features as tf_features
import importlib.util; sys.path.insert(0, str(EXP / 'history_joint2000')); sys.path.insert(0, str(EXP.parents[1]))
sp = importlib.util.spec_from_file_location('legacy_scoring', EXP / 'quick_rank_cnn100/run.py'); L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
G = json.load(open(HERE / 'final_complete.json'))['games']; P = {k: [] for k in ('x', 'extra', 'events', 'y')}; game = []
for i, g in enumerate(G):
    with np.load(HERE / f'data/{g}.npz') as z:
        for k in P: P[k].append(z[k])
        game += [i] * len(z['x'])
a = {k: np.concatenate(v) for k, v in P.items()}; game = np.array(game, np.int32); a['game'] = game; a['timing'], a['state'] = tf_features(a['x'], a['events']); a['g'] = np.concatenate([a['x'].astype(np.float32), a['extra'][:, :20]], 1); a['honor'] = honor_features(a['x'], a['extra'], a['events']); turn = a['timing'].sum((2, 3)); y = a['y'].astype(int); n = len(y)
fr = {'あり': json.load(open(OUT / 'protocol.json'))['models'], 'なし': json.load(open(HERE / 'protocol.json'))['models']}; M = {}; NL = {}
for name, root, d in (('あり', OUT, a), ('なし', HERE, dict(a, timing=nocut(a['timing'])))):
    for s in SEEDS:
        w = root / f'models/{s}/best.weights.h5'; assert sha(w) == fr[name][str(s)]; m = make(s); m(pack(d, slice(0, 2))); m.load_weights(w)
        p = np.concatenate([tf.exp(m(pack(d, slice(i, i + 512)))).numpy() for i in range(0, n, 512)]); h, _, _ = L.evaluate_one(p, a, game, len(G)); M.setdefault(name, []).append(np.minimum(h, y).sum(-1)); NL.setdefault(name, []).append(float(-np.log(np.maximum(np.take_along_axis(p, y[..., None], -1), 1e-30)).mean()))
np.savez_compressed(HERE / 'scores.npz', game=game, turn=turn, size=y.sum(-1), **{f'{k}_{i}': v for k in M for i, v in enumerate(M[k])})
ri = a['x'][:, [208, 279, 350]] > 0; me = a['x'][:, [207, 278, 349]] > 0; g3 = np.repeat(game[:, None], 3, 1); W = draws(len(G)); size = y.sum(-1); R = dict(games=len(G), positions=n, nll=NL, parts={})
for k, u in {'全体': turn >= 0, '序盤': turn <= 6, '中盤': (turn > 6) & (turn <= 12), '終盤': turn > 12, 'リーチ中': ri, '鳴きあり': me}.items():
    r = {q: [ratio(z[u].astype(float), np.ones(u.sum()), g3[u], W) for z in M[q]] for q in M}; v = {q: float(np.mean([c for c, _ in r[q]])) for q in r}; b = {q: np.mean([c for _, c in r[q]], 0) for q in r}; o = dict(hands=int(u.sum()), size=float(size[u].mean()), match=v, percent={q: 100 * v[q] / float(size[u].mean()) for q in v}, difference=v['あり'] - v['なし'], ci=ci(b['あり'] - b['なし'], 1.25), per_seed=[p[0] - q[0] for p, q in zip(r['あり'], r['なし'])]); R['parts'][k] = o
    print(k, o['hands'], {q: (round(v[q], 4), round(o['percent'][q], 2)) for q in v}, '差', round(o['difference'], 4), np.round(o['ci'], 4), np.round(o['per_seed'], 4))
save_json(HERE / 'results.json', R); print(NL)
