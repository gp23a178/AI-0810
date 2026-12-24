import sys, os; from pathlib import Path
ME = Path(__file__).resolve().parent; A = ME.parent / 'all_models20_20261224'; sys.path.insert(0, str(A)); import core; step = sys.argv[1]
if step in ('cache', 'base'):
    core.HERE = ME; sys.argv = ['x', 'final']; src = (A / ('data_cache.py' if step == 'cache' else 'final_base.py')).read_text(); exec(compile(src, step, 'exec')); sys.exit()
from core import *; OLD = ME / 'old_view'; D = ME / 'cache/final'
if step == 'old_hand':
    (OLD / 'cache/final').mkdir(parents=True, exist_ok=True)
    def ln(a, b):
        if not b.exists(): os.symlink(a, b)
    for f in D.glob('*.npy'):
        if not f.name.startswith(('hand_', 'tenpai_')): ln(f, OLD / 'cache/final' / f.name)
    ln(ME / 'cache/final_f.npy', OLD / 'cache/final_f.npy'); ln(A / 'models', OLD / 'models')
    for n in ('cut_columns.json', 'norm_full.json'): ln(A / 'cache' / n, OLD / 'cache' / n)
    import hand; hand.HERE = OLD
    for s in SEEDS: hand.predict('research', s, 'final')
    print('午前の手牌予測の計算終了')
if step == 'predict':
    import state, danger; sel = read(ME / 'selection.json')['weights']; (ME / 'scores').mkdir(exist_ok=True)
    for k, v in sel.items(): assert sha(ME / f'models/{k}/best.weights.h5') == v
    for name, root, sc, tc in (('標準', OLD, 'standard', None), ('午前', OLD, 'score', 'research'), ('新', ME, 'score', 'score')):
        state.HERE = danger.HERE = root
        for s in SEEDS:
            write(ME / f'scores/state_{name}_{s}.npy', state.apply(sc, s, 'final'))
            if tc:
                state.tenpai(tc, s, 'final'); q = root / f'cache/final/tenpai_research_{s}.npy'
                if not q.exists(): os.symlink(f'tenpai_{tc}_{s}.npy', q)
            dc = 'research' if tc else 'standard'; data = danger.Data('final', dc, s); m = danger.network(dc, len(danger.NAMES) + len(danger.NEW), s); m.load_weights(root / f'models/danger_{dc}_{s}/best.weights.h5'); write(ME / f'scores/danger_{name}_{s}.npy', danger.predict(m, data))
        print(name, '予測終了', flush=True)
if step == 'evaluate':
    from stats import *; sys.path.insert(0, str(RON)); from ron_evaluate import apply
    N = ('標準', '午前', '新'); C = [['新', '午前'], ['新', '標準']]; game = np.load(D / 'game.npy'); G = int(game.max()) + 1; W = draws(G); x = np.load(D / 'x.npy'); ri = x[:, [208, 279, 350]] > 0; turn = np.load(D / 'timing.npy').sum((2, 3)); g3 = np.repeat(game[:, None], 3, 1); R = dict(games=G, positions=len(game), state={}, stages={}, danger={})
    y = np.minimum(np.load(D / 'shanten.npy'), 3).astype(int); LP = {v: [np.load(ME / f'scores/state_{v}_{s}.npy') for s in SEEDS] for v in N}
    for n, u in {'全体': ~ri, '序盤': ~ri & (turn <= 6), '中盤': ~ri & (turn > 6) & (turn <= 12), '終盤': ~ri & (turn > 12)}.items():
        pt, bt, per = {}, {}, {}
        for v in N: r = [ratio(-np.take_along_axis(p, y[..., None], -1)[..., 0][u], np.ones(u.sum()), g3[u], W) for p in LP[v]]; per[v] = [a for a, _ in r]; pt[v] = float(np.mean(per[v])); bt[v] = np.mean([b for _, b in r], 0)
        R['state'][n] = dict(hands=int(u.sum()), loss=pt, contrasts=compare(pt, bt, per, C), tenpai_ap={v: float(np.mean([ap(p[u][:, 0], (y[u] == 0) * 1.) for p in LP[v]])) for v in N})
    yy = y[~ri]; y4 = np.minimum(yy, 2)
    for v in N:
        o = {}
        for p in LP[v]:
            q = np.exp(p[~ri]); f4 = np.where(q[:, 0] >= .5, 0, 1 + np.stack([q[:, 1], q[:, 2] + q[:, 3]], 1).argmax(1)); f5 = np.where(q[:, 0] >= .5, 0, 1 + q[:, 1:].argmax(1)); r = dict(four=(f4 == y4).mean(), five=(f5 == yy).mean(), always_far=(y4 == 2).mean(), tenpai_found=(f4[y4 == 0] == 0).mean())
            for k in range(3): r[f'right{k}'] = (y4[f4 == k] == k).mean(); r[f'shown{k}'] = (f4 == k).mean()
            r['right5_ryan'] = (yy[f5 == 2] == 2).mean()
            for k, z in r.items(): o.setdefault(k, []).append(float(z))
        R['stages'][v] = {k: float(np.mean(z)) for k, z in o.items()}
    c = np.load(D / 'candidates.npy') > 0; t = np.load(D / 'union.npy')[c].astype(float); g = np.repeat(game[:, None], 34, 1)[c]; pos = np.repeat(np.arange(len(c)), c.sum(1)); pt, bt, per, P = {}, {}, {}, {}
    old = read(A / 'selection.json')['models']; new = read(ME / 'selection.json')['platt']
    for v in N:
        P[v] = [apply(new[str(s)] if v == '新' else old[f"danger_{'research' if v == '午前' else 'standard'}_{s}"]['platt'], (1 - np.prod(1 - np.load(ME / f'scores/danger_{v}_{s}.npy'), 1))[c]) for s in SEEDS]; per[v] = [ap(p, t) for p in P[v]]; pt[v] = float(np.mean(per[v])); b = 0
        for p in P[v]:
            o = np.argsort(-p, kind='stable'); q = p[o]; e = np.r_[np.flatnonzero(q[1:] != q[:-1]), len(q) - 1]; to, go = t[o], g[o]; z = []
            for w in W: wo = w[go]; tp = np.cumsum(to * wo)[e]; m = np.cumsum(wo)[e]; z.append((np.diff(np.r_[0, tp]) * tp / np.maximum(m, 1e-9)).sum() / tp[-1])
            b = b + np.array(z) / 3
        bt[v] = b
    R['danger'] = dict(tiles=len(t), dangerous=int(t.sum()), ap=pt, ci={v: ci(bt[v]) for v in N}, contrasts=compare(pt, bt, per, C), levels={})
    for cut in (.05, .1, .2):
        L = {}
        for v in N:
            r = []
            for p in P[v]: on = p >= cut; k = np.bincount(pos[on], minlength=len(c)); r.append([t[on].mean(), t[on].sum() / t.sum(), (k > 0).mean(), k[k > 0].mean()])
            L[v] = dict(zip(('precision', 'recall', 'decisions', 'tiles'), np.mean(r, 0).tolist()))
        R['danger']['levels'][str(cut)] = L
    save(ME / 'results.json', R)
    for n, o in R['state'].items(): print(n, o['hands'], {k: round(z, 4) for k, z in o['loss'].items()}, 'AP', {k: round(z, 3) for k, z in o['tenpai_ap'].items()}, {k: (round(z['value'], 4), np.round(z['simultaneous95'], 4).tolist(), np.round(z['per_seed'], 4).tolist()) for k, z in o['contrasts'].items()})
    for v, o in R['stages'].items(): print(v, {k: round(z, 3) for k, z in o.items()})
    q = R['danger']; print(q['tiles'], q['dangerous'], {k: round(z, 4) for k, z in q['ap'].items()}, {k: (round(z['value'], 4), np.round(z['simultaneous95'], 4).tolist(), np.round(z['per_seed'], 4).tolist()) for k, z in q['contrasts'].items()})
    for k, L in q['levels'].items(): print(k, {v: {a: round(b, 3) for a, b in o.items()} for v, o in L.items()})
