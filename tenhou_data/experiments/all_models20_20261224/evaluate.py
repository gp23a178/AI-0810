"""最終評価。対局単位の再抽出で差の区間を出す。python evaluate.py hand|state|danger"""
from core import *
from stats import *
kind = sys.argv[1]; sel = read(HERE / 'selection.json'); d = HERE / 'cache/final'; game = np.load(d / 'game.npy'); G = int(game.max()) + 1; W = draws(G); V = PROTOCOL[kind]['variants']; C = PROTOCOL[kind]['contrasts']
x = np.load(d / 'x.npy', mmap_mode='r'); riichi = x[:, [208, 279, 350]] > 0; meld = x[:, [207, 278, 349]] > 0; T = np.load(d / 'timing.npy'); turn = T.sum((2, 3)); g3 = np.repeat(game[:, None], 3, 1)
parts = {'全体': np.ones_like(riichi), '序盤（6打牌まで）': turn <= 6, '中盤（7～12打牌）': (turn > 6) & (turn <= 12), '終盤（13打牌以降）': turn > 12, 'リーチ中': riichi, '鳴きあり': meld}
R = dict(games=G, positions=len(game))
if kind == 'hand':
    V = dict(V, **{'prev-standard': '前回の標準', 'prev-old': '前回の旧', 'prev-research': '前回の本研究'}); C2 = [['research', 'prev-research'], ['standard', 'prev-standard'], ['prev-research', 'prev-old']]
    Z = {v: [np.load(HERE / f'scores/hand_{v}_{s}.npz') for s in SEEDS] for v in V}; M = {v: [z['match'].astype(float) for z in Z[v]] for v in V}; R['nll'] = {v: float(np.mean([z['nll'].mean() for z in Z[v]])) for v in V}
    size = np.load(d / 'extra.npy')[:, :3]; R['parts'] = {}
    for n, u in parts.items():
        pt, bt, per = {}, {}, {}
        for v in V: r = [ratio(m[u], np.ones(u.sum()), g3[u], W) for m in M[v]]; per[v] = [a for a, _ in r]; pt[v] = float(np.mean(per[v])); bt[v] = np.mean([b for _, b in r], 0)
        R['parts'][n] = dict(hands=int(u.sum()), mean_size=float(size[u].mean()), value=pt, ci={v: ci(bt[v]) for v in V}, contrasts=compare(pt, bt, per, C), reference=compare(pt, bt, per, C2))
if kind == 'state':
    y = np.minimum(np.load(d / 'shanten.npy'), 3); u0 = ~riichi; LP = {v: [np.load(HERE / f'scores/state_{v}_{s}.npy') for s in SEEDS] for v in V}; R['parts'] = {}
    for n, u in parts.items():
        u = u & u0
        if not u.any(): continue
        pt, bt, per = {}, {}, {}
        for v in V: r = [ratio(-np.take_along_axis(p, y[..., None].astype(int), -1)[..., 0][u], np.ones(u.sum()), g3[u], W) for p in LP[v]]; per[v] = [a for a, _ in r]; pt[v] = float(np.mean(per[v])); bt[v] = np.mean([b for _, b in r], 0)
        R['parts'][n] = dict(hands=int(u.sum()), loss=pt, contrasts=compare(pt, bt, per, C), tenpai_ap={v: float(np.mean([ap(p[u][:, 0], (y[u] == 0) * 1.) for p in LP[v]])) for v in V})
    yy, gg = y[u0], g3[u0]; R['stages'] = {}
    for v in V:
        o = {}
        for s, p in zip(SEEDS, LP[v]):
            q = np.exp(p[u0]); five = np.where(q[:, 0] >= .5, 0, 1 + q[:, 1:].argmax(1)); four = np.where(q[:, 0] >= .5, 0, 1 + np.stack([q[:, 1], q[:, 2] + q[:, 3]], 1).argmax(1)); y4 = np.minimum(yy, 2)
            r = dict(four=float((four == y4).mean()), five=float((five == yy).mean()), five_within1=float((abs(five - yy.astype(int)) <= 1).mean()), always_far=float((y4 == 2).mean()), five_base=float(np.bincount(yy).max() / len(yy)))
            for k in range(4): r[f'five_{k}_shown'] = float((five == k).mean()); r[f'five_{k}_right'] = float((yy[five == k] == k).mean()) if (five == k).any() else 0.
            for k in range(3): r[f'four_{k}_shown'] = float((four == k).mean()); r[f'four_{k}_right'] = float((y4[four == k] == k).mean()) if (four == k).any() else 0.
            r['tenpai_found'] = float((five[yy == 0] == 0).mean())
            for k, z in r.items(): o.setdefault(k, []).append(z)
        R['stages'][v] = {k: float(np.mean(z)) for k, z in o.items()}
    q = np.concatenate([np.exp(p[u0])[:, 0] for p in LP['research']]); z = np.tile(yy == 0, 3); R['calibration'] = [dict(low=lo, high=hi, share=float(((q >= lo) & (q < hi)).mean()), predicted=float(q[(q >= lo) & (q < hi)].mean()), actual=float(z[(q >= lo) & (q < hi)].mean())) for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, .7), (.7, 1.01)) if ((q >= lo) & (q < hi)).any()]
if kind == 'danger':
    sys.path.insert(0, str(RON)); from ron_evaluate import apply
    cand = np.load(d / 'candidates.npy').astype(bool); un = np.load(d / 'union.npy'); t = un[cand].astype(float); g = np.repeat(game[:, None], 34, 1)[cand]; pos = np.repeat(np.arange(len(cand)), cand.sum(1)); P = {}; pt, bt, per = {}, {}, {}
    for v in V:
        P[v] = [apply(sel['models'][f'danger_{v}_{s}']['platt'], (1 - np.prod(1 - np.load(HERE / f'scores/danger_{v}_{s}.npy'), 1))[cand]) for s in SEEDS]; per[v] = [ap(p, t) for p in P[v]]; pt[v] = float(np.mean(per[v])); b = 0
        for p in P[v]:
            o = np.argsort(-p, kind='stable'); q = p[o]; e = np.r_[np.flatnonzero(q[1:] != q[:-1]), len(q) - 1]; to, go = t[o], g[o]; z = []
            for w in W: wo = w[go]; tp = np.cumsum(to * wo)[e]; m = np.cumsum(wo)[e]; z.append((np.diff(np.r_[0, tp]) * tp / np.maximum(m, 1e-9)).sum() / tp[-1])
            b = b + np.array(z) / 3
        bt[v] = b; print(v, round(pt[v], 4), flush=True)
    anyr = np.repeat(riichi.any(1), cand.sum(1)); R.update(tiles=len(t), dangerous=int(t.sum()), base=float(t.mean()), ap=pt, ap_ci={v: ci(bt[v]) for v in V}, contrasts=compare(pt, bt, per, C), logloss={v: float(np.mean([-(t * np.log(np.clip(p, 1e-9, 1)) + (1 - t) * np.log(np.clip(1 - p, 1e-9, 1))).mean() for p in P[v]])) for v in V},
        strata={n: {v: float(np.mean([ap(p[u], t[u]) for p in P[v]])) for v in V} for n, u in (('リーチ者あり', anyr), ('リーチ者なし', ~anyr))}, levels={})
    for cut in (.05, .1, .2):
        L = {}
        for v in V:
            r = [];
            for p in P[v]: on = p >= cut; k = np.bincount(pos[on], minlength=len(cand)); r.append([t[on].mean(), t[on].sum() / t.sum(), (k > 0).mean(), k[k > 0].mean()])
            L[v] = dict(zip(('precision', 'recall', 'decisions', 'tiles_shown'), np.mean(r, 0).tolist()))
        R['levels'][str(cut)] = L
save(HERE / f'results_{kind}.json', R); print(kind, '集計終了')
