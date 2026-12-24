"""Sampling reference, development-only selection/calibration, one locked final evaluation."""
import multiprocessing, sys, time
import numpy as np
from prepare import OUT, M, read, save, sha, PROTOCOL
SEEDS = PROTOCOL['model_seeds']; LEVELS = PROTOCOL['display_levels']
SAMPLES = 128


def sample_game(job):
    path, x, extra, hand, seed = job
    from pifw_live import sample_hands
    from pifw_danger import contexts_from_public
    records = read(path); assert len(records) == len(x)
    result = np.zeros((len(x), 34), np.float32); seconds = 0.
    for i, r in enumerate(records):
        tick = time.perf_counter()
        obs = r['request']['observation']; me = obs['observer']
        contexts = contexts_from_public(obs, r['request']['public_context'])
        seats = [(me + k) % 4 for k in (1, 2, 3)]
        rng = np.random.default_rng([seed, i])
        expected = (hand[i] * np.arange(5)).sum(-1)
        candidates = frozenset(r['candidates'])
        for _ in range(SAMPLES):
            hands, _u = sample_hands(expected, x[i, 355:389].astype(int), extra[i, :3].astype(int), rng)
            hit = set()
            for o, s in enumerate(seats):
                hit |= M.hypothesis_ron(tuple(int(v) for v in hands[o]), contexts[s], candidates)
            for t in hit:
                result[i, t - 1] += 1 / SAMPLES
        seconds += time.perf_counter() - tick
    return result, seconds


def sampling(role):
    d = np.load(OUT / f'cache/{role}_y.npz'); a = {k: d[k] for k in ('x', 'extra', 'hand', 'game')}
    jobs = []
    for i, g in enumerate(read(OUT / f'{role}_complete.json')['games']):
        u = a['game'] == i
        jobs.append((OUT / 'data' / role / (g + '.json'), a['x'][u], a['extra'][u], a['hand'][u], PROTOCOL['seed'] + i))
    with multiprocessing.get_context('spawn').Pool(int(__import__('os').environ.get('WORKERS', 9))) as pool:
        r = pool.map(sample_game, jobs, chunksize=4)
    np.save(OUT / f'cache/{role}_S.npy', np.concatenate([v for v, _ in r]))
    print(role, 'sampling seconds/decision', sum(s for _, s in r) / len(a['x']), flush=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def platt(p, t):
    """Damped Newton: a step is kept only when it lowers the log loss."""
    z = np.stack([logit(p), np.ones(len(p))], 1)
    center, scale = z[:, 0].mean(), z[:, 0].std() + 1e-9
    v = np.stack([(z[:, 0] - center) / scale, z[:, 1]], 1)
    loss = lambda w: float((np.logaddexp(0, v @ w) - t * (v @ w)).mean())
    w = np.array([0., float(logit(t.mean()))]); now = loss(w)
    for _ in range(50):
        q = 1 / (1 + np.exp(-np.clip(v @ w, -35, 35))); g = v.T @ (q - t) / len(t)
        d = np.linalg.solve((v * (q * (1 - q))[:, None]).T @ v / len(t) + 1e-9 * np.eye(2), g)
        size = 1.
        while size > 1e-6 and loss(w - size * d) > now:
            size /= 2
        if size <= 1e-6 or np.abs(size * d).max() < 1e-9:
            break
        w = w - size * d; now = loss(w)
    return [float(w[0] / scale), float(w[1] - w[0] * center / scale)]


def apply(w, p):
    return 1 / (1 + np.exp(-np.clip(w[0] * logit(p) + w[1], -35, 35)))


def truth(role):
    d = np.load(OUT / f'cache/{role}_y.npz'); c = d['candidates'].astype(bool)
    game = np.repeat(d['game'][:, None], 34, 1)[c]
    return c, d['union'][c].astype(float), game, d


def ap(p, t, w=None):
    o = np.argsort(-p, kind='stable'); s = p[o]; ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    w = np.ones(len(p)) if w is None else w
    tp = np.cumsum((t * w)[o])[ends]; n = np.cumsum(w[o])[ends]
    return float((np.diff(np.r_[0, tp]) * tp / np.maximum(n, 1e-9)).sum() / tp[-1])


def freeze():
    c, t, _, _d = truth('development'); info = {}
    for v in 'RABC':
        for s in SEEDS:
            p = (1 - np.prod(1 - np.load(OUT / f'models/{v}_{s}/development.npy'), 1))[c]
            info[f'{v}_{s}'] = dict(platt=platt(p, t), development_ap=ap(p, t),
                development_loss=read(OUT / f'models/{v}_{s}/complete.json')['best'], weights=sha(OUT / f'models/{v}_{s}/best.weights.h5'))
    p = np.load(OUT / 'cache/development_S.npy')[c]; info['S'] = dict(platt=platt(p + 1e-3, t), development_ap=ap(p, t))
    mean = {v: float(np.mean([info[f'{v}_{s}']['development_loss'] for s in SEEDS])) for v in 'ABC'}
    best = min(mean, key=mean.get); seed = min(SEEDS, key=lambda s: info[f'{best}_{s}']['development_loss'])
    save(OUT / 'selection.json', dict(variant=best, seed=seed, mean_development_loss=mean, models=info, levels=LEVELS,
         sources={n: sha(OUT / n) for n in ('prepare.py', 'features.py', 'ron_train.py', 'ron_evaluate.py')}))
    for k, i in info.items(): print(k, {a: b for a, b in i.items() if a != 'weights'})
    print('selected', best, seed, mean)


def final():
    from ron_train import network, load, predict
    sel = read(OUT / 'selection.json')
    for n, h in sel['sources'].items(): assert sha(OUT / n) == h, n
    f, y = load('final'); c, t, game, d = truth('final'); p = {}
    for v in 'RABC':
        for s in SEEDS:
            k = f'{v}_{s}'; assert sha(OUT / f'models/{k}/best.weights.h5') == sel['models'][k]['weights']
            m = network(v, f.shape[-1]); m.load_weights(OUT / f'models/{k}/best.weights.h5')
            p[k] = apply(sel['models'][k]['platt'], (1 - np.prod(1 - predict(m, f, y['use']), 1))[c])
    p['S'] = apply(sel['models']['S']['platt'], np.load(OUT / 'cache/final_S.npy')[c] + 1e-3)
    np.savez(OUT / 'final_predictions.npz', truth=t, game=game, **p)
    n = game.max() + 1; rng = np.random.default_rng(PROTOCOL['seed'])
    groups = {v: [f'{v}_{s}' for s in SEEDS] for v in 'RABC'}; groups['S'] = ['S']
    point = {v: float(np.mean([ap(p[k], t) for k in ks])) for v, ks in groups.items()}
    # Presort once per model; each draw only reweights whole games.
    order = {}
    for k, q in p.items():
        o = np.argsort(-q, kind='stable'); s = q[o]
        order[k] = (t[o], game[o], np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1])
    draws = {v: np.zeros(2000) for v in groups}
    chosen = f"{sel['variant']}_{sel['seed']}"; level_draws = {k: np.zeros((2000, 3)) for k in LEVELS}
    for b in range(2000):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for v, ks in groups.items():
            for k in ks:
                to, go, e = order[k]; wo = w[go]; tp = np.cumsum(to * wo)[e]; m = np.cumsum(wo)[e]
                draws[v][b] += (np.diff(np.r_[0, tp]) * tp / np.maximum(m, 1e-9)).sum() / tp[-1] / len(ks)
        wg = w[game]
        for name, cut in LEVELS.items():
            on = p[chosen] >= cut
            level_draws[name][b] = [(wg * t * on).sum() / max(1, (wg * on).sum()), (wg * t * on).sum() / (wg * t).sum(), (wg * on).sum()]
    ci = lambda z, a=5: [float(np.percentile(z, a / 2)), float(np.percentile(z, 100 - a / 2))]
    result = dict(positions=len(c), games=int(n), candidates=len(t), dangerous=int(t.sum()), base_rate=float(t.mean()),
        ap={v: dict(value=point[v], ci95=ci(draws[v])) for v in groups},
        brier={v: float(np.mean([((p[k] - t) ** 2).mean() for k in ks])) for v, ks in groups.items()},
        contrasts={f'{a}-{b}': dict(value=point[a] - point[b], simultaneous95=ci(draws[a] - draws[b], 5 / 3),
                   per_seed=[ap(p[x], t) - ap(p[z], t) for x, z in zip(groups[a], groups[b] * (3 if b == 'S' else 1))])
                   for a, b in PROTOCOL['contrasts']}, selected=chosen, levels={}, bands=[], reference={})
    pos = np.repeat(np.arange(len(c)), c.sum(1))
    for name, cut in LEVELS.items():
        on = p[chosen] >= cut; z = level_draws[name]
        result['levels'][name] = dict(cut=cut, tiles=int(on.sum()), hit=int(t[on].sum()), precision=float(t[on].mean()) if on.any() else None,
            precision_ci=ci(z[:, 0]), recall=float(t[on].sum() / t.sum()), recall_ci=ci(z[:, 1]), decisions=float(len(np.unique(pos[on])) / len(c)))
        # Reference at the same number of warned tiles.
        k = int(on.sum())
        if k:
            for r in ('S', f"R_{sel['seed']}"):
                tie = np.lexsort((np.random.default_rng(0).random(len(t)), -p[r]))[:k]
                result['reference'][f'{name}_{r}'] = float(t[tie].mean())
    edges = [0, .01, .02, .05, .1, .2, 1.01]
    for lo, hi in zip(edges, edges[1:]):
        u = (p[chosen] >= lo) & (p[chosen] < hi)
        if u.any(): result['bands'].append(dict(low=lo, high=hi, tiles=int(u.sum()), predicted=float(p[chosen][u].mean()), actual=float(t[u].mean())))
    riichi = np.repeat((d['riichi'].max(1) > 0), c.sum(1))
    result['strata'] = {nme: dict(tiles=int(u.sum()), rate=float(t[u].mean()), **{v: float(np.mean([ap(p[k], t, u.astype(float)) for k in ks])) for v, ks in groups.items()})
                        for nme, u in (('riichi', riichi), ('no_riichi', ~riichi))}
    save(OUT / 'results.json', result)
    import json; print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    {'freeze': freeze, 'final': final, 'final_sampling': lambda: sampling('final'), 'development': lambda: sampling('development')}[sys.argv[1]]()
