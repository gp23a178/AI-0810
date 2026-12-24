"""最終評価。freeze → select → extract → cache → base → hand → predict → evaluate の順。"""
from he_common import *
step = sys.argv[1] if len(sys.argv) > 1 else ''
R0 = 'cache/final'
def old(name, *rep):
    core.HERE = ME; src = (A / name).read_text()
    for a, b in rep: assert a in src, a; src = src.replace(a, b)
    exec(compile(src, name, 'exec'), {'__name__': 'old', '__file__': str(A / name)})
def one(g):
    p = ME / 'data/final' / (g['game_id'] + '.npz')
    if p.exists(): return None
    sys.path[:0] = [str(EXPS / 'history_joint2000'), str(ROOT)]
    from data import extract
    try: a, _ = extract(g, 32, False)
    except Exception as e: return g['game_id'], repr(e)[:200]
    t = p.with_suffix('.partial')
    with t.open('wb') as f: np.savez_compressed(f, **a)
    os.replace(t, p)
def main():
    if step == 'freeze':
        from stats import ap; sys.path.insert(0, str(RON)); from ron_evaluate import platt
        d = ME / 'cache/development'; c = np.load(d / 'candidates.npy') > 0; t = np.load(d / 'union.npy')[c].astype(float); W, P = {}, {}
        for n, h in (('なし', ME), ('あり', NOW)):
            for s in SEEDS:
                f = h / f'models/danger_research_{s}'; m = read(f / 'complete.json'); assert sha(f / 'best.weights.h5') == m['weights_sha256'] and len(m['history']) == 20; W[f'{n}_{s}'] = m['weights_sha256']
                q = (1 - np.prod(1 - np.load(f / 'development.npy'), 1))[c]; P[f'{n}_{s}'] = platt(q, t); print(n, s, m['best_epoch'], '周目 損失', round(m['development'], 5), '調整用AP', round(ap(q, t), 4))
        for s in SEEDS: assert P[f'あり_{s}'] == read(NOW / 'selection.json')['platt'][str(s)]
        save(ME / 'selection.json', dict(weights=W, platt=P))
    if step == 'select':        # IDだけを選ぶ。正解は作らない
        old('select_final.py', ('Random(20261224)', 'Random(2026122405)'), (', 400)', ', 1000)'), ('len(ids) == 400', 'len(ids) == 1000'), ('for p in (RON, BASE, PHASE):', "for p in (RON, BASE, PHASE, *[EXP / k for k in ('all_models20_20261224', 'state_danger_20261224', 'cut_compare_20261224')]):"), ("save(HERE / 'protocol.json', dict(PROTOCOL, fresh_pool=len(u), used_games=len(used))); ", ''), ('選んだ対局 400', '選んだ対局 1000'))
    if step == 'extract':
        assert (ME / 'selection.json').exists(); import concurrent.futures, multiprocessing; (ME / 'data/final').mkdir(parents=True, exist_ok=True); G = read(ME / 'datasets.json')['final']
        with concurrent.futures.ProcessPoolExecutor(3, mp_context=multiprocessing.get_context('spawn')) as ex: bad = [r for r in ex.map(one, G, chunksize=4) if r]
        b = {r[0] for r in bad}; save(ME / 'final_complete.json', dict(errors=bad, games=[g['game_id'] for g in G if g['game_id'] not in b])); print('対局', len(G) - len(b), '読み取り不能', bad)
    if step == 'cache': sys.argv = ['x', 'final']; old('data_cache.py')
    if step == 'base': old('final_base.py')
    if step == 'hand':
        zero('final')
        for f in (ME / R0).glob('*.npy'):
            if not f.name.startswith(('hand_', 'tenpai_')): link(f, WITH / R0 / f.name)
        for a in ('cache/final_f.npy', 'cache/cut_columns.json', 'data', 'final_complete.json'): link(ME / a, WITH / a)
        link(NOW / 'models', WITH / 'models'); sys.path.insert(0, str(NOW)); import hand_new; hand_new.HERE = WITH; hand_new.run('final')
    if step == 'predict':
        import state, danger; sel = read(ME / 'selection.json')['weights']; (ME / 'scores').mkdir(exist_ok=True)
        for n, h in (('なし', ME), ('あり', WITH)):
            state.HERE = danger.HERE = h
            for s in SEEDS:
                w = h / f'models/danger_research_{s}/best.weights.h5'; assert sha(w) == sel[f'{n}_{s}']; state.tenpai('score', s, 'final'); link(f'tenpai_score_{s}.npy', h / R0 / f'tenpai_research_{s}.npy')
                m = danger.network('research', len(danger.NAMES) + len(danger.NEW), s); m.load_weights(w); write(ME / f'scores/{n}_{s}.npy', danger.predict(m, danger.Data('final', 'research', s)))
            print(n, '予測終了', flush=True)
    if step == 'evaluate':
        from stats import ap, draws, ci; sys.path.insert(0, str(RON)); from ron_evaluate import apply
        d = ME / R0; game = np.load(d / 'game.npy'); G = int(game.max()) + 1; W = draws(G); c = np.load(d / 'candidates.npy') > 0; t = np.load(d / 'union.npy')[c].astype(float); g = np.repeat(game[:, None], 34, 1)[c]; pos = np.repeat(np.arange(len(c)), c.sum(1)); pl = read(ME / 'selection.json')['platt']; per, B, L, LB = {}, {}, {}, {}
        for n in ('なし', 'あり'):
            per[n] = []; B[n] = 0; L[n] = []; LB[n] = 0
            for s in SEEDS:
                p = apply(pl[f'{n}_{s}'], (1 - np.prod(1 - np.load(ME / f'scores/{n}_{s}.npy'), 1))[c]); per[n].append(ap(p, t)); o = np.argsort(-p, kind='stable'); q = p[o]; e = np.r_[np.flatnonzero(q[1:] != q[:-1]), len(q) - 1]; to, go = t[o], g[o]; z = []
                for w in W: wo = w[go]; tp = np.cumsum(to * wo)[e]; m = np.cumsum(wo)[e]; z.append((np.diff(np.r_[0, tp]) * tp / np.maximum(m, 1e-9)).sum() / tp[-1])
                B[n] = B[n] + np.array(z) / 3; on = p >= .1; k = np.bincount(pos[on], minlength=len(c)); L[n].append([t[on].mean(), t[on].sum() / t.sum(), (k > 0).mean(), k[k > 0].mean()])
                hit, shown, tot = (np.bincount(g, v, G) for v in (t * on, on.astype(float), t)); LB[n] = LB[n] + np.stack([W @ hit / (W @ shown), W @ hit / (W @ tot)], 1) / 3
        A1 = {n: float(np.mean(v)) for n, v in per.items()}; lv = {n: np.mean(v, 0) for n, v in L.items()}; dl = LB['あり'] - LB['なし']
        R = dict(games=G, positions=len(c), tiles=len(t), dangerous=int(t.sum()), rate=float(t.mean()), ap=A1, ap_ci={n: ci(b) for n, b in B.items()}, per_seed=per, diff=A1['あり'] - A1['なし'], diff_ci=ci(B['あり'] - B['なし']), diff_seed=[a - b for a, b in zip(per['あり'], per['なし'])],
            level10={n: dict(zip(('precision', 'recall', 'decisions', 'tiles'), v.tolist())) for n, v in lv.items()}, level10_diff={k: dict(value=float(lv['あり'][i] - lv['なし'][i]), ci=ci(dl[:, i])) for i, k in enumerate(('precision', 'recall'))})
        save(ME / 'results.json', R); print(json.dumps(R, ensure_ascii=False, indent=1))
if __name__ == '__main__': main()
