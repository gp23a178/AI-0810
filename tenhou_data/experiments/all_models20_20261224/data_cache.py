"""手牌状態・危険牌用の局面をまとめる。python data_cache.py train development / final"""
from core import *
def build(role, folder, games):
    keep = {k: [] for k in ('x', 'extra', 'events', 'y', 'shanten', 'ron', 'union', 'candidates')}; big = {}; game = []
    done = {k: [] for k in ('x', 'extra', 'timing', 'state', 'sf', 'score', 'shanten', 'ron', 'union', 'candidates')}
    if role == 'final': done.update(events=[], y=[])
    cols = None
    def flush():
        nonlocal cols
        a = {k: np.concatenate(v) for k, v in keep.items()}
        t, s = timing_features(a['x'], a['events']); f, cols, sc = state_features(a['x'], a['extra'], a['events'], t)
        ri = a['x'][:, [139 + 69, 210 + 69, 281 + 69]] > 0
        assert np.array_equal(ri, np.stack([((a['events'][:, :, 0] == o) & (a['events'][:, :, 1] == 10)).any(1) for o in (1, 2, 3)], 1)), 'リーチの記録'
        assert (a['shanten'][ri] == 0).all()
        for k, v in dict(a, extra=a['extra'][:, :20], timing=t, state=s, sf=f.astype(np.float16), score=sc).items():
            if k in done: done[k].append(v)
        for v in keep.values(): v.clear()
    for i, g in enumerate(games):
        with np.load(folder / (g + '.npz')) as d:
            for k in keep: keep[k].append(d[k])
            game += [i] * len(d['x'])
        if (i + 1) % 100 == 0 or i + 1 == len(games): flush()
    for k, v in done.items(): write(HERE / 'cache' / role / f'{k}.npy', np.concatenate(v)); v.clear()
    write(HERE / 'cache' / role / 'game.npy', np.array(game, np.int32)); save(HERE / 'cache/cut_columns.json', cols)
    print(role, len(games), '対局', len(game), '局面', flush=True)
for role in sys.argv[1:]:
    src = HERE if role == 'final' else RON
    build(role, src / 'data' / role, read(src / f'{role}_complete.json')['games'])
    if role != 'final':       # 前回の特徴量と同じ並びであることを確認
        y = np.load(RON / f'cache/{role}_y.npz')
        for k in ('ron', 'union', 'candidates', 'game'): assert np.array_equal(y[k], np.load(HERE / 'cache' / role / f'{k}.npy')), k
        print('  前回と同じ局面・正解の並びを確認', flush=True)
