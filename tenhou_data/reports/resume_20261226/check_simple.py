"""残り枚数だけを使う予測（学習なし）と3モデルを、同じ400対局で比べる。結果ファイルは変えない。"""
import json, sys; from pathlib import Path; import numpy as np; from math import comb
E = Path(__file__).resolve().parents[2] / 'experiments'; S = E / 'three_stage_20261224'; sys.path.insert(0, str(E / 'all_models20_20261224')); from stats import draws, ci, ratio
z = np.load(S / 'scores.npz'); X, Y, T = [], [], []
for g in json.load(open(S / 'final_complete.json'))['games']:
    with np.load(S / f'data/{g}.npz') as d: X.append(d['x']); Y.append(d['y']); T.append(np.stack([((d['events'][:, :, 0] == s) & (d['events'][:, :, 1] == 3)).sum(1) for s in (1, 2, 3)], 1))
x, y, t = np.concatenate(X).astype(int), np.concatenate(Y).astype(int), np.concatenate(T); rest = x[:, 355:389]; size = y.sum(-1); game = np.repeat(z['game'][:, None], 3, 1); rng = np.random.default_rng(0)
# 残りr枚・見えない牌N枚・伏せ牌n枚のとき、その牌をk枚以上持つ確率（公開情報だけ）。高い順にn個選ぶ＝期待一致枚数が最大
cache = {}
def tail(N, n):
    if (N, n) not in cache:
        c = comb(N, n); cache[N, n] = np.array([[sum(comb(r, j) * comb(N - r, n - j) for j in range(k, min(r, n) + 1)) / c if k <= r else -1 for k in range(1, 5)] for r in range(5)])
    return cache[N, n]
base = np.zeros((3,) + size.shape); kinds = 0
for i in range(len(x)):
    N = int(rest[i].sum())
    for o in range(3):
        n = int(size[i, o]); q = tail(N, n)[rest[i]].ravel()
        for rep in range(3): j = np.lexsort((rng.random(136), -np.round(q, 12)))[:n]; base[rep, i, o] = np.minimum(np.bincount(j // 4, minlength=34), y[i, o]).sum()
base = base.mean(0); V = {'残り枚数だけ': base, **{n: np.mean([z[f'{k}_{s}'] for s in range(3)], 0) for k, n in (('plain', '標準'), ('river', '河考慮'), ('new', '本研究'))}}; W = draws(400)
ri = x[:, [208, 279, 350]] > 0; me = x[:, [207, 278, 349]] > 0; one = np.ones_like(ri); R = {}
for name, u in {'全体': one, '序盤': t <= 6, '中盤': (t > 6) & (t <= 12), '終盤': t > 12, 'リーチ中': ri, '鳴きあり': me, **{f'{k}巡目': np.minimum(t, 17) == k for k in range(18)}}.items():
    D = {n: ratio(v[u].astype(float), np.ones(u.sum()), game[u], W) for n, v in V.items()}; m = size[u].mean(); R[name] = {n: dict(match=a, percent=100 * a / m) for n, (a, _) in D.items()}; b, B = D['残り枚数だけ']
    R[name]['差'] = {n: [D[n][0] - b] + ci(D[n][1] - B) for n in ('標準', '河考慮', '本研究')}
    print(name, int(u.sum()), {n: (round(v['match'], 3), round(v['percent'], 1)) for n, v in R[name].items() if n != '差'}, '本研究−残り枚数だけ', np.round(R[name]['差']['本研究'], 3))
json.dump(R, open('単純な予測との比較.json', 'w'), ensure_ascii=False, indent=1)
