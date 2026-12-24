from core import *
def ap(p, t, w=None):
    o = np.argsort(-p, kind='stable'); s = p[o]; e = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]; w = np.ones(len(p)) if w is None else w
    tp = np.cumsum((t * w)[o])[e]; n = np.cumsum(w[o])[e]; return float((np.diff(np.r_[0, tp]) * tp / np.maximum(n, 1e-9)).sum() / tp[-1])
def draws(games, n=2000):
    r = np.random.default_rng(20261224); return np.stack([np.bincount(r.integers(0, games, games), minlength=games) for _ in range(n)]).astype(float)
def ci(z, level=5): return [float(np.percentile(z, level / 2)), float(np.percentile(z, 100 - level / 2))]
def ratio(num, den, game, W):
    """対局ごとの合計から、再抽出した平均を計算。"""
    G = W.shape[1]; a = np.bincount(game, num, G); b = np.bincount(game, den, G); return float(a.sum() / b.sum()), W @ a / np.maximum(W @ b, 1e-9)
def compare(point, boot, per, contrasts):
    k = len(contrasts); return {f'{a}-{b}': dict(value=point[a] - point[b], simultaneous95=ci(boot[a] - boot[b], 5 / k), per_seed=[x - z for x, z in zip(per[a], per[b])]) for a, b in contrasts}
