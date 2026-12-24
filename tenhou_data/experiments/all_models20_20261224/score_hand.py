"""確率から、相手の伏せ牌枚数と同じ枚数の予測手牌を作り、一致枚数を数える。"""
from core import *
import importlib.util
sys.path.insert(0, str(EXP / 'history_joint2000')); sys.path.insert(0, str(ROOT))
s = importlib.util.spec_from_file_location('legacy_scoring', EXP / 'quick_rank_cnn100/run.py'); L = importlib.util.module_from_spec(s); s.loader.exec_module(L)
d = HERE / 'cache/final'; a = {k: np.load(d / f'{k}.npy') for k in ('x', 'extra', 'events', 'y', 'game')}
for name in sys.argv[1:]:
    t = HERE / f'scores/hand_{name}.npz'; t.parent.mkdir(exist_ok=True)
    if t.exists(): continue
    p = np.load(d / f'hand_{name}.npy').astype(np.float64); p /= p.sum(-1, keepdims=True); hands, _, _ = L.evaluate_one(p, a, a['game'], int(a['game'].max()) + 1)
    nll = -np.log(np.maximum(np.take_along_axis(p, a['y'][..., None].astype(int), -1)[..., 0], 1e-30)).mean(-1); match = np.minimum(hands, a['y']).sum(-1); np.savez_compressed(t, match=match.astype(np.uint8), nll=nll); print(name, round(float(match.mean()), 4), round(float(nll.mean()), 5), flush=True)
