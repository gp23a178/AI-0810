"""最終評価を開く前に、重み・確率補正・比べ方を固定する。"""
import sys; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'all_models20_20261224'))
import core; from core import *; HERE = Path(__file__).resolve().parent
from stats import ap; sys.path.insert(0, str(RON)); from ron_evaluate import platt
d = HERE / 'cache/development'; c = np.load(d / 'candidates.npy') > 0; t = np.load(d / 'union.npy')[c].astype(float); W = {}; P = {}
for f in sorted((HERE / 'models').iterdir()): m = read(f / 'complete.json'); assert sha(f / 'best.weights.h5') == m['weights_sha256'] and len(m['history']) == 20; W[f.name] = m['weights_sha256']; print(f.name, round(m['development'], 5), m['best_epoch'], '周目')
for s in SEEDS:
    q = (1 - np.prod(1 - np.load(HERE / f'models/danger_research_{s}/development.npy'), 1))[c]; P[str(s)] = platt(q, t); print(s, '調整用AP', round(ap(q, t), 4))
assert len(W) == 12; save(HERE / 'selection.json', dict(weights=W, platt=P, comparison='標準（手牌予測なし）／午前（★ありの手牌予測）／新（今の本研究の手牌予測）', primary='相手情報=対数損失、危険牌=AP。新−午前、新−標準の2比較で調整した同時95%区間、対局単位2000回、未使用400対局'))
