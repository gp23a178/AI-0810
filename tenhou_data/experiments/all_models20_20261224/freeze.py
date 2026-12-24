"""全学習の終了後、最終評価を開く前に、重み・点数差などの採否・確率補正・段階の判断を固定する。"""
from core import *
from stats import *
sys.path.insert(0, str(RON)); from ron_evaluate import platt; sys.path.remove(str(RON))
d = HERE / 'cache/development'; Y = {k: np.load(d / f'{k}.npy') for k in ('candidates', 'union', 'shanten')}; c = Y['candidates'].astype(bool); t = Y['union'][c].astype(float)
yd = np.minimum(Y['shanten'], 3); free = np.load(d / 'x.npy')[:, [208, 279, 350]] == 0; info = {}; res = dict(state={}, danger={}, hand={})
for f in ('hand', 'state', 'danger'):
    for v in PROTOCOL[f]['variants']:
        rows = []
        for s in SEEDS:
            p = HERE / f'models/{f}_{v}_{s}'; m = read(p / 'complete.json'); assert sha(p / 'best.weights.h5') == m['weights_sha256'] and len(m['history']) == EPOCHS
            r = dict(loss=m['development'], best_epoch=m['best_epoch'], seconds=m['seconds']); info[p.name] = dict(weights=m['weights_sha256'])
            if f == 'danger': q = (1 - np.prod(1 - np.load(p / 'development.npy'), 1))[c]; r['ap'] = ap(q, t); info[p.name]['platt'] = platt(q, t)
            if f == 'state':
                lp = np.load(p / 'development.npy')[free]; y = yd[free]; r['tenpai_ap'] = ap(lp[:, 0], (y == 0).astype(float)); pr = np.exp(lp)
                five = np.where(pr[:, 0] >= .5, 0, 1 + pr[:, 1:].argmax(1)); far = np.stack([pr[:, 1], pr[:, 2] + pr[:, 3]], 1); four = np.where(pr[:, 0] >= .5, 0, 1 + far.argmax(1))
                r['four_accuracy'] = float((four == np.minimum(y, 2)).mean()); r['five_accuracy'] = float((five == y).mean())
            rows.append(r)
        res[f][v] = rows
for v in ('half0', 'half1'):
    for k in ('research', 'nocut'):
        for s in SEEDS: p = HERE / f'models/state_{k}_{s}_{v}'; info[p.name] = dict(weights=read(p / 'complete.json')['weights_sha256'])
gain = dict(state=[a['loss'] - b['loss'] for a, b in zip(res['state']['research'], res['state']['score'])], danger=[b['ap'] - a['ap'] for a, b in zip(res['danger']['research'], res['danger']['score'])])
adopt = {k: bool(min(v) > 0) for k, v in gain.items()}
save(HERE / 'selection.json', dict(models=info, development=res, score_gain=gain, score_adopted=adopt, sources={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}))
for f in res:
    for v, r in res[f].items(): print(f, v, {k: [round(x[k], 5) for x in r] for k in r[0]})
print('点数差などの効果（正なら改善）', gain, '採用', adopt)
