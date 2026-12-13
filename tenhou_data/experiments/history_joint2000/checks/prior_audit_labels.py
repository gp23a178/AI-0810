"""Supplemental check on OLD final200 only; does not open new final300."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import OUT, read, save, sha
import data
import pifw_ron_arrow_audit as audit

old = audit.OUT
datasets = read(old/'datasets.json')
policy = read(old/'selection.json')['diagnostic_fallback']
data.SEED = read(old/'protocol.json')['seed']
vectors, changes = [], []
for i, game in enumerate(datasets['final']):
    _, info = data.extract(game, 64, True)
    original = read(old/'results/final'/(game['game_id']+'.json'))
    revised = {r['state_index']: r for r in info['records']}
    tp = fp = fn = warning_positions = 0
    changed = 0
    for r in original['records']:
        correct = revised[r['state_index']]
        assert correct['candidates'] == r['candidates']
        actual = set(correct['truth']); before = set(r['truth'])
        assert before <= actual
        changed += len(actual-before)
        predicted = {t for t, score in zip(r['candidates'], r['scores'][policy['family']])
                     if score+1e-12 >= policy['threshold']}
        tp += len(predicted & actual); fp += len(predicted-actual); fn += len(actual-predicted)
        warning_positions += bool(predicted)
    vectors.append([tp, fp, fn, warning_positions, len(original['records'])])
    if changed: changes.append(dict(game_id=game['game_id'], added_legal_ron_candidates=changed))
    if (i+1)%25 == 0: print('old-label-check', i+1, '/200 changes', sum(g['added_legal_ron_candidates'] for g in changes), flush=True)
a = np.asarray(vectors, float)
weights = np.random.default_rng(2026120801+130).multinomial(200, [1/200]*200, size=20000)
boot = weights@a; total = a.sum(0)
def rate(num, den):
    value = num.sum()/den.sum()
    samples = (weights@num)/(weights@den)
    return dict(value=float(value), ci95=np.percentile(samples, [2.5, 97.5]).tolist())
save(OUT/'prior_audit_label_revision.json', dict(old_final_games=200, new_final_opened=False,
    label_revision=4, changed_games=changes, added_positives=sum(g['added_legal_ron_candidates'] for g in changes),
    policy_unchanged=dict(family=policy['family'], threshold=policy['threshold']),
    tp=int(total[0]), fp=int(total[1]), fn=int(total[2]), warnings=int(total[0]+total[1]),
    precision=rate(a[:,0], a[:,0]+a[:,1]), recall=rate(a[:,0], a[:,0]+a[:,2]),
    old_report_unchanged=True, checker_sha256=sha(Path(__file__))))
print(read(OUT/'prior_audit_label_revision.json'))
