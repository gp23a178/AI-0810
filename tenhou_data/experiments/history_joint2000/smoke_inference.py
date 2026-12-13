"""Inference-only parity checks on old fixtures, before final data is unlocked."""
import numpy as np
from common import OUT, read, save
from data import extract
import pifw_ron_arrow_audit as audit
from evaluate import load_model, public_forward, generator, score_sets, bounded_scalar, fit_platt, sigmoid

assert abs(bounded_scalar(lambda x: (x-1.7)**2)-1.7) < 1e-6
rng = np.random.default_rng(91)
test_scores = rng.normal(0, 2, 30000)
test_target = rng.random(len(test_scores)) < sigmoid(.7*test_scores-2.)
assert np.max(np.abs(fit_platt(test_scores, test_target)-[.7, -2.])) < .1

current = load_model('current')
game = read(audit.OUT/'datasets.json')['oracle_old_games'][0]
d, info = extract(game, 8, True)
x, extra, events = d['x'].astype(np.float32), d['extra'], d['events']
p = public_forward(current, 'current', x, extra, events)['p']
for i, record in enumerate(info['records']):
    expected = np.asarray([p['expected_counts'] for p in current.predict(record['request']['observation'], strategy='none')['opponents']])
    np.testing.assert_allclose((p[i]*np.arange(5)).sum(-1), expected, atol=1e-6)
import tensorflow as tf
model = tf.saved_model.load(str(OUT/'tests/saved_model'))
out = public_forward(model, 'history_joint_aux', x, extra, events)
assert out['p'].shape == (len(x), 3, 34, 5)
np.testing.assert_allclose(out['p'].sum(-1), 1., atol=1e-6)
hands = generator(model, 'history_joint_aux', x[0], extra[0], events[0], out['p'][0], 17)
assert hands.shape == (128, 3, 34)
score = score_sets(hands, info['records'][0]['request'], frozenset(info['records'][0]['candidates']))
assert np.isfinite(score['union']).all()
save(OUT/'smoke_inference_complete.json', dict(current_expected_counts_parity=True,
    public_saved_model_signature=True, free_running_generator=True, candidate_scoring=True,
    fixture_games=1, fixture_positions=len(x), calibration_optimizer=True))
print('Current-model parity and new inference path passed')
