"""Check the presentation integration without retraining or reselection."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import unittest

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

# This Windows runtime can use the existing pure-Python mahjong package in WSL.
# Do not add Linux site-packages globally, which would shadow Windows binaries.
if importlib.util.find_spec('mahjong') is None:
    package = ROOT.parent/'venv/lib/python3.12/site-packages/mahjong'
    spec = importlib.util.spec_from_file_location('mahjong', package/'__init__.py',
                                                submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['mahjong'] = module
    spec.loader.exec_module(module)

from pifw_live import live_result, PublicTrend
from pifw_tehai_yosoku import encode_observation, SCHEMA

sample = json.loads((OUT/'入力教師データ実例.json').read_text(encoding='utf-8'))
g = sample['input_vector']
truth = sample['teacher_counts']

def tiles(counts):
    return [kind for kind, number in enumerate(counts, 1) for _ in range(int(number))]

observation = dict(schema=SCHEMA, observer=0, own_hand=tiles(g[:34]),
                   dora_indicators=tiles(g[34:68]), rivers=[], meld_tiles=[],
                   meld_counts=[], riichi=[], concealed_sizes=[])
for start in (68, 139, 210, 281):
    observation['rivers'].append(tiles(g[start:start+34]))
    observation['meld_tiles'].append(tiles(g[start+34:start+68]))
    observation['meld_counts'].append(int(g[start+68]))
    observation['riichi'].append(int(g[start+69]))
    observation['concealed_sizes'].append(int(g[start+70]))

class FixturePredictor:
    def predict(self, obs):
        return dict(observer=0, remaining=list(map(int, g[355:389])), opponents=[
            dict(seat=i+1, concealed_size=int(g[390+i]), assigned_counts=list(truth[i]),
                 expected_counts=list(map(float, truth[i]))) for i in range(3)])

class IntegrationTests(unittest.TestCase):
    def test_numeric_layout_matches_public_encoder(self):
        rows, seats, remaining, sizes = encode_observation(observation, 'counts', SCHEMA)
        self.assertEqual(rows[0], g[:390])
        self.assertEqual(seats, [1, 2, 3])
        self.assertEqual(sizes, g[390:393])

    def test_live_output_keeps_candidate_size_and_progress(self):
        result = live_result(FixturePredictor(), observation)
        for player in result['opponents']:
            self.assertEqual(sum(player['display_counts']), player['concealed_size'])
            self.assertIn(player['progress_stage'], range(1, 8))
            self.assertFalse(player['progress_evaluated'])
        json.dumps(result, allow_nan=False)

    def test_public_riichi_survives_initial_trend_reset(self):
        obs = dict(observation, riichi=[0, 1, 0, 0])
        result = live_result(FixturePredictor(), obs)
        trend = PublicTrend()
        trend.update(dict(observation=obs, public_context={'discard_history': obs['rivers']}), result)
        self.assertEqual(result['opponents'][0]['progress_stage'], 7)
        self.assertEqual(result['opponents'][0]['progress_source'], 'public_riichi')

suite = unittest.defaultTestLoader.loadTestsFromTestCase(IntegrationTests)
outcome = unittest.TextTestRunner(verbosity=2).run(suite)
if not outcome.wasSuccessful():
    raise SystemExit(1)

import tensorflow as tf
exp = ROOT/'tenhou_data/experiments/plain_river1000_20261222'
predictions = {}
for config in ('plain', 'river'):
    directory = exp/'models'/config/'2026121301/saved_model'
    fn = tf.saved_model.load(str(directory)).signatures['serving_default']
    _, keyword_inputs = fn.structured_input_signature
    assert list(keyword_inputs) == ['public_features']
    assert keyword_inputs['public_features'].shape.as_list() == [None, 410]
    p = fn(public_features=tf.constant([g], tf.float32))['count_probabilities'].numpy()
    assert p.shape == (1, 3, 34, 5) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(-1), 1, atol=2e-6)
    predictions[config] = dict(input_shape=[1, 410], output_shape=list(p.shape),
                               finite=True, probabilities_sum_to_one=True, teacher_not_in_signature=True)

gui = (OUT/'MahjongPredictionPanel.cs').read_text(encoding='utf-8-sig')
assert 'ProgressStage(entry)' in gui and 'badges[stage - 1]' in gui
assert 'displayedSize != concealedSize' in gui
assert 'DangerStage(' not in gui and 'string pace' not in gui
assert 'points:+0' not in gui and ':P0}' not in gui and ':P1}' not in gui
record = dict(integration_tests_run=outcome.testsRun, integration_tests_passed=True,
              selected_models_smoke=predictions, gui_source_checks_passed=True,
              unity_compilation_tested=False, unity_visual_tested=False,
              model_retraining=False, final_evaluation_rerun=False)
(OUT/'実装確認.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
print('Verified live integration and saved model signatures.')
