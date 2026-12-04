"""Verify saved models, data separation, public inference, and completed evaluations."""
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import tensorflow as tf
import pifw_context_calibration
from pifw_probability_calibration import frozen_base, weights_digest
from pifw_tehai_yosoku import HandPredictor, model_path, SCHEMA, encode_observation, DEFAULT_MODEL_NAME
from paifu_csv_henkan import cached_zip
from prepare import atomic_json, model_hashes, CONTEXT_NAME, CONTROL_NAME
from pifw_maintenance_records import cache_metadata_for_verification


def main():
    selected = json.loads((OUT/'selection.json').read_text())
    complete = json.loads((OUT/'training_completed.json').read_text())
    assert model_hashes() == selected['frozen_parent_model_hashes']
    cal = {g['game_id'] for g in selected['calibration_games']}
    final = {g['game_id'] for g in selected['final_test_games']}
    previous = set(selected['excluded_game_ids'])
    assert len(cal) == len(final) == 100 and not cal & final and not (cal|final) & previous
    assert set(cache_metadata_for_verification(OUT/'calibration_cache/dataset_complete.json')['ids']) == cal
    assert set(cache_metadata_for_verification(OUT/'final_feature_cache/dataset_complete.json')['ids']) == final
    for game in selected['calibration_games']+selected['final_test_games']:
        payload = cached_zip(game['source_zip']).read(game['member'])
        assert hashlib.sha256(payload).hexdigest() == game['payload_sha256']
    base = tf.keras.models.load_model(model_path('pifw_count_distribution_0to4_200')/'tehai_yosoku.keras', compile=False)
    base_hash = weights_digest(base)
    state = json.loads((OUT/'checkpoints/state.json').read_text())
    pair = tf.keras.models.load_model(OUT/'checkpoints'/state['model_file'])
    assert state['completed_epochs'] == 12 and int(pair.optimizer.iterations.numpy()) == complete['optimizer_steps']
    assert all(len(v) == 12 for v in state['history'].values())
    assert weights_digest(frozen_base(pair)) == base_hash
    observation = dict(schema=SCHEMA, observer=0, own_hand=[1,1,1,1,2,3,4,5,6,7,8,9,11,12],
        rivers=[[],[14],[15],[16]], meld_tiles=[[],[],[],[]], meld_counts=[0]*4,
        riichi=[0]*4, dora_indicators=[19], concealed_sizes=[14,13,13,13])
    rows, _, remaining, sizes = encode_observation(observation, 'counts')
    for name, kind, parameters in [(CONTEXT_NAME,'context',196),(CONTROL_NAME,'control',28)]:
        manifest = json.loads((model_path(name)/'model.json').read_text())
        assert len(manifest['base_train_game_ids']) == 200
        assert set(manifest['calibration_train_game_ids']) == cal
        assert set(manifest['test_game_ids']) == final
        assert len(manifest['train_game_ids']) == 300 and not set(manifest['train_game_ids']) & final
        assert manifest['test_positions'] == 106632 and manifest['test_target_rows'] == 106632*12
        model = tf.keras.models.load_model(model_path(name)/'tehai_yosoku.keras', compile=False)
        assert weights_digest(frozen_base(model)) == base_hash
        assert sum(int(np.prod(v.shape)) for v in model.trainable_variables) == parameters
        predictor = HandPredictor(model_path(name))
        result = predictor.predict(observation)
        probability = np.array([p['count_probabilities'] for p in result['opponents']])
        mu = np.array([p['expected_counts'] for p in result['opponents']])
        hands = np.array([p['assigned_counts'] for p in result['opponents']])
        np.testing.assert_allclose(probability.sum(-1), 1, atol=1e-6)
        np.testing.assert_allclose(mu, probability@np.arange(5), atol=1e-6)
        np.testing.assert_allclose(probability, model(np.asarray(rows,dtype=np.float32)).numpy(), atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(probability, pair(np.asarray(rows,dtype=np.float32))[kind].numpy(), atol=1e-6, rtol=1e-5)
        np.testing.assert_array_equal(hands.sum(1), sizes)
        np.testing.assert_array_equal(hands, predictor.allocate_features(rows)[0])
        assert np.all(hands.sum(0) <= remaining) and np.all(hands >= 0) and np.all(hands <= 4)
        assert np.all(probability[:,0,1:] == 0) and np.any(probability[:,:,4] > 0)
    assert DEFAULT_MODEL_NAME == 'pifw_mse_achievement_day'
    assert (OUT/'tests.log').read_text().rstrip().endswith('OK')
    assert not list(OUT.rglob('*.partial*'))
    evaluated = (OUT/'evaluation_completed.json').exists()
    if evaluated:
        for role in ['final','development']:
            result = json.loads((OUT/role/'comparison.json').read_text())
            assert result['games'] == 100 and result['allocation_cases'] == 12800
            assert len(list((OUT/role/'per_game').glob('*.json'))) == 100
    atomic_json(OUT/'verification.json', dict(base_weights_unchanged=True, original_models_unchanged=True,
        calibration100_and_final100_disjoint=True, previous308_excluded=True,
        source_payloads_verified=200, completed_epochs=12, optimizer_steps=complete['optimizer_steps'],
        probability_and_expected_counts_consistent=True, public_observation_inference=True,
        allocation_constraints=True, class_four_probability_supported=True,
        tests_passed=19, default_model_unchanged=True, evaluation_complete=evaluated))
    print('Verification passed; evaluation_complete=', evaluated, flush=True)


if __name__ == '__main__':
    main()
