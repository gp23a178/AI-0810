"""Stream untouched archive games through frozen models; paired evaluation only."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import tensorflow as tf
from prepare import atomic_json, model_hashes, NAMES
from pifw_moderu_seisei import load_dataset
from pifw_tehai_yosoku import HandPredictor, model_path, assign_hands, feature_names
from pifw_overlap_allocation import allocate_max_expected_overlap, model_expected_overlap

POLICIES = {
    'deployed_mse39': ('mse39', 'squared'),
    'mse200': ('mse200', 'squared'),
    'ce_mean_corrected': ('ce_corrected', 'squared'),
    'ce_raw_squared': ('ce_raw', 'squared'),
    'ce_raw_overlap': ('ce_raw', 'overlap'),
    'cal_squared': ('calibrated', 'squared'),
    'cal_overlap': ('calibrated', 'overlap'),
}
SLICES = ['all', 'river_0_5', 'river_6_11', 'river_12_plus', 'closed', 'open', 'riichi', 'not_riichi']


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def point_stats(values, truth):
    values = np.asarray(values, dtype=np.float64)
    truth = np.asarray(truth)
    error = values - truth
    positive, actual = values >= .5, truth > 0
    return dict(n=truth.size, absolute=float(np.abs(error).sum()), squared=float((error * error).sum()),
                tp=int((positive & actual).sum()), fp=int((positive & ~actual).sum()),
                fn=int((~positive & actual).sum()), predicted_total=float(values.sum()),
                actual_total=int(truth.sum()), targets=int(truth.size // 34))


def probability_stats(p, truth):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 5)
    truth = np.asarray(truth, dtype=int).ravel()
    chosen = p[np.arange(len(p)), truth]
    losses = -np.log(np.maximum(chosen, 1e-30))
    matrix = np.bincount(truth * 5 + p.argmax(-1), minlength=25).reshape(5, 5)
    tails = np.flip(np.cumsum(np.flip(p[:, 1:], -1), -1), -1)
    bins = np.zeros((4, 20, 3), dtype=np.float64)
    for k in range(4):
        b = np.minimum((tails[:, k] * 20).astype(int), 19)
        bins[k, :, 0] = np.bincount(b, minlength=20)
        bins[k, :, 1] = np.bincount(b, weights=tails[:, k], minlength=20)
        bins[k, :, 2] = np.bincount(b, weights=truth >= k + 1, minlength=20)
    return dict(n=len(p), nll_sum=float(losses.sum()),
                brier_sum=float((np.sum(p * p, -1) - 2 * chosen + 1).sum()),
                matrix=matrix, predicted_mass=p.sum(0),
                actual_counts=np.bincount(truth, minlength=5),
                class_nll_sum=np.bincount(truth, weights=losses, minlength=5), tail_bins=bins)


def allocation_stat():
    return dict(targets=0, matched=0, hits=0, shown=0, actual_tiles=0, matrix=np.zeros((5, 5), dtype=np.int64))


def add_allocation(stat, hands, truth, mean, mask):
    h, t, m = hands[mask], truth[mask], mean[mask]
    stat['targets'] += len(t)
    stat['matched'] += int(np.minimum(h, t).sum())
    shown = np.where(m >= .35, h, 0)
    stat['hits'] += int(np.minimum(shown, t).sum())
    stat['shown'] += int(shown.sum())
    stat['actual_tiles'] += int(t.sum())
    stat['matrix'] += np.bincount((t.astype(int) * 5 + h).ravel(), minlength=25).reshape(5, 5)


def slice_masks(x):
    flat = x.reshape(-1, 390)
    names = feature_names('counts')
    seat = flat[:, names.index('target_relative_1'):names.index('target_relative_1') + 3].argmax(1) + 1
    rivers = np.array([flat[i, names.index(f'seat{s}_river_1'):names.index(f'seat{s}_river_1') + 34].sum()
                       for i, s in enumerate(seat)])
    melds = np.array([flat[i, names.index(f'seat{s}_meld_count')] for i, s in enumerate(seat)])
    riichi = np.array([flat[i, names.index(f'seat{s}_riichi')] for i, s in enumerate(seat)])
    return {k: v.reshape(x.shape[:2]) for k, v in dict(
        all=np.ones(len(flat), dtype=bool), river_0_5=rivers <= 5,
        river_6_11=(rivers >= 6) & (rivers <= 11), river_12_plus=rivers >= 12,
        closed=melds == 0, open=melds > 0, riichi=riichi > 0, not_riichi=riichi == 0).items()}


def run_game(game, predictors, config_hash):
    directory = OUT / 'converted'
    gid = game['game_id']
    paths = [(directory / game['csv_file'], directory / game['meta_file'], game)]
    x, y, events = load_dataset(paths, {gid}, 'counts')
    assert len(x) == int(game['training_rows']) * 4
    flat = x.reshape(-1, 390)
    forecast_lists = {k: [] for k in ['mse39', 'mse200', 'ce_raw', 'ce_corrected', 'calibrated']}
    p_raw, p_cal = [], []
    for start in range(0, len(flat), 512):
        batch = flat[start:start + 512].astype(np.float32)
        raw = predictors['ce'].serving(features=batch)
        cal = predictors['cal'].serving(features=batch)
        forecast_lists['ce_raw'].append(raw['expected_counts'].numpy())
        forecast_lists['calibrated'].append(cal['expected_counts'].numpy())
        p_raw.append(raw['count_probabilities'].numpy())
        p_cal.append(cal['count_probabilities'].numpy())
        forecast_lists['ce_corrected'].append(predictors['ce'].predict_features(batch))
        forecast_lists['mse39'].append(predictors['mse39'].predict_features(batch))
        forecast_lists['mse200'].append(predictors['mse200'].predict_features(batch))
    forecasts = {k: np.concatenate(v).reshape(y.shape) for k, v in forecast_lists.items()}
    remaining = x[:, 0, -35:-1].astype(np.float64)
    forecasts['public_pool_prior'] = x[:, :, -1:,].astype(np.float64) * remaining[:, None, :] / remaining.sum(-1)[:, None, None]
    raw_p = np.concatenate(p_raw).reshape((*y.shape, 5))
    cal_p = np.concatenate(p_cal).reshape((*y.shape, 5))
    for p in [raw_p, cal_p]:
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
        assert np.all(np.isfinite(p)) and np.all(p >= 0)
    assert np.all(cal_p[raw_p == 0] == 0)
    for values in forecasts.values():
        assert np.isfinite(values).all() and np.all(values >= 0)
        assert np.all(values <= remaining[:, None, :] + 1e-6)
    masks = slice_masks(x)
    point = {name: {s: point_stats(values[masks[s]], y[masks[s]]) for s in SLICES}
             for name, values in forecasts.items()}
    native = {name: probability_stats(p, y) for name, p in [('raw', raw_p), ('calibrated', cal_p)]}
    indices = sorted(random.Random(f'4242:{gid}').sample(range(len(x)), 128))
    allocated = {name: {s: allocation_stat() for s in SLICES} for name in POLICIES}
    checks = 0
    for j, index in enumerate(indices):
        r = x[index, 0, -35:-1].astype(int).tolist()
        sizes = x[index, :, -1].astype(int).tolist()
        hands = {}
        for name, (forecast, policy) in POLICIES.items():
            if policy == 'overlap':
                p = cal_p[index] if forecast == 'calibrated' else raw_p[index]
                h, _ = allocate_max_expected_overlap(p, r, sizes)
            else:
                h, _ = assign_hands(forecasts[forecast][index], r, sizes, 'joint')
            assert np.array_equal(h.sum(1), sizes) and np.all(h >= 0) and np.all(h <= 4)
            assert np.all(h.sum(0) <= r)
            hands[name] = h
            for s in SLICES:
                add_allocation(allocated[name][s], h, y[index], forecasts[forecast][index], masks[s][index])
        for prefix, p in [('ce_raw', raw_p[index]), ('cal', cal_p[index])]:
            assert model_expected_overlap(hands[prefix + '_overlap'], p) + 1e-7 >= model_expected_overlap(hands[prefix + '_squared'], p)
            checks += 1
        if j == 0:
            np.testing.assert_array_equal(predictors['cal'].allocate_features(x[index])[0], hands['cal_overlap'])
    return jsonable(dict(game_id=gid, config_hash=config_hash, positions=len(x) // 4,
                         observer_cases=len(x), evaluation_case_indices=indices,
                         events=np.bincount(events, minlength=8), point=point, native=native,
                         allocated=allocated, utility_checks=checks))


def main():
    selection = json.loads((OUT / 'selection.json').read_text())
    games = json.loads((OUT / 'converted_games.json').read_text())
    assert len(games) == len({g['game_id'] for g in games}) == 100
    assert not {g['game_id'] for g in games} & set(selection['excluded_game_ids'])
    assert model_hashes() == selection['frozen_model_hashes']
    config = dict(selection_hash=hashlib.sha256((OUT / 'selection.json').read_bytes()).hexdigest(),
                  evaluator_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cases_per_game=128, case_seed=4242, policies=POLICIES, thresholds=[.35, .5])
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config['hash'] = config_hash
    config_path = OUT / 'evaluation_config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == jsonable(config), 'Evaluation configuration changed'
    else:
        atomic_json(config_path, jsonable(config))
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    predictors = dict(zip(['mse39', 'mse200', 'ce', 'cal'], [HandPredictor(model_path(n)) for n in NAMES]))
    reference = predictors['ce'].manifest
    for p in predictors.values():
        assert p.manifest['feature_names'] == reference['feature_names']
        assert p.manifest['feature_profile'] == 'counts'
        assert p.manifest['observation_schema'] == reference['observation_schema']
        assert not {g['game_id'] for g in games} & set(p.manifest['train_game_ids'] + p.manifest['test_game_ids'])
    records = OUT / 'per_game'
    records.mkdir(exist_ok=True)
    results = []
    for i, game in enumerate(games):
        path = records / (game['game_id'] + '.json')
        if path.exists():
            result = json.loads(path.read_text())
            assert result['game_id'] == game['game_id'] and result['config_hash'] == config_hash
            assert result['positions'] == int(game['training_rows'])
        else:
            result = run_game(game, predictors, config_hash)
            atomic_json(path, result)
        results.append(result)
        baseline = result['allocated']['ce_raw_overlap']['all']
        new = result['allocated']['cal_overlap']['all']
        print(f"Evaluated {i+1}/100 {game['game_id']}: raw={baseline['matched']/baseline['targets']:.6f}, calibrated={new['matched']/new['targets']:.6f}", flush=True)
    assert model_hashes() == selection['frozen_model_hashes']
    atomic_json(OUT / 'completed.json', dict(config_hash=config_hash, games=100,
                positions=sum(g['positions'] for g in results), allocation_cases=12800,
                model_artifacts_unchanged=True, evaluation_only=True))
    print('All 100 games complete; frozen model hashes unchanged', flush=True)


if __name__ == '__main__':
    main()
