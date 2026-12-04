"""Paired final/development evaluation; never fit or select a model here."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OLD = ROOT/'tenhou_data/experiments/archive_holdout_100'
sys.path.insert(0, str(ROOT))
import numpy as np
import tensorflow as tf
from prepare import atomic_json, model_hashes, CONTEXT_NAME, CONTROL_NAME
from pifw_tehai_yosoku import HandPredictor, model_path, discard_pattern_features, assign_hands
from pifw_moderu_seisei import load_dataset
from pifw_dataset_cache import preprocessing_hash
from pifw_overlap_allocation import allocate_max_expected_overlap, model_expected_overlap

spec = importlib.util.spec_from_file_location('archive_metrics', OLD/'compare.py')
metrics = importlib.util.module_from_spec(spec); spec.loader.exec_module(metrics)
POLICIES = dict(mse39=('mse39', 'squared'), mse200=('mse200', 'squared'),
    ce_mean_corrected=('ce_corrected', 'squared'), raw_overlap=('raw', 'overlap'),
    previous_cal_overlap=('previous', 'overlap'), six_independent_overlap=('six', 'overlap'),
    context_overlap=('context', 'overlap'), context_squared=('context', 'squared'))
MODEL_NAMES = dict(mse39='pifw_mse_achievement_day', mse200='pifw_mse_high_dan_200',
    raw='pifw_count_distribution_0to4_200', previous='pifw_count_distribution_calibrated_max_overlap_200',
    six=CONTROL_NAME, context=CONTEXT_NAME)


def new_model_hashes():
    result = {}
    for name in [CONTEXT_NAME, CONTROL_NAME]:
        for path in sorted(model_path(name).rglob('*')):
            if path.is_file() and (path.name == 'model.json' or path.suffix == '.keras' or 'saved_model' in path.parts):
                result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def load_game(game, role):
    directory = OUT/'converted' if role == 'final' else OLD/'converted'
    cache_directory = OUT/('final_feature_cache' if role=='final' else 'development_feature_cache')
    if (cache_directory/'dataset_complete.json').exists():
        cache = json.loads((cache_directory/'dataset_complete.json').read_text())
        assert cache['source_hash'] == preprocessing_hash()
        pattern = game['game_id']+'-*.npz'
        paths = sorted(cache_directory.glob(pattern))
        assert len(paths) == 1
        with np.load(paths[0]) as cached:
            x, y, events = cached['x'], cached['y'], cached['e']
    else:
        paths = [(directory/game['csv_file'], directory/game['meta_file'], game)]
        x, y, events = load_dataset(paths, {game['game_id']}, 'counts')
    assert len(x) == int(game['training_rows'])*4
    return x, y, events


def run_game(game, role, predictors, config_hash):
    x, y, events = load_game(game, role)
    gid = game['game_id']
    flat = x.reshape(-1, 390)
    cached_directory = OLD if role == 'development' else OUT/'baseline_final'
    use_baseline_cache = role == 'development' or (cached_directory/'per_game'/f'{gid}.json').exists()
    if use_baseline_cache:
        old = json.loads((cached_directory/'per_game'/f'{gid}.json').read_text())
        cached_config = cached_directory/('evaluation_config.json' if role=='development' else 'config.json')
        assert old['config_hash'] == json.loads(cached_config.read_text())['hash']
        assert old['positions'] == len(x)//4
        forecasts = {key: [] for key in ['six', 'context']}
        distributions = {key: [] for key in ['six', 'context']}
    else:
        forecasts = {key: [] for key in ['mse39', 'mse200', 'ce_corrected', 'raw', 'previous', 'six', 'context']}
        distributions = {key: [] for key in ['raw', 'previous', 'six', 'context']}
    for start in range(0, len(flat), 512):
        batch = flat[start:start+512].astype(np.float32)
        for name in distributions:
            output = predictors[name].serving(features=batch)
            forecasts[name].append(output['expected_counts'].numpy())
            distributions[name].append(output['count_probabilities'].numpy())
        if not use_baseline_cache:
            for name in ['mse39', 'mse200']:
                forecasts[name].append(predictors[name].predict_features(batch))
            raw_mean = forecasts['raw'][-1]
            signal = discard_pattern_features(batch, predictors['raw'].manifest['feature_names'])
            corrected = np.clip(raw_mean+signal@predictors['raw'].discard_pattern['coefficients'], 0, batch[:, -35:-1]).astype(np.float32)
            forecasts['ce_corrected'].append(corrected)
    forecasts = {k: np.concatenate(v).reshape(y.shape) for k, v in forecasts.items()}
    distributions = {k: np.concatenate(v).reshape((*y.shape, 5)) for k, v in distributions.items()}
    remaining = x[:, 0, -35:-1]
    for name, p in distributions.items():
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
        np.testing.assert_allclose(p@np.arange(5), forecasts[name], atol=1e-6, rtol=1e-5)
    for mu in forecasts.values():
        assert np.isfinite(mu).all() and np.all(mu >= 0) and np.all(mu <= remaining[:, None, :]+1e-6)
    masks = metrics.slice_masks(x)
    point = {name: {s: metrics.point_stats(v[masks[s]], y[masks[s]]) for s in metrics.SLICES} for name, v in forecasts.items()}
    native = {name: metrics.probability_stats(p, y) for name, p in distributions.items()}
    indices = sorted(random.Random(f'4242:{gid}').sample(range(len(x)), 128))
    active = POLICIES if not use_baseline_cache else {k: v for k, v in POLICIES.items() if k in ['six_independent_overlap', 'context_overlap', 'context_squared']}
    allocated = {name: {s: metrics.allocation_stat() for s in metrics.SLICES} for name in active}
    for j, index in enumerate(indices):
        r = remaining[index].astype(int).tolist(); sizes = x[index, :, -1].astype(int).tolist()
        hands = {}
        for name, (forecast, policy) in active.items():
            if policy == 'overlap': h, _ = allocate_max_expected_overlap(distributions[forecast][index], r, sizes)
            else: h, _ = assign_hands(forecasts[forecast][index], r, sizes, 'joint')
            assert np.array_equal(h.sum(1), sizes) and np.all(h.sum(0) <= r) and np.all(h >= 0) and np.all(h <= 4)
            hands[name] = h
            for s in metrics.SLICES:
                metrics.add_allocation(allocated[name][s], h, y[index], forecasts[forecast][index], masks[s][index])
        p = distributions['context'][index]
        assert model_expected_overlap(hands['context_overlap'], p)+1e-7 >= model_expected_overlap(hands['context_squared'], p)
        if j == 0:
            np.testing.assert_array_equal(predictors['context'].allocate_features(x[index])[0], hands['context_overlap'])
            np.testing.assert_array_equal(predictors['six'].allocate_features(x[index])[0], hands['six_independent_overlap'])
            if not use_baseline_cache:
                np.testing.assert_allclose(predictors['raw'].predict_features(flat[:128]), forecasts['ce_corrected'].reshape(-1, 34)[:128], atol=1e-6)
    if use_baseline_cache:
        assert indices == old['evaluation_case_indices']
        np.testing.assert_array_equal(np.bincount(y[indices].ravel(), minlength=5),
            np.asarray(old['allocated']['cal_overlap']['all']['matrix']).sum(1))
        np.testing.assert_array_equal(np.bincount(y.ravel(), minlength=5), old['native']['raw']['actual_counts'])
        for name, old_name in [('mse39', 'mse39'), ('mse200', 'mse200'), ('raw', 'ce_raw'),
                               ('previous', 'calibrated'), ('ce_corrected', 'ce_corrected')]:
            point[name] = old['point'][old_name]
        for name, old_name in [('mse39', 'deployed_mse39'), ('mse200', 'mse200'),
            ('ce_mean_corrected', 'ce_mean_corrected'), ('raw_overlap', 'ce_raw_overlap'),
            ('previous_cal_overlap', 'cal_overlap')]:
            allocated[name] = old['allocated'][old_name]
        native.update(raw=old['native']['raw'], previous=old['native']['calibrated'])
    return metrics.jsonable(dict(game_id=gid, config_hash=config_hash, positions=len(x)//4,
        evaluation_case_indices=indices, point=point, native=native, allocated=allocated,
        utility_checks=128, role=role))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=['final', 'development'], default='final')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=100)
    args = parser.parse_args()
    assert 0 <= args.start < args.end <= 100
    selection = json.loads((OUT/'selection.json').read_text())
    assert (OUT/'training_completed.json').is_file()
    assert model_hashes() == selection['frozen_parent_model_hashes']
    models_hash = new_model_hashes()
    config = dict(role=args.role, model_hashes=models_hash,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        metric_helper_sha256=hashlib.sha256((OLD/'compare.py').read_bytes()).hexdigest(),
        preprocessing_sha256=preprocessing_hash(),
        selection_sha256=hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest(),
        cases_per_game=128, case_seed=4242, thresholds=[.35, .5], policies=POLICIES,
        baseline_cache_sha256=hashlib.sha256((OUT/'baseline_final/config.json' if args.role=='final' else OLD/'evaluation_config.json').read_bytes()).hexdigest())
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config['hash'] = config_hash
    directory = OUT/args.role; directory.mkdir(exist_ok=True)
    config_path = directory/'evaluation_config.json'
    # Each worker uses identical configuration; create before launching parallel ranges.
    if config_path.exists(): assert json.loads(config_path.read_text()) == metrics.jsonable(config)
    else: atomic_json(config_path, metrics.jsonable(config))
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if args.role == 'final':
        assert len(list((OUT/'baseline_final/per_game').glob('*.json'))) == 100
    active = {k: MODEL_NAMES[k] for k in ['six', 'context']}
    predictors = {k: HandPredictor(model_path(n)) for k, n in active.items()}
    if args.role == 'final': games = json.loads((OUT/'converted_games.json').read_text())
    else: games = json.loads((OLD/'converted_games.json').read_text())
    if args.role == 'final':
        ids = {g['game_id'] for g in selection['final_test_games']}
        games = [g for g in games if g['game_id'] in ids]
        for predictor in predictors.values():
            assert not ids & set(predictor.manifest['train_game_ids'])
    assert len(games) == 100
    records = directory/'per_game'; records.mkdir(exist_ok=True)
    for i in range(args.start, args.end):
        game = games[i]; path = records/f"{game['game_id']}.json"
        if path.exists():
            record = json.loads(path.read_text())
            assert record['config_hash'] == config_hash and record['positions'] == int(game['training_rows'])
        else:
            record = run_game(game, args.role, predictors, config_hash)
            atomic_json(path, record)
        print(f"{args.role} {i+1}/100 complete {game['game_id']}", flush=True)
    assert new_model_hashes() == models_hash and model_hashes() == selection['frozen_parent_model_hashes']
    print(f'{args.role} range {args.start}:{args.end} completed; models unchanged', flush=True)


if __name__ == '__main__':
    main()
