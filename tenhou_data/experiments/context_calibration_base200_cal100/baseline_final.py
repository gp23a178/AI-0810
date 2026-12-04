"""Compute frozen baselines in parallel with fixed-epoch candidate fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import evaluate
from prepare import atomic_json, model_hashes

OUT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=100)
    args = parser.parse_args()
    selection = json.loads((OUT/'selection.json').read_text())
    assert model_hashes() == selection['frozen_parent_model_hashes']
    directory = OUT/'baseline_final'; directory.mkdir(exist_ok=True)
    config = dict(parent_hashes=selection['frozen_parent_model_hashes'],
        helper_sha256=hashlib.sha256((evaluate.OLD/'compare.py').read_bytes()).hexdigest(),
        feature_sha256=evaluate.preprocessing_hash(),
        selection_sha256=hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest(),
        fixed_epochs=True, no_candidate_selection_from_baselines=True)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config['hash'] = config_hash
    path = directory/'config.json'
    if path.exists(): assert json.loads(path.read_text()) == config
    else: atomic_json(path, config)
    evaluate.tf.config.threading.set_intra_op_parallelism_threads(2)
    evaluate.tf.config.threading.set_inter_op_parallelism_threads(2)
    predictors = {old: evaluate.HandPredictor(evaluate.model_path(evaluate.MODEL_NAMES[new]))
                  for old, new in [('mse39','mse39'),('mse200','mse200'),('ce','raw'),('cal','previous')]}
    # The unchanged previous evaluator reads the exact cached final-test public features.
    evaluate.metrics.load_dataset = lambda paths, ids, profile: evaluate.load_game(paths[0][2], 'final')
    games = [g for g in json.loads((OUT/'converted_games.json').read_text()) if g['role']=='final_test']
    assert len(games) == 100 and 0 <= args.start < args.end <= 100
    records = directory/'per_game'; records.mkdir(exist_ok=True)
    for i in range(args.start, args.end):
        game = games[i]; path = records/f"{game['game_id']}.json"
        if path.exists():
            result = json.loads(path.read_text()); assert result['config_hash'] == config_hash
        else:
            result = evaluate.metrics.run_game(game, predictors, config_hash)
            atomic_json(path, result)
        print(f'Frozen baseline {i+1}/100 completed', flush=True)
    assert model_hashes() == selection['frozen_parent_model_hashes']
    print('Baseline range complete; parent models unchanged', flush=True)


if __name__ == '__main__':
    main()
