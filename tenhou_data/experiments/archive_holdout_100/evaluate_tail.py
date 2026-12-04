"""Evaluate a fixed game range concurrently; same evaluator and frozen config."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import compare as evaluation
from prepare import atomic_json, model_hashes, NAMES
from pifw_tehai_yosoku import HandPredictor, model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=75)
    parser.add_argument('--end', type=int, default=100)
    args = parser.parse_args()
    assert 0 <= args.start < args.end <= 100
    selection = json.loads((OUT/'selection.json').read_text())
    config = json.loads((OUT/'evaluation_config.json').read_text())
    assert config['evaluator_hash'] == hashlib.sha256((OUT/'compare.py').read_bytes()).hexdigest()
    assert model_hashes() == selection['frozen_model_hashes']
    games = json.loads((OUT/'converted_games.json').read_text())[args.start:args.end]
    assert len(games) == args.end - args.start
    evaluation.tf.config.threading.set_intra_op_parallelism_threads(2)
    evaluation.tf.config.threading.set_inter_op_parallelism_threads(2)
    predictors = dict(zip(['mse39', 'mse200', 'ce', 'cal'], [HandPredictor(model_path(n)) for n in NAMES]))
    directory = OUT/f'range_{args.start}_{args.end}_worker_results'
    directory.mkdir(exist_ok=True)
    for i, game in enumerate(games):
        target = OUT/'per_game'/f"{game['game_id']}.json"
        if target.exists():
            print('Already completed by primary:', game['game_id'], flush=True)
            continue
        own = directory/target.name
        if own.exists():
            result = json.loads(own.read_text())
            assert result['config_hash'] == config['hash']
        else:
            result = evaluation.run_game(game, predictors, config['hash'])
            atomic_json(own, result)
        print(f'Range {args.start}:{args.end} evaluated {i+1}/{len(games)}: {game["game_id"]}', flush=True)
    assert model_hashes() == selection['frozen_model_hashes']
    # Publish only completed records. Separate temporary paths prevent competing writes.
    for own in directory.glob('*.json'):
        target = OUT/'per_game'/own.name
        try:
            os.link(own, target)
        except FileExistsError:
            existing = json.loads(target.read_text())
            assert existing['config_hash'] == config['hash']
    print('Tail records published; model artifacts unchanged', flush=True)


if __name__ == '__main__':
    main()
