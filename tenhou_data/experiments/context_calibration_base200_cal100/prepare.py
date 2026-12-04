"""Freeze disjoint calibration and final-test games before model fitting."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('previous_archive_prepare', ROOT/'tenhou_data/experiments/archive_holdout_100/prepare.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
from paifu_csv_henkan import cached_zip, convert_jobs
from pifw_moderu_seisei import high_dan_games

def atomic_json(path, value):
    """Persist file contents and directory entry before acknowledging a saved result."""
    path = Path(path)
    temporary = path.with_suffix('.partial.json')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)

model_hashes = previous.model_hashes
NAMES = previous.NAMES
CONTEXT_NAME = 'pifw_count_distribution_context_calibrated_max_overlap_base200_cal100'
CONTROL_NAME = 'pifw_count_distribution_six_signal_calibrated_max_overlap_base200_cal100'


def main():
    OUT.mkdir(exist_ok=True)
    path = OUT/'selection.json'
    if path.exists():
        selection = json.loads(path.read_text())
        assert model_hashes() == selection['frozen_parent_model_hashes']
    else:
        excluded = set()
        for directory in [ROOT/'tenhou_data/models', ROOT/'tenhou_data/experiments']:
            for source in directory.rglob('*.json'):
                if not source.is_relative_to(OUT):
                    excluded.update(previous.game_strings(json.loads(source.read_text())))
        for source in (ROOT/'tenhou_data').rglob('*.csv'):
            if not source.is_relative_to(OUT) and (match := previous.GAME.match(source.name)):
                excluded.add(match.group())
        with (ROOT/'tenhou_data/converted/after/selected_players.csv').open(encoding='utf-8-sig', newline='') as f:
            players = list(csv.DictReader(f))
        calibration = high_dan_games(ROOT/'tenhou_data/converted/after', players, excluded,
                                     100, 2026120311, per_player_limit=4)
        calibration_ids = {g['game_id'] for g in calibration}
        final = high_dan_games(ROOT/'tenhou_data/converted/after', players, excluded | calibration_ids,
                               100, 2026120312, per_player_limit=4)
        final_ids = {g['game_id'] for g in final}
        assert len(calibration_ids) == len(final_ids) == 100
        assert not calibration_ids & final_ids and not (calibration_ids | final_ids) & excluded
        payloads = set()
        for role, games in [('calibration', calibration), ('final_test', final)]:
            for game in games:
                game['role'] = role
                game['payload_sha256'] = hashlib.sha256(cached_zip(game['source_zip']).read(game['member'])).hexdigest()
                assert game['payload_sha256'] not in payloads
                payloads.add(game['payload_sha256'])
        development = json.loads((ROOT/'tenhou_data/experiments/archive_holdout_100/selection.json').read_text())
        selection = dict(calibration_games=calibration, final_test_games=final,
            development_game_ids=[g['game_id'] for g in development['games']],
            excluded_game_ids=sorted(excluded), calibration_seed=2026120311, final_test_seed=2026120312,
            frozen_parent_model_hashes=model_hashes(), context_model_name=CONTEXT_NAME,
            control_model_name=CONTROL_NAME, calibration_epochs=12, calibration_learning_rate=.001,
            calibration_batch_size=128, calibration_seed_training=42, calibration_regularization=1e-5,
            final_test_cases_per_game=128, final_test_case_seed=4242,
            context_conditions=['riichi', 'meld_count_over4', 'concealed_size_over14',
                                'river_count_over24', 'remaining_pool_over136', 'river_at_least12'],
            signal_layout='6 original signals + 6 conditions + 36 signal-condition interactions',
            conditional_parameters=196, control_parameters=28,
            model_selection='fixed final epoch12; no early stopping or test-based choice',
            rules='source rank18/19 balanced50/50 in each split, all seats rank>=16, source cap4 per split',
            player_disjoint=False, gui_engine_changes=False)
        atomic_json(path, selection)
        print(f'Frozen selection: excluded {len(excluded)}, calibration100 and final-test100 disjoint', flush=True)
    directory = OUT/'converted'
    (directory/'games').mkdir(parents=True, exist_ok=True)
    games = selection['calibration_games'] + selection['final_test_games']
    results = []
    for result, error in convert_jobs(((g, str(directory), True) for g in games), 3):
        if error: raise RuntimeError(error)
        results.append(result)
        if len(results) % 10 == 0:
            print(f'Converted {len(results)}/200', flush=True)
    atomic_json(OUT/'converted_games.json', sorted(results, key=lambda g: g['game_id']))
    assert model_hashes() == selection['frozen_parent_model_hashes']
    print('Preparation completed', flush=True)


if __name__ == '__main__':
    main()
