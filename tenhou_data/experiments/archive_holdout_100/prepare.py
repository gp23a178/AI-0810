"""Freeze an archive holdout before inference; never train or modify model artifacts."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from paifu_csv_henkan import cached_zip, convert_jobs
from pifw_moderu_seisei import high_dan_games
from pifw_tehai_yosoku import model_path

SEED = 20261203
NAMES = ['pifw_mse_achievement_day', 'pifw_mse_high_dan_200',
         'pifw_count_distribution_0to4_200',
         'pifw_count_distribution_calibrated_max_overlap_200']
GAME = re.compile(r'\d{10}gm-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{8}')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def model_hashes():
    result = {}
    for name in NAMES:
        directory = model_path(name)
        for path in sorted(directory.rglob('*')):
            if path.is_file() and (path.suffix == '.keras' or path.name == 'model.json'
                                   or 'saved_model' in path.parts):
                result[str(path.relative_to(ROOT))] = digest(path)
    return result


def game_strings(value):
    if isinstance(value, str):
        yield from GAME.findall(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from game_strings(k)
            yield from game_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from game_strings(v)


def atomic_json(path, value):
    temp = path.with_suffix('.partial.json')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def main():
    OUT.mkdir(exist_ok=True)
    selection_path = OUT / 'selection.json'
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        assert selection['frozen_model_hashes'] == model_hashes(), 'Model artifacts changed'
        print('Reusing frozen selection', flush=True)
    else:
        excluded = set()
        sources = {}
        # Previous model/experiment documents, not the full archive catalog.
        for directory in [ROOT / 'tenhou_data/models', ROOT / 'tenhou_data/experiments']:
            for path in sorted(directory.rglob('*.json')):
                if path.is_relative_to(OUT):
                    continue
                ids = set(game_strings(json.loads(path.read_text())))
                if ids:
                    excluded.update(ids)
                    sources[str(path.relative_to(ROOT))] = len(ids)
        for path in (ROOT / 'tenhou_data').rglob('*.csv'):
            if path.is_relative_to(OUT):
                continue
            if match := GAME.match(path.name):
                excluded.add(match.group())
        with (ROOT / 'tenhou_data/converted/after/selected_players.csv').open(encoding='utf-8-sig', newline='') as f:
            players = list(csv.DictReader(f))
        games = high_dan_games(ROOT / 'tenhou_data/converted/after', players, excluded,
                               100, SEED, per_player_limit=4)
        assert len({g['game_id'] for g in games}) == 100
        assert not {g['game_id'] for g in games} & excluded
        payloads = set()
        for game in games:
            archive = cached_zip(game['source_zip'])
            info = archive.getinfo(game['member'])
            game['archive_crc32'] = info.CRC
            game['archive_uncompressed_bytes'] = info.file_size
            game['payload_sha256'] = hashlib.sha256(archive.read(game['member'])).hexdigest()
            assert game['payload_sha256'] not in payloads
            payloads.add(game['payload_sha256'])
        selection = dict(selection_seed=SEED, games=games, excluded_game_ids=sorted(excluded),
                         exclusion_sources=sources, frozen_model_hashes=model_hashes(),
                         evaluation_only=True, count=100, cases_per_game=128,
                         rules='pre-achievement; source player rank 18/19 balanced 50/50; all seats rank>=16; source player cap4',
                         player_disjoint=False, outcomes_used_for_selection=False,
                         display_threshold=.35, presence_threshold=.5)
        atomic_json(selection_path, selection)
        print(f'Selection frozen: {len(games)} games; excluded {len(excluded)} previously referenced game IDs', flush=True)
    directory = OUT / 'converted'
    (directory / 'games').mkdir(parents=True, exist_ok=True)
    results = []
    for result, error in convert_jobs(((g, str(directory), True) for g in selection['games']), 2):
        if error:
            raise RuntimeError(error)  # No outcome-dependent replacement of a selected game.
        results.append(result)
        print(f'Converted {len(results)}/100: {result["game_id"]} ({result["training_rows"]} positions)', flush=True)
    results.sort(key=lambda g: g['game_id'])
    assert {g['game_id'] for g in results} == {g['game_id'] for g in selection['games']}
    atomic_json(OUT / 'converted_games.json', results)
    assert model_hashes() == selection['frozen_model_hashes']
    print('Preparation complete; all model artifacts unchanged', flush=True)


if __name__ == '__main__':
    main()
