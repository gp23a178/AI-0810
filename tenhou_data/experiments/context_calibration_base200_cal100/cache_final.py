"""Prepare held-out features only, without any model fitting or predictions."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pifw_dataset_cache import cached_dataset
from pifw_tehai_yosoku import SCHEMA

if __name__ == '__main__':
    selected = json.loads((OUT/'selection.json').read_text())
    games = json.loads((OUT/'converted_games.json').read_text())
    ids = {g['game_id'] for g in selected['final_test_games']}
    directory = OUT/'converted'
    paths = [(directory/g['csv_file'], directory/g['meta_file'], g) for g in games if g['game_id'] in ids]
    x, y, e = cached_dataset(paths, ids, 'counts', SCHEMA, OUT/'final_feature_cache')
    print('Final-test feature preparation complete:', len(x)//4, 'positions', flush=True)
