"""Cache only inputs/labels of the previous development games; no model fitting."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OLD = ROOT/'tenhou_data/experiments/archive_holdout_100'
sys.path.insert(0, str(ROOT))
from pifw_dataset_cache import cached_dataset
from pifw_tehai_yosoku import SCHEMA

if __name__ == '__main__':
    games = json.loads((OLD/'converted_games.json').read_text())
    directory = OLD/'converted'
    paths = [(directory/g['csv_file'],directory/g['meta_file'],g) for g in games]
    x,y,e = cached_dataset(paths,{g['game_id'] for g in games},'counts',SCHEMA,OUT/'development_feature_cache')
    print('Development features prepared:',len(x)//4,'positions',flush=True)
