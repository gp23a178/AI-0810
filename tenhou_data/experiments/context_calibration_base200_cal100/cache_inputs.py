"""Create disk-backed calibration inputs from the frozen base and public data."""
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
from prepare import atomic_json, model_hashes
from pifw_dataset_cache import cached_dataset, shuffled_cases, release_pages
from pifw_tehai_yosoku import model_path, SCHEMA, feature_names
from pifw_probability_calibration import weights_digest
from pifw_context_calibration import PublicContextSignals
from pifw_maintenance_records import require_free_space


def main():
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    selection = json.loads((OUT/'selection.json').read_text())
    assert model_hashes() == selection['frozen_parent_model_hashes']
    games = json.loads((OUT/'converted_games.json').read_text())
    ids = {g['game_id'] for g in selection['calibration_games']}
    directory = OUT/'converted'
    paths = [(directory/g['csv_file'], directory/g['meta_file'], g) for g in games if g['game_id'] in ids]
    cache = OUT/'calibration_cache'
    x, y, events = cached_dataset(paths, ids, 'counts', SCHEMA, cache)
    x, y = shuffled_cases(x, y, np.random.default_rng(42).permutation(len(x)), cache)
    x, y = x.reshape(-1, 390), y.reshape(-1, 34)
    base = tf.keras.models.load_model(model_path('pifw_count_distribution_0to4_200')/'tehai_yosoku.keras', compile=False)
    stamp = dict(rows=len(x), base_hash=weights_digest(base),
        dataset_hash=hashlib.sha256((cache/'shuffle_complete.json').read_bytes()).hexdigest(),
        context_code_hash=hashlib.sha256((ROOT/'pifw_context_calibration.py').read_bytes()).hexdigest())
    complete = OUT/'fixed_inputs_complete.json'
    if complete.exists():
        assert json.loads(complete.read_text()) == stamp
        print('Fixed calibration inputs already complete', flush=True)
        return
    require_free_space(OUT,len(x)*34*(5+12)*4)
    p = np.lib.format.open_memmap(OUT/'fixed_probabilities.npy', mode='w+', dtype=np.float32, shape=(len(x), 34, 5))
    f = np.lib.format.open_memmap(OUT/'fixed_signals.npy', mode='w+', dtype=np.float32, shape=(len(x), 34, 12))
    signals = PublicContextSignals(feature_names('counts'))
    for start in range(0, len(x), 2048):
        batch = np.array(x[start:start+2048], dtype=np.float32)
        p[start:start+len(batch)] = base(batch, training=False).numpy()
        f[start:start+len(batch)] = signals(batch).numpy()[:, :, :12]
        if start % (2048*64) == 0:
            p.flush(); f.flush(); release_pages(p, f, x, y)
            print(f'Cached frozen inputs {min(start+len(batch),len(x))}/{len(x)}', flush=True)
    p.flush(); f.flush(); release_pages(p, f, x, y)
    atomic_json(complete, stamp)
    assert model_hashes() == selection['frozen_parent_model_hashes']
    print('All calibration inputs complete:', len(x), flush=True)


if __name__ == '__main__':
    main()
