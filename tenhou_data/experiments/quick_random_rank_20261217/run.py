"""Matched A/C retraining on a fresh random 80/20 match split."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import sys
import time
from datetime import datetime
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
OLD = OUT.parent / 'history_joint2000'
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(ROOT))
from common import read, save, sha, fsync, baseline_hashes
SEED = 2026121701
SEEDS = (2026121701, 2026121702, 2026121703)
POINTS = 32


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def status(stage, **kw):
    obj = dict(stage=stage, time=datetime.now().astimezone().isoformat(), **kw)
    save(OUT / 'status.json', obj)
    print(stage, kw, flush=True)


def remaining():
    return read(OUT / 'execution.json')['deadline_timestamp'] - time.time()


def extract_one(role, game):
    from data import extract
    folder = OUT / 'data' / role
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (game['game_id'] + '.npz')
    meta_path = path.with_suffix('.json')
    if path.exists() and meta_path.exists():
        meta = read(meta_path)
        assert sha(path) == meta['npz_sha256'] and meta['xml_sha256'] == game['xml_sha256']
        return meta
    if role == 'test':
        assert (OUT / 'frozen_models.json').exists(), 'Test labels locked until weights frozen'
    start = time.monotonic()
    arrays, meta = extract(game, POINTS, False)
    assert len(arrays['x']) > 0, 'No legal observer decisions'
    assert arrays['x'].shape[1] == 390
    assert np.array_equal(arrays['y'].sum(-1), arrays['extra'][:, :3])
    assert np.all(arrays['y'].sum(1) <= arrays['x'][:, -35:-1])
    # Labels unrelated to hand estimation are not persisted in this experiment.
    arrays = {k: arrays[k] for k in ('x', 'extra', 'events', 'y', 'state_index')}
    with path.open('wb') as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    meta.update(npz_sha256=sha(path), seconds=time.monotonic()-start)
    save(meta_path, meta)
    return meta


def prepare_role(role, games):
    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {pool.submit(extract_one, role, game): game for game in games}
        for n, f in enumerate(concurrent.futures.as_completed(jobs), 1):
            g = jobs[f]
            try:
                results[g['game_id']] = f.result()
            except Exception as exc:
                save(OUT / 'extraction_error.json', dict(role=role, game=g, error=repr(exc)))
                raise
            if n % 20 == 0 or n == len(games):
                status('extracted', role=role, games=n, total=len(games), remaining_seconds=round(remaining()))
    index = [results[g['game_id']] for g in games]
    save(OUT / 'data' / role / 'complete.json', dict(games=index, positions=sum(g['positions'] for g in index)))
    return index


def load_role(role, games):
    names = ('x', 'extra', 'events', 'y', 'state_index')
    arrays = {k: [] for k in names}
    group = []
    for gi, g in enumerate(games):
        path = OUT / 'data' / role / (g['game_id'] + '.npz')
        assert sha(path) == read(path.with_suffix('.json'))['npz_sha256']
        with np.load(path) as d:
            for k in names:
                arrays[k].append(d[k])
            group.extend([gi] * len(d['x']))
    result = {k: np.concatenate(v) for k, v in arrays.items()}
    result['game'] = np.asarray(group)
    return result


def probabilities(data):
    import tensorflow as tf
    from evaluate import public_forward, temperature
    tick = time.perf_counter()
    body = tf.saved_model.load(str(OLD / 'models/history_joint/saved_model'))
    values = []
    for start in range(0, len(data['x']), 128):
        s = slice(start, start+128)
        values.append(public_forward(body, 'history_joint', data['x'][s].astype(np.float32), data['extra'][s], data['events'][s])['p'])
        if start % 2048 == 0:
            status('base_inference', positions=start, total=len(data['x']), remaining_seconds=round(remaining()))
    temp = read(OLD / 'probability_calibration.json')['history_joint']['count_temperature']
    data['base'] = temperature(np.concatenate(values), temp)
    return time.perf_counter()-tick


def features(data):
    visible = load_module('random_rank_visible', OUT.parent / 'quick_visible_ablation100/run.py')
    return visible.features(data)


def train_all(data):
    import tensorflow as tf
    heads = load_module('random_rank_head', OUT.parent / 'quick_river_neighborhood100/head.py')
    f = features(data)
    y = data['y']
    fit_records = {}
    epochs = read(OUT / 'protocol.json')['epochs']
    for seed in SEEDS:
        initial_hashes = []
        for config in ('A', 'C'):
            assert remaining() > 500, 'Insufficient time reserved for final evaluation'
            directory = OUT / 'models' / config / str(seed)
            directory.mkdir(parents=True, exist_ok=True)
            model = heads.make_model(config, seed)
            sample = {k: tf.constant(v[:8]) for k, v in f.items()}
            initial_p = tf.exp(model(sample)).numpy()
            assert np.allclose(initial_p, f['base'][:8], atol=3e-6)
            initial_hash = hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest()
            initial_hashes.append(initial_hash)
            assert model.count_params() == 4677
            opt = tf.keras.optimizers.AdamW(.0005, weight_decay=.0001)
            opt.build(model.trainable_variables)

            @tf.function(reduce_retracing=True)
            def step(batch, labels):
                with tf.GradientTape() as tape:
                    logp = model(batch)
                    ce = -tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(labels, tf.int32), 5)*logp, -1))
                    kl = tf.reduce_mean(tf.reduce_sum(batch['base']*(tf.math.log(tf.maximum(batch['base'], 1e-30))-logp), -1))
                    loss = ce+.05*kl
                grads = tape.gradient(loss, model.trainable_variables)
                grads, _ = tf.clip_by_global_norm(grads, 1.)
                opt.apply_gradients(zip(grads, model.trainable_variables))
                return loss

            tick = time.monotonic()
            history = []
            for epoch in range(epochs):
                order = np.random.default_rng(seed+epoch).permutation(len(y))
                losses = []
                for offset in range(0, len(y), 128):
                    ix = order[offset:offset+128]
                    loss = float(step({k: tf.constant(v[ix]) for k, v in f.items()}, tf.constant(y[ix])).numpy())
                    assert math.isfinite(loss)
                    losses.append(loss)
                history.append(dict(epoch=epoch+1, train_loss=float(np.mean(losses))))
                if (epoch+1) % 5 == 0:
                    status('training', config=config, seed=seed, epoch=epoch+1, loss=history[-1]['train_loss'])
                if remaining() < 500:
                    raise RuntimeError('Time reserve reached; no unequal incomplete comparison will be reported')
            model.save_weights(directory / 'final.weights.h5')
            module = tf.Module()
            module.export_variables = [v.value for v in model.variables]

            @tf.function(input_signature=[tf.TensorSpec([None,3,34,140], tf.float32, name='public_features'), tf.TensorSpec([None,3,34,5], tf.float32, name='public_log_prior'), tf.TensorSpec([None,3,34,5], tf.float32, name='frozen_probabilities')])
            def infer(t, prior, base):
                return dict(count_probabilities=tf.exp(model(dict(t=t, prior=prior, base=base))))

            tf.saved_model.save(module, str(directory / 'saved_model'), signatures={'serving_default': infer.get_concrete_function()})
            fn = tf.saved_model.load(str(directory / 'saved_model')).signatures['serving_default']
            exported = fn(public_features=sample['t'], public_log_prior=sample['prior'], frozen_probabilities=sample['base'])['count_probabilities'].numpy()
            assert np.allclose(exported, tf.exp(model(sample)).numpy(), atol=1e-6)
            info = dict(config=config, seed=seed, parameters=4677, active_features=int(heads.feature_mask(config).sum()), epochs=epochs, training_games=400, positions=len(y), initial_weights_sha256=initial_hash, training_seconds=time.monotonic()-tick, history=history, weights_sha256=sha(directory/'final.weights.h5'), export_parity=True, selection='fixed final epoch; no test or development selection')
            save(directory / 'complete.json', info)
            fit_records[f'{config}_{seed}'] = info
            status('trained', config=config, seed=seed, seconds=round(info['training_seconds'], 2))
        assert initial_hashes[0] == initial_hashes[1], 'A/C initial weights differ'
    save(OUT / 'frozen_models.json', dict(fits=fit_records, test_labels_materialized=False, timestamp=datetime.now().astimezone().isoformat()))
    return fit_records


def pilot():
    split = read(OUT / 'datasets.json')
    if not (OUT / 'execution.json').exists():
        start = datetime.fromisoformat('2026-12-17T09:47:19+09:00').timestamp()
        save(OUT / 'execution.json', dict(start_timestamp=start, deadline_timestamp=start+3600, report_reserve_seconds=300, baseline_hashes=baseline_hashes()))
    results = []
    for game in split['train'][:2]:
        results.append(extract_one('train', game))
    times = [r['seconds'] for r in results]
    save(OUT / 'pilot.json', dict(extraction_seconds=times, positions=[r['positions'] for r in results], approximate_500_game_seconds_3_workers=float(np.mean(times)*500/3)))
    status('pilot_complete', seconds=times, positions=[r['positions'] for r in results])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['pilot', 'train', 'test'])
    args = parser.parse_args()
    if args.stage == 'pilot':
        pilot()
    elif args.stage == 'train':
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        split = read(OUT / 'datasets.json')
        prepare_role('train', split['train'])
        data = load_role('train', split['train'])
        seconds = probabilities(data)
        with (OUT / 'train_base.npz').open('wb') as f:
            np.savez_compressed(f, p=data['base'])
            f.flush(); os.fsync(f.fileno())
        save(OUT / 'training_input_timing.json', dict(base_inference_seconds=seconds))
        train_all(data)
    else:
        raise RuntimeError('Evaluation implementation is added before training completes')
