"""Bounded streaming training, independent development selection and resume."""
import argparse
import gc
import math
import os
import time
from pathlib import Path

from common import ROOT, OUT, SEED, EVENTS, VARIANTS, NAMES, read, save, sha, fsync, code_hashes, require_baseline
import numpy as np
import tensorflow as tf
from data import EXTRA, color_maps
from models import ResearchModel, losses

tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get('PIFW_INTRA_THREADS', '4')))
tf.config.threading.set_inter_op_parallelism_threads(2)


def augment(inputs, truth, seed):
    ix, tile_ix = color_maps()
    batch = tf.shape(inputs['x'])[0]
    which = tf.random.stateless_uniform([batch], seed=seed, minval=0, maxval=6, dtype=tf.int32)
    features = tf.concat([inputs['x'], inputs['extra']], -1)
    features = tf.gather(features, tf.gather(tf.constant(ix), which), batch_dims=1)
    mapping = tf.gather(tf.constant(tile_ix), which)
    # Output tile index -> old index; inverse maps the old event tile to its new ID.
    inverse = tf.argsort(mapping, axis=-1)
    events = inputs['events']
    old = tf.cast(events[:, :, 2], tf.int32)
    new = tf.gather(inverse, tf.maximum(old-1, 0), batch_dims=1)+1
    new = tf.where(old > 0, new, 0)
    events = tf.concat([events[:, :, :2], tf.cast(new[:, :, None], events.dtype), events[:, :, 3:]], -1)
    transformed = dict(truth)
    for key in ('y', 'ron'):
        transformed[key] = tf.gather(truth[key], mapping, axis=2, batch_dims=1)
    for key in ('union', 'candidates'):
        transformed[key] = tf.gather(truth[key], mapping, axis=1, batch_dims=1)
    return {'x': features[:, :390], 'extra': features[:, 390:], 'events': events}, transformed


def dataset(role, batch_size, epoch=0, maximum_games=None, games_override=None):
    index = {'games': games_override} if games_override is not None else read(OUT/'data'/role/'complete.json')
    games = index['games'][:maximum_games] if maximum_games else list(index['games'])
    if role == 'train':
        np.random.default_rng(SEED+epoch).shuffle(games)
    def chunks():
        for game in games:
            with np.load(OUT/'data'/role/(game['game_id']+'.npz')) as d:
                yield ({'x': d['x'].astype(np.float32), 'extra': d['extra'], 'events': d['events']},
                       {k: d[k] for k in ('y', 'shanten', 'ron', 'union', 'candidates')})
    sig = ({'x': tf.TensorSpec([None, 390], tf.float32), 'extra': tf.TensorSpec([None, EXTRA], tf.float32),
            'events': tf.TensorSpec([None, EVENTS, 6], tf.uint8)},
           {'y': tf.TensorSpec([None, 3, 34], tf.uint8), 'shanten': tf.TensorSpec([None, 3], tf.uint8),
            'ron': tf.TensorSpec([None, 3, 34], tf.uint8), 'union': tf.TensorSpec([None, 34], tf.uint8),
            'candidates': tf.TensorSpec([None, 34], tf.uint8)})
    d = tf.data.Dataset.from_generator(chunks, output_signature=sig).unbatch()
    n = sum(g['positions'] for g in games)
    d = d.apply(tf.data.experimental.assert_cardinality(n))
    if role == 'train':
        d = d.shuffle(min(n, 8192), seed=SEED+epoch, reshuffle_each_iteration=False)
    # Crop padding, then group similar lengths. This changes only padding and
    # batch grouping, retaining all past events and every training example.
    d = d.map(lambda inputs, truth: ({**inputs, 'events': inputs['events'][:tf.maximum(1,
        tf.reduce_sum(tf.cast(inputs['events'][:, 1] != 0, tf.int32)))]}, truth), num_parallel_calls=1)
    if role == 'train':
        shapes = ({'x': [390], 'extra': [EXTRA], 'events': [None, 6]},
                  {'y': [3, 34], 'shanten': [3], 'ron': [3, 34], 'union': [34], 'candidates': [34]})
        d = d.bucket_by_sequence_length(lambda inputs, truth: tf.shape(inputs['events'])[0],
            bucket_boundaries=[32, 64, 96, 128, 160, 192, 224, 257],
            bucket_batch_sizes=[batch_size]*9, padded_shapes=shapes, pad_to_bucket_boundary=True)
    else:
        d = d.padded_batch(batch_size)
    if role == 'train':
        d = d.enumerate().map(lambda i, pair: augment(pair[0], pair[1],
            tf.stack([tf.cast(SEED+epoch, tf.int32), tf.cast(i, tf.int32)])), num_parallel_calls=1)
    options = tf.data.Options(); options.threading.private_threadpool_size = 1
    return d.prefetch(1).with_options(options), n


def build(variant, config):
    tf.keras.utils.set_random_seed(SEED)
    norm = read(OUT/('normalization500.json' if variant == 'counts_aux500' else 'normalization.json'))
    model = ResearchModel(variant, norm['mean'], norm['variance'], width=config['width'], blocks=config['blocks'])
    sample = next(iter(dataset('development', 2, maximum_games=1)[0]))
    model({**sample[0], 'teacher': sample[1]['y']}, training=False)
    return model


def functions(model, optimizer):
    input_spec = {'x': tf.TensorSpec([None, 390], tf.float32),
                  'extra': tf.TensorSpec([None, EXTRA], tf.float32),
                  'events': tf.TensorSpec([None, None, 6], tf.uint8)}
    truth_spec = {'y': tf.TensorSpec([None, 3, 34], tf.uint8), 'shanten': tf.TensorSpec([None, 3], tf.uint8),
                  'ron': tf.TensorSpec([None, 3, 34], tf.uint8), 'union': tf.TensorSpec([None, 34], tf.uint8),
                  'candidates': tf.TensorSpec([None, 34], tf.uint8)}
    @tf.function(input_signature=[input_spec, truth_spec])
    def train_step(inputs, truth):
        with tf.GradientTape() as tape:
            out = model({**inputs, 'teacher': truth['y']}, training=True)
            parts = losses(model, truth, out)
        variables = model.trainable_variables
        gradients = tape.gradient(parts['total'], variables)
        pairs = [(g, v) for g, v in zip(gradients, variables) if g is not None]
        values, _ = tf.clip_by_global_norm([g for g, _ in pairs], 1.)
        optimizer.apply_gradients(zip(values, [v for _, v in pairs]))
        return parts
    @tf.function(input_signature=[input_spec, truth_spec])
    def validate(inputs, truth):
        return losses(model, truth, model({**inputs, 'teacher': truth['y']}, training=False))
    return train_step, validate


def checkpoint_for(model, optimizer):
    def variables(values):
        return tf.train.Checkpoint(**{f'v{i:04}': v if isinstance(v, tf.Variable) else v.value
                                     for i, v in enumerate(values)})
    # Include Keras seed generators and optimizer slots explicitly, including
    # layers in lists. Restarts preserve stochastic layer state as well.
    return tf.train.Checkpoint(model_variables=variables(model.variables),
                               optimizer_variables=variables(optimizer.variables))


def export(model, directory):
    module = tf.Module()
    module.weights = tf.train.Checkpoint(**{f'v{i:04}': v if isinstance(v, tf.Variable) else v.value
                                           for i, v in enumerate(model.variables)})
    specs = [tf.TensorSpec([None, 390], tf.float32, 'features'),
             tf.TensorSpec([None, EXTRA], tf.float32, 'public_state'),
             tf.TensorSpec([None, None, 6], tf.uint8, 'events')]
    @tf.function(input_signature=specs)
    def predict(features, public_state, events):
        result = model({'x': features, 'extra': public_state, 'events': events}, training=False)
        return {'count_probabilities': result['probabilities'],
                'shanten_probabilities': tf.nn.softmax(result['shanten_logits'], -1),
                'ron_probabilities': tf.nn.sigmoid(result['ron_logits']),
                'union_ron_probability': tf.nn.sigmoid(result['union_logits'])}
    signatures = {'serving_default': predict.get_concrete_function()}
    if model.history:
        @tf.function(input_signature=specs+[tf.TensorSpec([], tf.int32, 'seed')])
        def sample128(features, public_state, events, seed):
            return {'hands': model.sample(features, public_state, events, tf.constant(128), seed)}
        signatures['sample128'] = sample128.get_concrete_function()
    tf.saved_model.save(module, str(directory/'saved_model'), signatures=signatures)
    for p in (directory/'saved_model').rglob('*'):
        if p.is_file(): fsync(p)


def metric_epoch(fn, data, progress=False):
    totals, n = {}, 0
    for step, (inputs, truth) in enumerate(data):
        result = fn(inputs, truth)
        batch = int(inputs['x'].shape[0])
        for name, value in result.items():
            value = float(value.numpy())
            if not math.isfinite(value):
                raise RuntimeError(f'Nonfinite training metric {name}: {value}')
            totals[name] = totals.get(name, 0.)+value*batch
        n += batch
        if progress and (step+1)%250 == 0:
            print('batch', step+1, 'examples', n, 'loss', round(totals['total']/n, 5), flush=True)
    return {name: value/n for name, value in totals.items()}


def benchmark():
    config = dict(width=64, blocks=2, batch_size=64)
    model = build('history_joint_aux', config)
    optimizer = tf.keras.optimizers.AdamW(3e-4, weight_decay=1e-4)
    optimizer.build(model.trainable_variables)
    train_step, _ = functions(model, optimizer)
    data, _ = dataset('development', config['batch_size'], maximum_games=2)
    inputs, truth = next(iter(data))
    repeat = (config['batch_size']+int(inputs['x'].shape[0])-1)//int(inputs['x'].shape[0])
    inputs = {k: tf.tile(v, [repeat]+[1]*(v.shape.rank-1))[:config['batch_size']] for k, v in inputs.items()}
    truth = {k: tf.tile(v, [repeat]+[1]*(v.shape.rank-1))[:config['batch_size']] for k, v in truth.items()}
    start = time.perf_counter(); train_step(inputs, truth)
    compile_seconds = time.perf_counter()-start
    start = time.perf_counter()
    for _ in range(20):
        result = train_step(inputs, truth)
    step_seconds = (time.perf_counter()-start)/20
    start = time.perf_counter()
    generated = model.sample(inputs['x'][:1], inputs['extra'][:1], inputs['events'][:1],
                             tf.constant(128), tf.constant(SEED)).numpy()
    first_sample_seconds = time.perf_counter()-start
    start = time.perf_counter()
    model.sample(inputs['x'][:1], inputs['extra'][:1], inputs['events'][:1], tf.constant(128), tf.constant(SEED+1)).numpy()
    sample_seconds = time.perf_counter()-start
    assert np.array_equal(generated.sum(-1), np.broadcast_to(inputs['extra'][:1, None, :3].numpy(), (1, 128, 3)))
    assert np.all(generated.sum(2) <= inputs['x'][:1, None, -35:-1].numpy())
    state = dict(config=config, parameters=model.count_params(), compile_seconds=compile_seconds,
                 seconds_per_batch=step_seconds, first_128_sample_seconds=first_sample_seconds,
                 seconds_per_128_joint_samples=sample_seconds, finite_loss={k: float(v.numpy()) for k, v in result.items()},
                 actual_batch=int(inputs['x'].shape[0]), event_length=int(inputs['events'].shape[1]),
                 intra_threads=tf.config.threading.get_intra_op_parallelism_threads(),
                 physical_sampling_constraints=True, tensorflow=tf.__version__)
    save(OUT/'benchmark.json', state)
    print(state, flush=True)


def fit(variant):
    import fcntl
    directory = OUT/'models'/variant; directory.mkdir(parents=True, exist_ok=True)
    with (directory/'training.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return fit_locked(variant)


def fit_locked(variant):
    require_baseline()
    protocol = read(OUT/'protocol.json')
    assert protocol['sources'] == code_hashes(), 'Research code differs from frozen protocol'
    config = protocol['training']
    directory = OUT/'models'/variant
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'complete.json').exists():
        print(variant, 'already complete'); return
    model = build(variant, config)
    optimizer = tf.keras.optimizers.AdamW(config['learning_rate'], weight_decay=1e-4)
    optimizer.build(model.trainable_variables)
    checkpoint = checkpoint_for(model, optimizer)
    manager = tf.train.CheckpointManager(checkpoint, str(directory/'checkpoints'), max_to_keep=2)
    state_path = directory/'state.json'
    state = read(state_path) if state_path.exists() else dict(epochs=0, history=[], best_score=1e30, bad_epochs=0,
        best_epoch=0, learning_rate=config['learning_rate'])
    if state.get('checkpoint'):
        checkpoint.restore(state['checkpoint']).assert_existing_objects_matched()
        assert int(optimizer.iterations.numpy()) == state['optimizer_steps']
        print('Resumed', variant, state['epochs'], flush=True)
    optimizer.learning_rate.assign(state['learning_rate'])
    train_step, validate = functions(model, optimizer)
    def commit():
        state['optimizer_steps'] = int(optimizer.iterations.numpy())
        state['learning_rate'] = float(optimizer.learning_rate.numpy())
        state['checkpoint'] = manager.save(checkpoint_number=state['optimizer_steps'])
        for p in (directory/'checkpoints').glob('*'):
            if p.is_file(): fsync(p)
        save(state_path, state)
    for epoch in range(state['epochs'], config['max_epochs']):
        if epoch >= config['minimum_epochs'] and state['bad_epochs'] >= config['patience']:
            break
        start = time.perf_counter()
        train_data, n = dataset('train', config['batch_size'], epoch=epoch,
                                maximum_games=500 if variant == 'counts_aux500' else None)
        progress = state.get('epoch_progress', dict(epoch=epoch, batches=0, totals={}, examples=0))
        assert progress['epoch'] == epoch
        last_commit = time.monotonic()
        for inputs, truth in train_data.skip(progress['batches']):
            parts = train_step(inputs, truth)
            size = int(inputs['x'].shape[0])
            for key, value in parts.items():
                value = float(value.numpy())
                if not math.isfinite(value): raise RuntimeError(f'Nonfinite {key}: {value}')
                progress['totals'][key] = progress['totals'].get(key, 0.)+value*size
            progress['examples'] += size; progress['batches'] += 1
            if time.monotonic()-last_commit >= 60:
                state['epoch_progress'] = progress; commit(); last_commit = time.monotonic()
                print('durable batch', variant, 'epoch', epoch+1, progress['batches'],
                      'examples', progress['examples'], '/', n, flush=True)
        assert progress['examples'] == n
        train_metrics = {key: value/n for key, value in progress['totals'].items()}
        dev_data, _ = dataset('development', config['batch_size'])
        dev_metrics = metric_epoch(validate, dev_data)
        # Same hand-distribution criterion for every variant. Joint loss is an
        # extra diagnostic, never a teacher-forced hand accuracy measurement.
        score = dev_metrics['marginal_nll']
        improved = score < state['best_score']-1e-5
        if improved:
            filename = f'best_epoch{epoch+1}.weights.h5'
            tmp = directory/'best.partial.weights.h5'
            model.save_weights(tmp); fsync(tmp); os.replace(tmp, directory/filename)
            state['best_file'] = filename
            state.update(best_score=score, best_epoch=epoch+1, bad_epochs=0)
        else:
            state['bad_epochs'] += 1
        if state['bad_epochs'] in (3, 5):
            optimizer.learning_rate.assign(max(float(optimizer.learning_rate.numpy())*.5, 2e-5))
        state.update(epochs=epoch+1, optimizer_steps=int(optimizer.iterations.numpy()),
                     learning_rate=float(optimizer.learning_rate.numpy()))
        state['history'].append(dict(epoch=epoch+1, train=train_metrics, development=dev_metrics,
                                     seconds=time.perf_counter()-start, examples=n))
        state.pop('epoch_progress', None)
        commit()
        # Only committed, superseded research weights may be removed.
        for p in directory.glob('best_epoch*.weights.h5'):
            if p.name != state['best_file']: p.unlink()
        print('epoch', variant, epoch+1, 'best', state['best_epoch'], 'dev_nll', round(score, 6),
              'seconds', round(state['history'][-1]['seconds'], 2), flush=True)
        gc.collect()
        if epoch+1 >= config['minimum_epochs'] and state['bad_epochs'] >= config['patience']:
            break
    model.load_weights(directory/state['best_file'])
    tmp = directory/'best.partial.weights.h5'
    model.save_weights(tmp); fsync(tmp); os.replace(tmp, directory/'best.weights.h5')
    export(model, directory)
    save(directory/'complete.json', dict(model_name=NAMES[variant], variant=variant, parameters=model.count_params(),
        best_epoch=state['best_epoch'], completed_epochs=state['epochs'], development_nll=state['best_score'],
        weights_sha256=sha(directory/'best.weights.h5'), protocol_sha256=sha(OUT/'protocol.json'),
        training_games=500 if variant == 'counts_aux500' else 2000, production_changes=False, inference_uses_true_hand=False))
    require_baseline()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['benchmark', *VARIANTS])
    args = parser.parse_args()
    if args.command == 'benchmark': benchmark()
    else: fit(args.command)
