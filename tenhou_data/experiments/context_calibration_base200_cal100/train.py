"""Train matched contextual and six-signal calibrators on independent 100 games."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import tensorflow as tf
from prepare import atomic_json, model_hashes, CONTEXT_NAME, CONTROL_NAME
from pifw_probability_calibration import frozen_base, weights_digest
from pifw_context_calibration import build_pair, cached_pair_head, signal_names
from pifw_tehai_yosoku import model_path, feature_names
from pifw_dataset_cache import release_pages
from pifw_maintenance_records import completed_model


def main():
    selection = json.loads((OUT/'selection.json').read_text())
    if (OUT/'training_completed.json').exists() and all(completed_model(model_path(n)) for n in [CONTEXT_NAME,CONTROL_NAME]):
        complete=json.loads((OUT/'training_completed.json').read_text())
        state=json.loads((OUT/'checkpoints/state.json').read_text())
        assert complete['completed_epochs']==state['completed_epochs']==12
        assert complete['optimizer_steps']==state['optimizer_steps']
        assert model_hashes()==selection['frozen_parent_model_hashes']
        print('Both models already completed; no training or cache regeneration required',flush=True)
        return
    fixed = json.loads((OUT/'fixed_inputs_complete.json').read_text())
    assert model_hashes() == selection['frozen_parent_model_hashes']
    assert fixed['context_code_hash'] == hashlib.sha256((ROOT/'pifw_context_calibration.py').read_bytes()).hexdigest()
    p = np.load(OUT/'fixed_probabilities.npy', mmap_mode='r')
    f = np.load(OUT/'fixed_signals.npy', mmap_mode='r')
    y = np.load(OUT/'calibration_cache/shuffled_labels.npy', mmap_mode='r').reshape(-1, 34)
    assert p.shape == (len(y), 34, 5) and f.shape == (len(y), 34, 12) and len(y) == fixed['rows']
    config = dict(selection_sha256=hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest(),
                  fixed_inputs=fixed, epochs=12, seed=42, batch_size=128, learning_rate=.001,
                  regularization=1e-5, loss='sparse_categorical_crossentropy', pair_loss='sum of two independent head losses',
                  cached_loss_excludes_frozen_constant_regularization=True,
                  conditional_parameters=196, control_parameters=28)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config['hash'] = config_hash
    path = OUT/'training_config.json'
    if path.exists(): assert json.loads(path.read_text()) == config
    else: atomic_json(path, config)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(42)
    cp = OUT/'checkpoints'; cp.mkdir(exist_ok=True)
    state_path = cp/'state.json'
    history = {}; start_epoch = 0; resumes = []
    steps = (len(y)+127)//128
    if state_path.exists():
        state = json.loads(state_path.read_text())
        assert state['config_hash'] == config_hash
        full = tf.keras.models.load_model(cp/state['model_file'])
        start_epoch = state['completed_epochs']; history = state['history']
        assert int(full.optimizer.iterations.numpy()) == start_epoch*steps
        assert all(len(v) == start_epoch for v in history.values())
        resumes = state['resume_epochs']+([start_epoch] if start_epoch < 12 else [])
        print('Resuming completed epoch', start_epoch, flush=True)
    else:
        base = tf.keras.models.load_model(model_path('pifw_count_distribution_0to4_200')/'tehai_yosoku.keras', compile=False)
        full = build_pair(base, feature_names('counts'))
    assert weights_digest(frozen_base(full)) == fixed['base_hash']
    assert sum(int(np.prod(v.shape)) for v in full.trainable_variables) == 224
    head = cached_pair_head(full)

    def chunks():
        for start in range(0, len(y), 2048):
            actual = np.array(y[start:start+2048])
            yield ((np.array(p[start:start+2048]), np.array(f[start:start+2048])),
                   dict(control=actual, context=actual))
            release_pages(p, f, y)

    options = tf.data.Options(); options.threading.private_threadpool_size = 1
    dataset = tf.data.Dataset.from_generator(chunks, output_signature=(
        (tf.TensorSpec((None, 34, 5), tf.float32), tf.TensorSpec((None, 34, 12), tf.float32)),
        {k: tf.TensorSpec((None, 34), tf.uint8) for k in ['control', 'context']})).unbatch()
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(len(y)))
    dataset = dataset.shuffle(min(len(y), 32768), seed=42).batch(128).with_options(options)

    class SaveEpoch(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            assert weights_digest(frozen_base(full)) == fixed['base_hash']
            for key, value in logs.items(): history.setdefault(key, []).append(float(value))
            name = f'epoch{epoch+1}.keras'; temp = cp/f'epoch{epoch+1}.partial.keras'
            full.save(temp); temp.replace(cp/name)
            atomic_json(state_path, dict(config_hash=config_hash, completed_epochs=epoch+1, model_file=name,
                optimizer_steps=int(full.optimizer.iterations.numpy()), history=history, resume_epochs=resumes))
            print('Saved completed epoch', epoch+1, flush=True)

    print('Frozen base200; independent calibration100; paired heads28/196 parameters; target rows', len(y), flush=True)
    head.fit(dataset, epochs=12, initial_epoch=start_epoch, verbose=2, callbacks=[SaveEpoch()])
    assert len(history['loss']) == 12 and int(full.optimizer.iterations.numpy()) == 12*steps
    assert weights_digest(frozen_base(full)) == fixed['base_hash']
    base_manifest = json.loads((model_path('pifw_count_distribution_calibrated_max_overlap_200')/'model.json').read_text())
    cal_ids = sorted(g['game_id'] for g in selection['calibration_games'])
    test_ids = sorted(g['game_id'] for g in selection['final_test_games'])
    final_positions = sum(int(g['training_rows']) for g in json.loads((OUT/'converted_games.json').read_text()) if g['role']=='final_test')
    base_ids = sorted(base_manifest['train_game_ids'])
    assert not set(base_ids) & set(cal_ids) and not (set(base_ids)|set(cal_ids)) & set(test_ids)
    samples = np.load(OUT/'calibration_cache/shuffled_features.npy', mmap_mode='r').reshape(-1, 390)
    sample = np.array(samples[:128], dtype=np.float32)
    names = dict(control=CONTROL_NAME, context=CONTEXT_NAME)
    for kind, name in names.items():
        view = tf.keras.Model(full.input, full.output[kind], name=kind+'_count_calibration')
        params = 28 if kind == 'control' else 196
        assert sum(int(np.prod(v.shape)) for v in view.trainable_variables) == params
        manifest = dict(base_manifest)
        manifest.update(model_name=name, model_display_name=('局面条件付き' if kind == 'context' else '対照6信号')+'全5クラス確率補正・一致枚数最大化（基本200＋補正100対局）',
            parent_model='pifw_count_distribution_0to4_200', probability_parent_model='pifw_count_distribution_0to4_200',
            train_game_ids=sorted(base_ids+cal_ids), test_game_ids=test_ids,
            base_test_game_ids=base_manifest['test_game_ids'], base_test_positions=base_manifest['test_positions'],
            test_positions=final_positions, test_target_rows=final_positions*12,
            base_train_game_ids=base_ids, calibration_train_game_ids=cal_ids,
            development_game_ids=sorted(set(selection['development_game_ids']+base_manifest['test_game_ids'])),
            base_train_positions=base_manifest['train_positions'], calibration_positions=len(y)//12,
            train_positions=base_manifest['train_positions']+len(y)//12,
            train_target_rows=base_manifest['train_target_rows']+len(y), calibration_target_rows=len(y),
            calibration_epochs=12, calibration_learning_rate=.001, calibration_regularization=1e-5,
            calibration_trainable_parameters=params, calibration_signal_names=signal_names()[:6] if kind == 'control' else signal_names(),
            calibration_training_config_sha256=config_hash, calibration_optimizer_steps=12*steps,
            calibration_resume_epochs=resumes, calibration_independent_of_base_training=True,
            frozen_base_weights_sha256=fixed['base_hash'], retrained_base_network=False,
            history_stage='independent_calibration_only', allocation_strategy='max_expected_overlap',
            probability_stage='after_context_calibration' if kind == 'context' else 'after_independent_six_signal_calibration',
            distribution_used_for_allocation='calibrated_count_probabilities',
            output_meaning='P(0)..P(4) calibrated on independent games; mean and allocation use same distribution',
            calibration_weights=[v.tolist() for v in full.get_layer(kind+'_calibration').adjustment.get_weights()])
        manifest.pop('discard_pattern', None)
        target = ROOT/'tenhou_data/models/300_games'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert json.loads((target/'model.json').read_text()) == manifest
            print('Export already complete:', name, flush=True)
            continue
        export = tf.Module(); export.model = view
        @tf.function(input_signature=[tf.TensorSpec((None, 390), tf.float32, name='features')])
        def serve(features):
            probability = export.model(features, training=False)
            return dict(count_probabilities=probability,
                        expected_counts=tf.reduce_sum(probability*tf.range(5, dtype=tf.float32), -1))
        with tempfile.TemporaryDirectory(prefix='.context-export-', dir=target.parent) as temp:
            staging = Path(temp)/name; staging.mkdir()
            view.save(staging/'tehai_yosoku.keras')
            tf.saved_model.save(export, str(staging/'saved_model'), signatures={'serving_default': serve})
            restored = tf.keras.models.load_model(staging/'tehai_yosoku.keras', compile=False)
            exported = tf.saved_model.load(str(staging/'saved_model')).signatures['serving_default']
            prob = exported(features=sample)['count_probabilities'].numpy()
            np.testing.assert_allclose(prob, restored(sample).numpy(), atol=1e-6, rtol=1e-5)
            np.testing.assert_allclose(prob, full(sample)[kind].numpy(), atol=1e-6, rtol=1e-5)
            np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-6)
            np.testing.assert_allclose(prob@np.arange(5), exported(features=sample)['expected_counts'].numpy(), atol=1e-6, rtol=1e-5)
            atomic_json(staging/'model.json', manifest)
            atomic_json(staging/'history.json', dict(loss=history[kind+'_nll'], count_accuracy=history[kind+'_count_accuracy']))
            atomic_json(staging/'paired_history.json', history)
            staging.rename(target)
        print('Exported:', target, flush=True)
    assert model_hashes() == selection['frozen_parent_model_hashes']
    atomic_json(OUT/'training_completed.json', dict(models=names, completed_epochs=12, optimizer_steps=12*steps,
        calibration_target_rows=len(y), base_weights_unchanged=True, original_models_unchanged=True,
        calibration_and_test_disjoint=True))
    print('Both models completed', flush=True)


if __name__ == '__main__':
    main()
