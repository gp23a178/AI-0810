"""Input isolation, causal decoder, physical constraints and restart tests."""
import copy
import os
import xml.etree.ElementTree as ET
import numpy as np
from common import ROOT, OUT, SEED, read, save, require_baseline
import data
import pifw_ron_arrow_audit as audit


def run():
    require_baseline()
    fixtures = read(audit.OUT/'datasets.json')['oracle_old_games']
    positions = 0
    for game in fixtures[:5]:
        arrays, info = data.extract(game, 100000, True)
        events = arrays['events']
        hidden = (events[:, :, 1] == 2) & (events[:, :, 0] != 0)
        assert np.all(events[:, :, 2][hidden] == 0) and np.all(events[:, :, 3][hidden] == 0)
        safe = (arrays['extra'][:, 20:122]+arrays['extra'][:, 122:224]).reshape(-1, 3, 34) > 0
        assert not np.any(arrays['ron']*arrays['candidates'][:, None, :]*safe)
        assert int(arrays['shanten'].max()) <= 6
        positions += len(arrays['x'])
    # Truncating future XML must preserve both public input and current labels.
    game = fixtures[0]
    full, info = data.extract(game, 100000, True)
    root = ET.fromstring(audit.xml_bytes(game)); tags = list(root)
    cut = len(tags)//2
    prefix = ET.Element(root.tag, root.attrib)
    prefix.extend(tags[:cut])
    original_xml = audit.xml_bytes
    audit.xml_bytes = lambda _: ET.tostring(prefix)
    try:
        truncated, truncated_info = data.extract(game, 100000, True)
    finally:
        audit.xml_bytes = original_xml
    by_index = {int(s): i for i, s in enumerate(full['state_index'])}
    for j, state in enumerate(truncated['state_index']):
        for key in full:
            np.testing.assert_array_equal(full[key][by_index[int(state)]], truncated[key][j], err_msg=f'future leak: {key}')
    regression = next(g for g in read(OUT/'datasets.json')['train'] if g['game_id'] == '2017022223gm-00a9-0000-c496c6f0')
    _, regression_info = data.extract(regression, 128)
    assert regression_info['counts']['recorded_ron_verified'] == 3
    last_kan = next(g for g in read(OUT/'datasets.json')['train'] if g['game_id'] == '2025082620gm-00a9-0000-17bdd4ee')
    _, last_kan_info = data.extract(last_kan, 128)
    assert last_kan_info['counts']['recorded_ron_verified'] > 0
    normal_chi = next(g for g in read(OUT/'datasets.json')['train'] if g['game_id'] == '2016073119gm-00a9-0000-ee4da139')
    _, normal_chi_info = data.extract(normal_chi, 128)
    assert normal_chi_info['counts'].get('normal_call_furiten_cleared', 0) > 0
    print('Public/private separation and future-prefix tests passed', positions, flush=True)

    import tensorflow as tf
    from models import ResearchModel, constrained_teacher_prior
    from train import functions, checkpoint_for, augment, export, dataset
    first_games = read(OUT/'datasets.json')['train'][:3]
    test_games = [read(OUT/'data/train'/(g['game_id']+'.json')) for g in first_games]
    assert all(g['label_version'] == 4 for g in test_games)
    first_batches = list(dataset('train', 32, epoch=2, games_override=test_games)[0].take(6).as_numpy_iterator())
    resumed_batches = list(dataset('train', 32, epoch=2, games_override=test_games)[0].skip(3).take(3).as_numpy_iterator())
    for a, b in zip(first_batches[3:], resumed_batches):
        for left, right in zip(a, b):
            for key in left: np.testing.assert_array_equal(left[key], right[key])
    x = {k: tf.convert_to_tensor(full[k][:8], tf.float32 if k in ('x', 'extra') else tf.uint8)
         for k in ('x', 'extra', 'events')}
    truth = {k: tf.convert_to_tensor(full[k][:8], tf.uint8) for k in ('y', 'shanten', 'ron', 'union', 'candidates')}
    ax, ay = augment(x, truth, tf.constant([SEED, 0], tf.int32))
    assert np.all(ay['y'].numpy().sum(1) <= ax['x'].numpy()[:, -35:-1])
    np.testing.assert_array_equal(ay['y'].numpy().sum(-1), ax['extra'].numpy()[:, :3])
    def make():
        tf.keras.utils.set_random_seed(SEED)
        model = ResearchModel('history_joint_aux', np.zeros(390+data.EXTRA), np.ones(390+data.EXTRA))
        model({**x, 'teacher': truth['y']})
        optimizer = tf.keras.optimizers.AdamW(3e-4, weight_decay=1e-4)
        optimizer.build(model.trainable_variables)
        return model, optimizer
    model, optimizer = make()
    step, _ = functions(model, optimizer)
    for _ in range(3): step(x, truth)
    outputs = model({**x, 'teacher': truth['y']}, training=False)
    changed = truth['y'].numpy().reshape(-1, 102).copy()
    changed[:, 80:] = (changed[:, 80:]+1)%5
    alternative = model({**x, 'teacher': tf.convert_to_tensor(changed.reshape(-1, 3, 34), tf.uint8)}, training=False)
    np.testing.assert_allclose(outputs['joint_logits'].numpy()[:, :79], alternative['joint_logits'].numpy()[:, :79], atol=1e-6)
    np.testing.assert_array_equal(outputs['probabilities'].numpy(), alternative['probabilities'].numpy())
    samples = model.sample(x['x'][:2], x['extra'][:2], x['events'][:2], tf.constant(128), tf.constant(SEED)).numpy()
    np.testing.assert_array_equal(samples.sum(-1), np.broadcast_to(x['extra'].numpy()[:2, None, :3], (2, 128, 3)))
    assert (samples.sum(2) <= x['x'].numpy()[:2, None, -35:-1]).all()
    assert (samples >= 0).all() and (samples <= 4).all()
    directory = OUT/'tests/checkpoint'; directory.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_for(model, optimizer)
    saved = checkpoint.save(str(directory/'resume'))
    clone, clone_optimizer = make()
    clone_cp = checkpoint_for(clone, clone_optimizer)
    clone_cp.restore(saved).assert_existing_objects_matched()
    for a, b in zip(model.variables, clone.variables): np.testing.assert_array_equal(a.numpy(), b.numpy())
    for a, b in zip(optimizer.variables, clone_optimizer.variables): np.testing.assert_array_equal(a.numpy(), b.numpy())
    clone_step, _ = functions(clone, clone_optimizer)
    left = step(x, truth); right = clone_step(x, truth)
    for key in left: np.testing.assert_allclose(left[key].numpy(), right[key].numpy(), rtol=1e-5, atol=1e-5)
    for a, b in zip(model.trainable_variables, clone.trainable_variables): np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=2e-5, atol=2e-5)
    export(model, OUT/'tests')
    serving = tf.saved_model.load(str(OUT/'tests/saved_model')).signatures['serving_default']
    restored = serving(features=x['x'], public_state=x['extra'], events=x['events'])
    np.testing.assert_allclose(restored['count_probabilities'].numpy(), model(x, training=False)['probabilities'].numpy(), atol=1e-6)
    assert set(serving.structured_input_signature[1]) == {'features', 'public_state', 'events'}
    save(OUT/'tests_complete.json', {'input_cases': positions, 'future_prefix_cases': len(truncated['x']),
        'recorded_ron_regression': regression_info['counts'], 'hidden_draws_masked': True, 'decoder_causal': True,
        'teacher_changes_do_not_change_prediction': True, 'suit_augmentation_physical': True,
        'sampled_joint_sets': 256, 'physical_constraints': True, 'checkpoint_optimizer_and_rng_parity': True,
        'stream_shuffle_bucket_augmentation_resume_parity': True,
        'saved_model_public_signature_and_parity': True})
    print('All research model tests passed', flush=True)


if __name__ == '__main__': run()
