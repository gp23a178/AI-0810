"""Verify completed training, immutable references, held-out data and public inference."""
import json,os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
from prepare import ROOT,OUT,OLD,NAME,RAW_NAME,BASE_NAME,atomic_json,model_hashes
import numpy as np
import tensorflow as tf
from pifw_tehai_yosoku import HandPredictor,model_path,DEFAULT_MODEL_NAME,encode_observation
from pifw_probability_calibration import frozen_base,weights_digest
import pifw_context_calibration
from pifw_research_audit import sha
from test_pifw_discard_sequence import DiscardSequenceTests

def main():
    selected=json.loads((OUT/'selection.json').read_text());datasets=json.loads((OUT/'datasets.json').read_text())
    assert model_hashes()==selected['frozen_reference_hashes']
    ids={role:{g['game_id'] for g in games} for role,games in datasets.items()}
    assert [len(ids[r]) for r in ['base','calibration','final']]==[500,100,100]
    assert set(selected['base_original_ids']).issubset(ids['base'])
    assert set(json.loads((model_path(BASE_NAME)/'model.json').read_text())['train_game_ids']).issubset(ids['base'])
    for a,b in [('base','calibration'),('base','final'),('calibration','final')]:assert not ids[a]&ids[b]
    assert not ids['final']&set(selected['excluded_previous_ids'])
    old=json.loads((OLD/'selection.json').read_text());assert ids['calibration']=={g['game_id'] for g in old['calibration_games']}
    payloads=[g['payload_sha256'] for g in selected['base_added_games']+selected['final_test_games']]
    assert len(payloads)==len(set(payloads))==400
    from paifu_csv_henkan import cached_zip
    import hashlib
    for game in selected['base_added_games']+selected['final_test_games']:
        assert hashlib.sha256(cached_zip(game['source_zip']).read(game['member'])).hexdigest()==game['payload_sha256']
    base=tf.keras.models.load_model(model_path(RAW_NAME)/'tehai_yosoku.keras',compile=False)
    context=tf.keras.models.load_model(model_path(NAME)/'tehai_yosoku.keras',compile=False)
    assert weights_digest(base)==weights_digest(frozen_base(context))
    assert sum(int(np.prod(v.shape)) for v in context.trainable_variables)==196
    cached=OUT/'arrays/calibration/frozen_probabilities.npy'
    if cached.exists():
        rows=np.load(OUT/'arrays/calibration/x.npy',mmap_mode='r').reshape(-1,390)
        probability=np.load(cached,mmap_mode='r')
        ix=np.random.default_rng(20261206).choice(len(rows),512,replace=False)
        np.testing.assert_allclose(probability[ix],base(np.asarray(rows[ix],dtype=np.float32),training=False).numpy(),atol=1e-6,rtol=1e-5)
        atomic_json(OUT/'frozen_cache_verification.json',dict(complete=True,recomputed_rows=512,base_weights_sha256=weights_digest(base)))
    else:
        assert json.loads((OUT/'array_cleanup.json').read_text())['complete']
        assert json.loads((OUT/'frozen_cache_verification.json').read_text())['complete']
    states={}
    for stage in ['base','calibration']:
        s=json.loads((OUT/(stage+'_checkpoints/state.json')).read_text())
        assert sha(OUT/(stage+'_training_source.py.txt'))==s['config']['training_code_sha256']
        assert s['completed_epochs']==12 and all(len(v)==12 for v in s['history'].values())
        checkpoint=tf.keras.models.load_model(OUT/(stage+'_checkpoints')/s['model_file'])
        assert int(checkpoint.optimizer.iterations.numpy())==12*s['config']['steps']==s['optimizer_steps']
        assert weights_digest(checkpoint)==weights_digest(base if stage=='base' else context)
        states[stage]=dict(epochs=12,optimizer_steps=s['optimizer_steps'])
    fixture=DiscardSequenceTests();fixture.setUp();rows,_,remaining,sizes=encode_observation(fixture.observation,'counts')
    x=np.asarray(rows,dtype=np.float32)
    for name,model in [(RAW_NAME,base),(NAME,context)]:
        predictor=HandPredictor(model_path(name));result=predictor.predict(fixture.observation)
        p=np.array([r['count_probabilities'] for r in result['opponents']]);mu=np.array([r['expected_counts'] for r in result['opponents']])
        h=np.array([r['assigned_counts'] for r in result['opponents']])
        assert np.isfinite(p).all() and (p>=0).all()
        assert np.any(p[:,:,4]>0),'The supported four-copy class must retain nonzero probability'
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        np.testing.assert_allclose(p@np.arange(5),mu,atol=1e-6)
        np.testing.assert_allclose(p,model(x,training=False).numpy(),atol=1e-6,rtol=1e-5)
        np.testing.assert_array_equal(h.sum(1),sizes);assert np.all(h.sum(0)<=remaining)
        for j,left in enumerate(remaining):assert not p[:,j,left+1:].any()
        manifest=predictor.manifest;assert set(manifest['test_game_ids'])==ids['final']
        assert manifest['test_positions']==sum(g['training_rows'] for g in datasets['final'])
        assert manifest['train_target_rows']==manifest['train_positions']*12
    assert DEFAULT_MODEL_NAME=='pifw_mse_achievement_day'
    for role in ['final','development']:
        config=json.loads((OUT/role/'evaluation_config.json').read_text())
        records=list((OUT/role/'per_game').glob('*.json'));assert len(records)==100
        for path in records:
            r=json.loads(path.read_text());assert r['config_hash']==config['hash']
            assert len(r['evaluation_case_indices'])==len(set(r['evaluation_case_indices']))==128
            for groups in r['allocated'].values():assert groups['all']['targets']==384
        assert json.loads((OUT/role/'comparison.json').read_text())['games']==100
    assert (OUT/'tests.log').read_text().rstrip().endswith('OK')
    partials=[str(p.relative_to(OUT)) for p in OUT.rglob('*.partial*')];assert not partials,partials
    free=os.statvfs('/mnt/d');free=free.f_bavail*free.f_frsize
    assert free>=2*1024**3
    atomic_json(OUT/'verification.json',dict(complete=True,tensorflow=tf.__version__,keras=tf.keras.__version__,
        base_games=500,calibration_games=100,final_games=100,calibration_same_as_previous=True,
        untouched_final=True,splits_disjoint=True,new_payloads_verified=400,frozen_base_unchanged_during_calibration=True,
        old_models_unchanged=True,default_unchanged=True,training_states=states,probability_and_allocation_checks=True,
        final_records=100,development_records=100,d_drive_free_bytes=free,new_pipeline_test_executions=6))
    print('Verification passed; TensorFlow',tf.__version__,'Keras',tf.keras.__version__,flush=True)

if __name__=='__main__':main()
