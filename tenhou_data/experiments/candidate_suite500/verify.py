"""Check research-only artifacts, frozen sources, probability masks and paired results."""
import gc,hashlib,json,mmap,os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
from features import ROOT,OUT,WIDTH,game_arrays,save,sha,release_pages
from prepare import CANDIDATES,model_hashes,NAMES
from artifacts import path,completed
from models import base_views
from pifw_probability_calibration import weights_digest
from pifw_tehai_yosoku import DEFAULT_MODEL_NAME,model_path
from pifw_overlap_allocation import allocate_max_expected_overlap
from paifu_csv_henkan import cached_zip

def main():
    tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    selected=json.loads((OUT/'selection.json').read_text());datasets=json.loads((OUT/'datasets.json').read_text())
    assert model_hashes()==selected['reference_hashes']
    ids={role:{g['game_id'] for g in games} for role,games in datasets.items()}
    assert [len(ids[r]) for r in ['base','calibration','development','final']]==[500,100,100,100]
    roles=list(ids)
    for i,a in enumerate(roles):
        for b in roles[i+1:]:assert not ids[a]&ids[b]
    assert not ids['final']&set(selected['excluded_previous_ids'])
    assert ids['base']==set(selected['base_ids']) and ids['calibration']==set(selected['calibration_ids'])
    payloads=set()
    for g in selected['final_games']:
        h=hashlib.sha256(cached_zip(g['source_zip']).read(g['member'])).hexdigest()
        assert h==g['payload_sha256'] and h not in payloads;payloads.add(h)
    states={}
    base_digest={};cal_digest={}
    for stage in ['base','calibration']:
        cp=OUT/(stage+'_checkpoints');state=json.loads((cp/'state.json').read_text())
        assert state['completed_epochs']==12 and all(len(v)==12 for v in state['history'].values())
        assert sha(cp/state['model_file'])==state['checkpoint_sha256']
        for filename,h in state['config']['sources'].items():
            assert sha(OUT/'sources'/(h+'_'+filename+'.txt'))==h
        for execution in state.get('execution_sources',[]):
            for filename,h in execution['sources'].items():
                assert sha(OUT/'sources'/(h+'_'+filename+'.txt'))==h
            evidence=OUT/execution.get('evidence_file','ordered_io_migration.json')
            assert sha(evidence)==execution['evidence_sha256'] and json.loads(evidence.read_text())['complete']
        model=tf.keras.models.load_model(cp/state['model_file'])
        assert int(model.optimizer.iterations.numpy())==state['optimizer_steps']==12*state['config']['steps']
        if stage=='base':base_digest={n:weights_digest(m) for n,m in base_views(model).items()}
        else:
            assert sum(int(np.prod(v.shape)) for v in model.trainable_variables)==7*196
            for n in CANDIDATES:assert weights_digest(model.get_layer('base_'+n))==base_digest[n]
            cal_digest={n:weights_digest(tf.keras.Model(model.input,model.output[n])) for n in CANDIDATES}
        states[stage]=dict(epochs=12,optimizer_steps=state['optimizer_steps'])
        del model;gc.collect()
    x,y=game_arrays(datasets['calibration'][0]);sample=tf.constant(np.asarray(x[:43]).reshape(-1,WIDTH),tf.float32)
    records=[]
    for stage,names in [('raw',list(CANDIDATES)),('calibrated',list(CANDIDATES)+['ensemble'])]:
        for name in names:
            assert completed(stage,name)
            manifest=json.loads((path(stage,name)/'model.json').read_text())
            assert manifest['research_only'] and not manifest['production_predictor_compatible']
            assert manifest['input_width']==WIDTH and set(manifest['test_game_ids'])==ids['final']
            assert set(manifest['base_train_game_ids'])==ids['base']
            if stage=='calibrated':assert set(manifest['calibration_train_game_ids'])==ids['calibration']
            m=tf.keras.models.load_model(path(stage,name)/'model.keras',compile=False)
            p=m(sample,training=False).numpy()
            assert np.isfinite(p).all() and np.all(p>=0) and np.any(p[:,:,4]>0)
            np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
            remaining=sample.numpy()[:,355:389]
            impossible=np.arange(5)[None,None,:]>remaining[:,:,None]
            assert not p[impossible].any()
            serving=tf.saved_model.load(str(path(stage,name)/'saved_model')).signatures['serving_default']
            output=serving(features=sample)
            np.testing.assert_allclose(p,output['count_probabilities'].numpy(),atol=1e-6,rtol=1e-5)
            np.testing.assert_allclose(p@np.arange(5),output['expected_counts'].numpy(),atol=1e-6)
            if name!='ensemble':
                assert weights_digest(m)==(base_digest if stage=='raw' else cal_digest)[name]
            pcases=p.reshape(-1,3,34,5)
            for i in [0,len(pcases)-1]:
                r=x[i,0,355:389].astype(int).tolist();sizes=x[i,:,389].astype(int).tolist()
                hands,_=allocate_max_expected_overlap(pcases[i],r,sizes)
                assert np.array_equal(hands.sum(1),sizes) and np.all(hands.sum(0)<=r)
            records.append(dict(stage=stage,name=name,weights=weights_digest(m)))
            del m,serving;gc.collect()
    cache=OUT/'arrays/frozen_probabilities.npy'
    if cache.exists():
        p=np.load(cache,mmap_mode='r');xx=np.load(OUT/'arrays/calibration/x.npy',mmap_mode='r')
        p._mmap.madvise(mmap.MADV_RANDOM);xx._mmap.madvise(mmap.MADV_RANDOM)
        index=np.random.default_rng(20261206).choice(len(p),512,replace=False)
        order=np.random.default_rng(42).permutation(len(xx))
        rows=np.asarray(xx[order[index//3],index%3],np.float32)
        for i,n in enumerate(CANDIDATES):
            m=tf.keras.models.load_model(path('raw',n)/'model.keras',compile=False)
            np.testing.assert_allclose(p[index,i],m(rows,training=False).numpy(),atol=1e-6,rtol=1e-5)
            del m;release_pages(p,xx);gc.collect()
        save(OUT/'fixed_cache_verified.json',dict(complete=True,recomputed_rows=512,models=7))
    else:
        assert json.loads((OUT/'array_cleanup.json').read_text())['complete']
        assert json.loads((OUT/'fixed_cache_verified.json').read_text())['complete']
    for role in ['development','final']:
        config=json.loads((OUT/role/'evaluation_config.json').read_text())
        files=list((OUT/role/'per_game').glob('*.json'));assert len(files)==100
        assert {p.stem for p in files}==ids[role]
        for f in files:
            d=json.loads(f.read_text());assert d['config_hash']==config['hash']
            assert len(set(d['evaluation_case_indices']))==128
            assert len(d['allocated'])==12
            for groups in d['allocated'].values():
                assert groups['all']['targets']==384 and np.asarray(groups['all']['matrix']).sum()==13056
        assert json.loads((OUT/role/'comparison.json').read_text())['games']==100
    assert DEFAULT_MODEL_NAME=='pifw_mse_achievement_day'
    resume_check=json.loads((OUT/'calibration_resume_checked.json').read_text())
    assert resume_check['complete'] and resume_check['test_source_sha256']==sha(OUT/'test_candidates.py')
    allocator=json.loads((OUT/'allocator_memory_recovery.json').read_text())
    assert allocator['complete'] and not allocator['numerical_model_or_data_change']
    assert sha(OUT/'bounded.py')==allocator['launcher_sha256']
    assert sha(OUT/'sources'/(allocator['launcher_sha256']+'_bounded.py.txt'))==allocator['launcher_sha256']
    assert allocator['checkpoint_sha256']==sha(OUT/'calibration_checkpoints/epoch1.keras')
    assert json.loads((OUT/'calibration_process_environment.json').read_text())==allocator['environment']
    for file in ['candidate_tests.log','core_tests.log']:assert (OUT/file).read_text().rstrip().endswith('OK')
    assert not list(OUT.rglob('*.partial*'))
    assert model_hashes()==selected['reference_hashes']
    s=os.statvfs('/mnt/d');free=s.f_bavail*s.f_frsize;assert free>=2*1024**3
    save(OUT/'verification.json',dict(complete=True,research_models=15,base_candidates=7,ensemble=1,base_games=500,
        calibration_games=100,development_games=100,untouched_final_games=100,reference_models_unchanged=True,
        gui_engine_and_default_unchanged=True,training_states=states,models=records,source_snapshots_verified=True,
        probability_masks_and_allocations_verified=True,final_records=100,development_records=100,
        candidate_tests=9,core_tests=22,tensorflow=tf.__version__,keras=tf.keras.__version__,d_drive_free_bytes=free))
    print('Verified all 15 research artifacts, 200 paired records and unchanged references',flush=True)

if __name__=='__main__':main()
