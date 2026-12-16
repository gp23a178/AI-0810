"""Independent checkpoint selection, development scores and fresh final evaluation checks."""
from pathlib import Path
import importlib.util
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('budget_verify',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline
from evaluate import public_forward,temperature

def main():
    done=read(OUT/'completion.json');protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json');r=read(OUT/'results.json')
    assert done['complete'] and done['within_one_hour'] and done['training_trajectories']==3 and done['selected_weight_sets']==18
    assert done['source_sha256']==protocol['source_sha256']==sha(OUT/'run.py')
    assert done['report_sha256']==sha(OUT/'比較結果.txt') and done['results_sha256']==sha(OUT/'results.json')
    assert selection['protocol_sha256']==sha(OUT/'protocol.json') and not selection['final_labels_opened']
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    for name,directory in run.reference_directories().items():assert sha(directory/'best.weights.h5')==selection['reference_weights'][name]
    assert sha(run.quick.OLD/'models/history_joint/best.weights.h5')==selection['base_weights_sha256']
    selected=read(OUT/'test_selection.json');assert protocol['test_selection_sha256']==sha(OUT/'test_selection.json')
    train={g['game_id'] for g in protocol['train']};dev_ids={g['game_id'] for g in protocol['development']};test={g['game_id'] for g in selected['games']}
    assert len(train)==len(dev_ids)==len(test)==100 and not(train&dev_ids or train&test or dev_ids&test)
    assert not test&set(selected['excluded_ids']) and len(selected['excluded_ids'])>=4508
    assert selected['historical_payloads_checked']==len(selected['excluded_ids'])
    assert len({g['xml_sha256'] for g in selected['games']})==100
    old_protocol=read(run.PREVIOUS/'protocol.json')
    assert protocol['train']==old_protocol['train'] and protocol['development']==old_protocol['development']
    assert protocol['training_position_seed']==old_protocol['training_position_seed']
    assert min(p.stat().st_mtime_ns for p in (OUT/'test_data').glob('*.npz')) >= (OUT/'model_selection.json').stat().st_mtime_ns
    index=read(OUT/'test_index.json')['games'];chunks={k:[] for k in ('x','extra','events','y')};game_ids=[]
    for gi,g in enumerate(index):
        path=OUT/'test_data'/(g['game_id']+'.npz');meta=read(path.with_suffix('.json'))
        assert sha(path)==g['npz_sha256']==meta['npz_sha256'] and meta['label_version']==4
        with np.load(path) as d:
            e=d['events'];hidden=(e[:,:,1]==2)&np.isin(e[:,:,0],[1,2,3])
            assert np.all(e[:,:,2][hidden]==0) and np.all(e[:,:,3][hidden]==0)
            assert np.array_equal(d['y'].sum(-1),d['extra'][:,:3])
            for key in chunks:chunks[key].append(d[key])
            game_ids.extend([gi]*len(e))
    data={k:np.concatenate(v) for k,v in chunks.items()};game_ids=np.array(game_ids)
    seeds=selection['executed_seeds'];assert seeds==r['seeds']==list(run.SEEDS)
    assert len(r['fits'])==6*len(seeds)==18 and r['test_games']==100 and r['positions']==len(game_ids) and r['opponent_hands']==3*len(game_ids)
    prior=run.quick.prior(data['x'],data['extra']);single={};hashes={}
    for key in ['base',*run.reference_directories()]+[f'{c}_{s}' for s in seeds for c in run.NAMES]:
        path=OUT/'predictions'/f'{key}.npz';hashes[str(path.relative_to(OUT))]=sha(path)
        with np.load(path) as d:
            p,hands,rows=d['p'],d['hands'],d['game_metrics']
            assert p.shape==(len(game_ids),3,34,5) and np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(-1),1,atol=1e-6)
            assert np.all(p[prior<-1e8]<1e-8) and np.any(p[...,4][prior[...,4]>-1e8]>0)
            assert np.array_equal(hands.sum(-1),data['extra'][:,:3]) and np.all(hands.sum(1)<=data['x'][:,-35:-1])
            match=np.minimum(hands,data['y']).sum((1,2))
            nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
            mae=np.abs((p*np.arange(5)).sum(-1)-data['y']).sum((1,2))
            for gi in range(100):
                use=game_ids==gi;expected=[match[use].sum(),use.sum()*3,nll[use].sum(),use.sum()*102,mae[use].sum()]
                assert np.allclose(rows[gi],expected,atol=1e-3)
            single[key]=rows
    values={c:np.mean([single[f'{c}_{s}'] for s in seeds],axis=0) for c in run.NAMES}
    for c,v in values.items():assert np.isclose(v[:,0].sum()/v[:,1].sum(),r['models'][c]['matches']['value'])
    w=np.random.default_rng(run.SEED+100).multinomial(100,[.01]*100,size=10000).astype(float);den=values['cap25_nll'][:,1]
    for key,(a,b) in run.CONTRASTS.items():
        delta=values[a][:,0]-values[b][:,0];m=r['primary_contrasts'][key];boot=(w@delta)/(w@den)
        assert np.isclose(delta.sum()/den.sum(),m['value']) and np.allclose(np.percentile(boot,[2.5,97.5]),m['ci95'])
        assert np.allclose(np.percentile(boot,[100*.025/7,100*(1-.025/7)]),m['simultaneous95'])
    for reference in run.reference_directories():
        for config in run.NAMES:
            delta=values[config][:,0]-single[reference][:,0];m=r['vs_'+reference][config];boot=(w@delta)/(w@den)
            assert np.isclose(delta.sum()/den.sum(),m['value'])
            assert np.allclose(np.percentile(boot,[100*.025/6,100*(1-.025/6)]),m['simultaneous95'])
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    with np.load(OUT/'predictions/base.npz') as d:base=d['p'][:8]
    public=dict(x=data['x'][:8].astype(np.float32),extra=data['extra'][:8],events=data['events'][:8],base=base)
    assert 'y' not in public;f=run.features(public)
    backbone=tf.saved_model.load(str(run.quick.OLD/'models/history_joint/saved_model'))
    actual=temperature(public_forward(backbone,'history_joint',public['x'],public['extra'],public['events'])['p'],selection['base_temperature'])
    assert np.allclose(actual,base,atol=3e-6)
    # Recompute every checkpoint's development NLL and label-based match count.
    development,development_index=run.quick.load_existing('threshold');assert development_index==protocol['development']
    development_f=run.features(development);trajectory_epochs={};prefix_parity={};checkpoint_count=0
    for seed in seeds:
        t=read(OUT/'trajectories'/str(seed)/'complete.json');trajectory_epochs[str(seed)]=t['epochs'];records=t['checkpoints'];checkpoint_count+=len(records)
        assert t['complete'] and 25<=t['epochs']<=100
        assert [c['epoch'] for c in records]==[e for e in range(1,t['epochs']+1) if e in run.SCHEDULE or e==t['epochs']]
        old=read(run.PREVIOUS/'models/full_joint'/str(seed)/'complete.json')
        prefix_parity[str(seed)]=bool(np.allclose([h['development_nll'] for h in t['history'][:25]],
            [h['development_nll'] for h in old['history'][:25]],atol=2e-6))
        assert prefix_parity[str(seed)],'Training prefix changed relative to old 25-epoch model'
        model=run.make_model(seed);model({k:tf.constant(v[:8]) for k,v in development_f.items()})
        for record in records:
            weights=OUT/record['weights_file'];evidence=OUT/record['score_file']
            assert sha(weights)==record['weights_sha256'] and sha(evidence)==record['score_sha256']
            model.load_weights(weights);p=run.predict(model,development_f)
            nll=float(-np.log(np.maximum(np.take_along_axis(p,development['y'][...,None],-1)[...,0],1e-10)).mean())
            assert np.isclose(nll,record['development_nll'],atol=1e-6)
            with np.load(evidence) as d:
                hands,rows=d['hands'],d['game_metrics'];match=np.minimum(hands,development['y']).sum((1,2))
                assert np.array_equal(hands.sum(-1),development['extra'][:,:3]) and np.all(hands.sum(1)<=development['x'][:,-35:-1])
                assert np.isclose(match.sum()/(len(match)*3),record['development_matches'])
                for gi in range(100):
                    use=development['game']==gi;assert rows[gi,0]==match[use].sum() and rows[gi,1]==3*use.sum()
            # A handful of exact re-allocations checks the saved development evidence.
            expected,_=run.score(p[:8],{k:v[:8] for k,v in development.items()},np.zeros(8,int),1)
            with np.load(evidence) as d:assert np.array_equal(expected,d['hands'][:8])
        for cap in run.CAPS:
            eligible=[c for c in records if c['epoch']<=cap]
            for criterion in ('nll','overlap'):
                config=f'cap{cap}_{criterion}';key=f'{config}_{seed}';info=r['fits'][key]
                expected=min(eligible,key=(lambda c:(c['development_nll'],c['epoch'])) if criterion=='nll' else
                    (lambda c:(-c['development_matches'],c['development_nll'],c['epoch'])))
                assert info['candidate_epochs']==[c['epoch'] for c in eligible] and info['selected_epoch']==expected['epoch']
                assert info['source_weights_sha256']==expected['weights_sha256']==info['weights_sha256']==selection['weights'][key]
                assert selection['selected_epochs'][key]==info['selected_epoch'] and info['parameters']==4677
    expected_config=min(run.NAMES,key=lambda c:(-np.mean([r['fits'][f'{c}_{s}']['development_matches'] for s in seeds]),
        np.mean([r['fits'][f'{c}_{s}']['development_nll'] for s in seeds]),list(run.NAMES).index(c)))
    expected_seed=min(seeds,key=lambda s:(-r['fits'][f'{expected_config}_{s}']['development_matches'],r['fits'][f'{expected_config}_{s}']['development_nll'],s))
    assert selection['chosen']==r['selected_on_development']==dict(config=expected_config,seed=expected_seed)
    mask=run.parent.feature_mask('full_joint')
    for config in run.NAMES:
        for seed in seeds:
            key=f'{config}_{seed}';directory=OUT/'models'/config/str(seed);info=read(directory/'complete.json')
            assert sha(directory/'best.weights.h5')==info['weights_sha256']==selection['weights'][key]
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            assert set(fn.structured_input_signature[1])=={'public_features','public_log_prior','frozen_probabilities'}
            def infer(t):return fn(public_features=tf.constant(t),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
            p=infer(f['t'])
            with np.load(OUT/'predictions'/f'{key}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
            changed=f['t'].copy();changed[...,mask==0]+=3;assert np.allclose(p,infer(changed),atol=1e-7)
    for reference,directory in run.reference_directories().items():
        fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
        p=fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
        with np.load(OUT/'predictions'/f'{reference}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
    require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    assert len(game_ids)==len(data['x'])==r['positions'] and not list(OUT.rglob('*.tmp'))
    save(OUT/'integrity.json',dict(complete=True,verification_source_sha256=sha(Path(__file__)),excluded_prior_games=len(selected['excluded_ids']),
        test_games=100,test_positions=len(game_ids),training_trajectories=3,selected_weight_sets=18,checkpoint_count=checkpoint_count,
        trajectory_epochs=trajectory_epochs,old_25_epoch_prefix_parity=prefix_parity,
        same_candidate_sets_for_both_criteria=True,cap_filtering_and_choices_independently_verified=True,
        development_checkpoint_nll_recomputed=True,development_matches_and_sample_allocations_recomputed=True,
        selected_weights_before_final=True,disjoint_game_splits_and_payloads=True,public_inputs_without_teacher=True,opponent_draws_hidden=True,
        count_classes_0_to_4=True,physical_allocations_valid=True,metrics_and_intervals_recomputed=True,predictions_match_all_exports=True,
        seed_means_not_ensembles=True,independent_test_game_count=100,production_unchanged=True,previous_studies_unchanged=True,
        prediction_hashes=hashes,tensorflow=tf.__version__,numpy=np.__version__))
    print('Training budget verification passed',len(game_ids),'positions',len(single),'prediction sets',checkpoint_count,'checkpoints',flush=True)

if __name__=='__main__':main()
