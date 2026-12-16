"""Independent score, public-feature, frozen-selection and export verification."""
from pathlib import Path
import importlib.util
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('river_verify',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline
from evaluate import public_forward,temperature

def manual_history(events):
    # Brute-force per target/offset/event calculation, independent of scatter/gather encoder.
    out=np.zeros((len(events),3,34,60),np.float32)
    for i,stream in enumerate(events):
        for seat in range(3):
            discs=[e for e in stream if e[0]==seat+1 and e[1]==3]
            if not discs:continue
            latest=max(int(e[5]) for e in discs)
            for kind in range(34):
                for oi,offset in enumerate([-2,-1,0,1,2]):
                    neighbor=kind+offset
                    if offset and not(kind<27 and 0<=neighbor<27 and neighbor//9==kind//9):continue
                    for e in discs:
                        if int(e[2])-1!=neighbor:continue
                        turn=int(e[5]);typ=int(e[3])%2;age=latest-turn
                        phase=0 if turn<=6 else 1 if turn<=12 else 2
                        recent=0 if age<=2 else 1 if age<=5 else 2
                        out[i,seat,kind,oi*6+phase*2+typ]+=.25
                        out[i,seat,kind,30+oi*6+recent*2+typ]+=.25
    return out

def main():
    done=read(OUT/'completion.json');protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json');r=read(OUT/'results.json')
    assert done['complete'] and done['within_one_hour']
    assert done['source_sha256']==protocol['source_sha256']==sha(OUT/'run.py')
    assert done['report_sha256']==sha(OUT/'比較結果.txt') and done['results_sha256']==sha(OUT/'results.json')
    assert selection['protocol_sha256']==sha(OUT/'protocol.json') and not selection['final_labels_opened']
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    for name,directory in run.reference_directories().items():assert sha(directory/'best.weights.h5')==selection['reference_weights'][name]
    assert sha(run.quick.OLD/'models/history_joint/best.weights.h5')==selection['base_weights_sha256']
    selected=read(OUT/'test_selection.json');assert protocol['test_selection_sha256']==sha(OUT/'test_selection.json')
    train={g['game_id'] for g in protocol['train']};dev={g['game_id'] for g in protocol['development']};test={g['game_id'] for g in selected['games']}
    assert len(train)==len(dev)==len(test)==100 and not(train&dev or train&test or dev&test)
    assert not test&set(selected['excluded_ids']) and len(selected['excluded_ids'])>=4408
    assert selected['historical_payloads_checked']==len(selected['excluded_ids'])
    assert len({g['xml_sha256'] for g in selected['games']})==100
    old_protocol=read(run.PRIOR/'protocol.json')
    assert protocol['train']==old_protocol['train'] and protocol['development']==old_protocol['development']
    assert protocol['training_position_seed']==old_protocol['training_position_seed']
    assert min(p.stat().st_mtime_ns for p in (OUT/'test_data').glob('*.npz')) >= (OUT/'model_selection.json').stat().st_mtime_ns
    index=read(OUT/'test_index.json')['games'];chunks={k:[] for k in ('x','extra','events','y')};group=[]
    for gi,g in enumerate(index):
        path=OUT/'test_data'/(g['game_id']+'.npz');meta=read(path.with_suffix('.json'))
        assert sha(path)==g['npz_sha256']==meta['npz_sha256'] and meta['label_version']==4
        with np.load(path) as d:
            e=d['events'];hidden=(e[:,:,1]==2)&np.isin(e[:,:,0],[1,2,3])
            assert np.all(e[:,:,2][hidden]==0) and np.all(e[:,:,3][hidden]==0)
            assert np.array_equal(d['y'].sum(-1),d['extra'][:,:3])
            for key in chunks:chunks[key].append(d[key])
            group.extend([gi]*len(e))
    data={k:np.concatenate(v) for k,v in chunks.items()};group=np.array(group)
    seeds=selection['executed_seeds'];assert seeds==r['seeds']==done['seeds']==list(run.SEEDS)
    assert len(r['fits'])==8*len(seeds)==done['trained_models']
    assert r['test_games']==100 and r['positions']==len(group) and r['opponent_hands']==3*len(group)
    prior=run.quick.prior(data['x'],data['extra']);single={};hashes={}
    for key in ['base',*run.reference_directories()]+[f'{c}_{s}' for s in seeds for c in run.NAMES]:
        path=OUT/'predictions'/f'{key}.npz';hashes[str(path.relative_to(OUT))]=sha(path)
        with np.load(path) as d:
            p,hands,rows=d['p'],d['hands'],d['game_metrics']
            assert p.shape==(len(group),3,34,5) and np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(-1),1,atol=1e-6)
            assert np.all(p[prior<-1e8]<1e-8) and np.any(p[...,4][prior[...,4]>-1e8]>0)
            assert np.array_equal(hands.sum(-1),data['extra'][:,:3]) and np.all(hands.sum(1)<=data['x'][:,-35:-1])
            match=np.minimum(hands,data['y']).sum((1,2))
            nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
            mae=np.abs((p*np.arange(5)).sum(-1)-data['y']).sum((1,2))
            for gi in range(100):
                use=group==gi;expected=[match[use].sum(),use.sum()*3,nll[use].sum(),use.sum()*102,mae[use].sum()]
                assert np.allclose(rows[gi],expected,atol=1e-3)
            single[key]=rows
    values={c:np.mean([single[f'{c}_{s}'] for s in seeds],axis=0) for c in run.NAMES}
    for c,v in values.items():
        assert np.isclose(v[:,0].sum()/v[:,1].sum(),r['models'][c]['matches']['value'])
        assert np.allclose([single[f'{c}_{s}'][:,0].sum()/single[f'{c}_{s}'][:,1].sum() for s in seeds],r['models'][c]['per_seed_matches'])
    assert selection['chosen']==r['selected_on_development']
    chosen=min(run.NAMES,key=lambda c:np.mean([r['fits'][f'{c}_{s}']['development_nll'] for s in seeds]))
    assert chosen==selection['chosen']['config'] and min(seeds,key=lambda s:r['fits'][f'{chosen}_{s}']['development_nll'])==selection['chosen']['seed']
    w=np.random.default_rng(run.SEED+100).multinomial(100,[.01]*100,size=10000).astype(float);den=values['river_static'][:,1]
    for key,(a,b) in run.CONTRASTS.items():
        delta=values[a][:,0]-values[b][:,0];m=r['primary_contrasts'][key];boot=(w@delta)/(w@den)
        assert np.isclose(delta.sum()/den.sum(),m['value'])
        assert np.allclose(np.percentile(boot,[2.5,97.5]),m['ci95'])
        assert np.allclose(np.percentile(boot,[100*.025/6,100*(1-.025/6)]),m['simultaneous95'])
    for reference in run.reference_directories():
        for config in run.NAMES:
            delta=values[config][:,0]-single[reference][:,0];m=r['vs_'+reference][config];boot=(w@delta)/(w@den)
            assert np.isclose(delta.sum()/den.sum(),m['value'])
            assert np.allclose(np.percentile(boot,[100*.025/8,100*(1-.025/8)]),m['simultaneous95'])
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    with np.load(OUT/'predictions/base.npz') as d:base=d['p'][:8]
    public=dict(x=data['x'][:8].astype(np.float32),extra=data['extra'][:8],events=data['events'][:8],base=base)
    assert 'y' not in public
    shared=run.shared_features(public);assert np.array_equal(shared['history']['joint'],manual_history(public['events']))
    assert run.self_check()['hidden_draws_ignored']
    backbone=tf.saved_model.load(str(run.quick.OLD/'models/history_joint/saved_model'))
    actual=temperature(public_forward(backbone,'history_joint',public['x'],public['extra'],public['events'])['p'],selection['base_temperature'])
    assert np.allclose(actual,base,atol=3e-6)
    for config in run.NAMES:
        f=run.features(shared,config);mask=run.feature_mask(config)
        assert np.all(f['t'][...,76+run.WIDTHS[config]:]==0)
        for seed in seeds:
            key=f'{config}_{seed}';directory=OUT/'models'/config/str(seed);info=read(directory/'complete.json')
            assert sha(directory/'best.weights.h5')==info['weights_sha256']==selection['weights'][key]
            assert info['parameters']==4677 and info['training_games']==100
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            assert set(fn.structured_input_signature[1])=={'public_features','public_log_prior','frozen_probabilities'}
            def infer(t):return fn(public_features=tf.constant(t),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
            p=infer(f['t'])
            with np.load(OUT/'predictions'/f'{key}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
            changed=f['t'].copy();changed[...,mask==0]+=3
            assert np.allclose(p,infer(changed),atol=1e-7)
    for reference,directory in run.reference_directories().items():
        fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
        p=fn(public_features=tf.constant(shared['t']),public_log_prior=tf.constant(shared['prior']),frozen_probabilities=tf.constant(shared['base']))['count_probabilities'].numpy()
        with np.load(OUT/'predictions'/f'{reference}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
    require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
    for path,h in protocol['dependency_hashes'].items():assert sha(Path(path))==h
    assert len(group)==len(data['x'])==r['positions'] and not list(OUT.rglob('*.tmp'))
    save(OUT/'integrity.json',dict(complete=True,verification_source_sha256=sha(Path(__file__)),
        excluded_prior_games=len(selected['excluded_ids']),fresh_test_games=100,test_positions=len(group),trained_models=8*len(seeds),seeds=seeds,
        disjoint_game_splits_and_payloads=True,same_training_and_development_as_prior=True,test_created_after_selection=True,
        public_input_without_teacher=True,public_history_manually_verified=True,opponent_draws_hidden=True,
        count_classes_0_to_4=True,physical_allocations_valid=True,metrics_and_intervals_recomputed=True,
        predictions_match_all_exports=True,inactive_features_masked=True,parameters_equal=True,
        seed_means_not_ensembles=True,test_game_count_not_multiplied_by_seeds=True,
        prediction_hashes=hashes,production_unchanged=True,previous_studies_unchanged=True,numpy=np.__version__,tensorflow=tf.__version__))
    print('River timing verification passed',len(group),'positions',len(single),'prediction sets',len(seeds),'seeds',flush=True)

if __name__=='__main__':main()
