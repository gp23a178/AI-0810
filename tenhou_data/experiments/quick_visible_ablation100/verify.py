"""Recompute factorial effects, scores and public-inference checks without learning."""
from pathlib import Path
import importlib.util
import numpy as np

OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ablation_run',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline
from evaluate import public_forward,temperature


def main():
    done=read(OUT/'completion.json');protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json')
    assert done['complete'] and done['within_one_hour']
    assert done['source_sha256']==protocol['source_sha256']==sha(OUT/'run.py')
    assert done['report_sha256']==sha(OUT/'比較結果.txt') and done['results_sha256']==sha(OUT/'results.json')
    for path,h in protocol['dependency_hashes'].items():assert sha(Path(path))==h
    assert selection['protocol_sha256']==sha(OUT/'protocol.json')
    assert selection['previous_full_weights_sha256']==sha(run.PREVIOUS/'models/tile_structure/best.weights.h5')
    assert selection['base_weights_sha256']==sha(run.quick.OLD/'models/history_joint/best.weights.h5')
    for name,directory in run.reference_directories().items():
        assert selection['reference_weights'][name]==sha(directory/'best.weights.h5')
    selected=read(OUT/'test_selection.json')
    assert protocol['test_selection_sha256']==sha(OUT/'test_selection.json')
    train={g['game_id'] for g in protocol['train']};dev={g['game_id'] for g in protocol['development']}
    test={g['game_id'] for g in selected['games']}
    assert len(train)==len(dev)==len(test)==100 and not(train&dev or train&test or dev&test)
    assert not test&set(selected['excluded_ids'])
    assert selected['historical_payloads_checked']==len(selected['excluded_ids'])
    assert len({g['xml_sha256'] for g in selected['games']})==100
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
    r=read(OUT/'results.json');seeds=selection['executed_seeds']
    assert seeds==r['seeds']==done['seeds']
    assert 1<=len(seeds)<=3 and len(r['fits'])==8*len(seeds)==done['trained_models']
    assert r['test_games']==100 and r['positions']==len(group) and r['opponent_hands']==3*len(group)
    assert sorted(i for v in run.GROUPS.values() for i in v)==list(range(8,20))+list(range(32,35))
    assert all(len(v)==5 for v in run.GROUPS.values())
    assert len(selected['excluded_ids'])>=4308
    old_protocol=read(run.PRIOR/'protocol.json')
    assert protocol['train']==old_protocol['train'] and protocol['development']==old_protocol['development']
    assert protocol['training_position_seed']==old_protocol['training_position_seed']
    prior=run.quick.prior(data['x'],data['extra']);single={};hashes={}
    for key in ['base','previous_full','previous_v','previous_selected']+[f'{c}_{s}' for s in seeds for c in run.NAMES]:
        path=OUT/'predictions'/f'{key}.npz';hashes[str(path.relative_to(OUT))]=sha(path)
        with np.load(path) as d:
            p,hands,v=d['p'],d['hands'],d['game_metrics']
            assert p.shape==(len(group),3,34,5) and np.isfinite(p).all()
            assert np.all(p>=0) and np.allclose(p.sum(-1),1,atol=1e-6)
            assert np.all(p[prior<-1e8]<1e-8) and np.any(p[...,4][prior[...,4]>-1e8]>0)
            assert np.array_equal(hands.sum(-1),data['extra'][:,:3])
            assert np.all(hands.sum(1)<=data['x'][:,-35:-1])
            match=np.minimum(hands,data['y']).sum((1,2))
            nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
            for gi in range(100):
                use=group==gi
                assert v[gi,0]==match[use].sum() and v[gi,1]==use.sum()*3
                assert np.isclose(v[gi,2],nll[use].sum(),atol=1e-3)
            single[key]=v
    values={c:np.mean([single[f'{c}_{s}'] for s in seeds],axis=0) for c in run.NAMES}
    for c,v in values.items():
        assert np.isclose(v[:,0].sum()/v[:,1].sum(),r['models'][c]['matches']['value'])
        assert np.allclose([single[f'{c}_{s}'][:,0].sum()/single[f'{c}_{s}'][:,1].sum() for s in seeds],r['models'][c]['per_seed_matches'])
    assert selection['chosen']==r['selected_on_development']
    expected=min(run.NAMES,key=lambda c:np.mean([r['fits'][f'{c}_{s}']['development_nll'] for s in seeds]))
    assert expected==selection['chosen']['config']
    assert min(seeds,key=lambda s:r['fits'][f'{expected}_{s}']['development_nll'])==selection['chosen']['seed']
    w=np.random.default_rng(run.SEED+100).multinomial(100,[.01]*100,size=10000).astype(float)
    den=values['none'][:,1]
    for g,bit in run.BITS.items():
        delta=np.zeros(100)
        for mask in range(8):
            if not mask&bit:delta+=(values[run.CONFIGS[mask|bit]][:,0]-values[run.CONFIGS[mask]][:,0])/4
        drop=values['HDM'][:,0]-values[run.CONFIGS[7^bit]][:,0]
        for name,numerator in [('average_marginal_effect',delta),('drop_from_full',drop)]:
            m=r['group_effects'][g][name];boot=(w@numerator)/(w@den)
            assert np.isclose(numerator.sum()/den.sum(),m['value'])
            assert np.allclose(np.percentile(boot,[2.5,97.5]),m['ci95'])
            assert np.allclose(np.percentile(boot,[100*.025/6,100*(1-.025/6)]),m['simultaneous95'])
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    with np.load(OUT/'predictions/base.npz') as d:base=d['p'][:8]
    public=dict(x=data['x'][:8].astype(np.float32),extra=data['extra'][:8],events=data['events'][:8],base=base)
    assert 'y' not in public
    f=run.features(public)
    # Independently verify the five features of each group against raw public inputs.
    x=public['x'];idx=run.quick.FEATURES.index('own_1')
    own=np.broadcast_to(x[:,None,idx:idx+34],(len(x),3,34))
    river=np.stack([x[:,run.quick.FEATURES.index(f'seat{j}_river_1'):run.quick.FEATURES.index(f'seat{j}_river_1')+34] for j in (1,2,3)],1)
    meld=np.stack([x[:,run.quick.FEATURES.index(f'seat{j}_meld_1'):run.quick.FEATURES.index(f'seat{j}_meld_1')+34] for j in (1,2,3)],1)
    for group_name,raw in [('H',own),('D',river),('M',meld)]:
        expected=np.zeros((len(x),3,34,5),np.float32)
        for kind in range(34):
            for oi,offset in enumerate([-2,-1,1,2]):
                near=kind+offset
                if kind<27 and 0<=near<27 and near//9==kind//9:expected[:,:,kind,oi]=raw[:,:,near]/4
        expected[...,4]=raw/4
        assert np.array_equal(f['t'][...,40+np.array(run.GROUPS[group_name])],expected)
    backbone=tf.saved_model.load(str(run.quick.OLD/'models/history_joint/saved_model'))
    actual_base=temperature(public_forward(backbone,'history_joint',public['x'],public['extra'],public['events'])['p'],selection['base_temperature'])
    assert np.allclose(actual_base,base,atol=3e-6)
    for config in run.NAMES:
        mask=run.feature_mask(config)
        for seed in seeds:
            key=f'{config}_{seed}';directory=OUT/'models'/config/str(seed);info=read(directory/'complete.json')
            assert sha(directory/'best.weights.h5')==info['weights_sha256']==selection['weights'][key]
            assert info['parameters']==4677 and info['training_games']==100
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            assert set(fn.structured_input_signature[1])=={'public_features','public_log_prior','frozen_probabilities'}
            def infer(t):return fn(public_features=tf.constant(t),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
            predicted=infer(f['t'])
            with np.load(OUT/'predictions'/f'{key}.npz') as d:assert np.allclose(predicted,d['p'][:8],atol=1e-6)
            changed=f['t'].copy();changed[...,mask==0]+=3
            assert np.allclose(predicted,infer(changed),atol=1e-7)
    for reference,directory in run.reference_directories().items():
        fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
        p=fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
        with np.load(OUT/'predictions'/f'{reference}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
    require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
    for path,h in protocol['dependency_hashes'].items():assert sha(Path(path))==h
    assert not list(OUT.rglob('*.tmp'))
    assert len(group)==len(data['x'])==r['positions']
    save(OUT/'integrity.json',dict(complete=True,verification_source_sha256=sha(Path(__file__)),excluded_prior_games=len(selected['excluded_ids']),
        fresh_test_games=100,test_positions=len(group),trained_models=8*len(seeds),seeds=seeds,
        raw_public_group_values_verified=True,same_training_and_development_as_prior=True,reference_exports_verified=True,data_splits_disjoint=True,test_created_after_weight_selection=True,masked_groups_verified=True,
        count_classes_0_to_4_supported=True,physical_allocations_valid=True,public_inputs_without_teacher=True,
        opponent_draws_and_red_flags_hidden=True,seed_averages_not_probability_ensembles=True,
        test_game_count_not_multiplied_by_seeds=True,factorial_effects_and_intervals_recomputed=True,
        predictions_match_exports=True,prediction_hashes=hashes,production_unchanged=True,previous_studies_unchanged=True,
        numpy=np.__version__,tensorflow=tf.__version__))
    print('Ablation verification passed',len(group),'positions',len(single),'prediction sets',len(seeds),'seeds',flush=True)


if __name__=='__main__':main()
