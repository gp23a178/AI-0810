"""Independent scoring, size, strata, frozen selection and convolution checks."""
from pathlib import Path
import importlib.util
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cnn_verify',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline
from evaluate import public_forward,temperature

def masks_independent(data):
    n=len(data['x']);turn=np.zeros((n,3),int)
    for i,stream in enumerate(data['events']):
        for seat,action,kind,flags,source,ordinal in stream:
            if action==3 and 1<=seat<=3:turn[i,int(seat)-1]=max(turn[i,int(seat)-1],int(ordinal))
    meld=np.zeros((n,3),bool);riichi=np.zeros_like(meld)
    for j in range(3):
        meld[:,j]=data['x'][:,run.quick.FEATURES.index(f'seat{j+1}_meld_count')]>0
        riichi[:,j]=data['x'][:,run.quick.FEATURES.index(f'seat{j+1}_riichi')]>0
    return dict(no_discards=turn==0,early1_5=(turn>=1)&(turn<=5),middle6_10=(turn>=6)&(turn<=10),late11_plus=turn>=11,
        closed=~meld,open=meld,riichi=riichi,not_riichi=~riichi)

def main():
    done=read(OUT/'completion.json');protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json');r=read(OUT/'results.json')
    assert done['complete'] and done['within_one_hour'] and done['trained_models']==9
    assert done['source_sha256']==protocol['source_sha256']==sha(OUT/'run.py')
    assert done['report_sha256']==sha(OUT/'比較結果.txt') and done['results_sha256']==sha(OUT/'results.json')
    assert selection['protocol_sha256']==sha(OUT/'protocol.json') and not selection['final_labels_opened']
    preflight=read(OUT/'preflight.json');assert preflight['passed'] and preflight['source_sha256']==sha(OUT/'run.py') and preflight['architecture_sha256']==sha(OUT/'rank_models.py')
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    for name,directory in run.reference_directories().items():assert sha(directory/'best.weights.h5')==selection['reference_weights'][name]
    assert sha(run.quick.OLD/'models/history_joint/best.weights.h5')==selection['base_weights_sha256']
    selected=read(OUT/'test_selection.json');assert protocol['test_selection_sha256']==sha(OUT/'test_selection.json')
    train={g['game_id'] for g in protocol['train']};dev={g['game_id'] for g in protocol['development']};test={g['game_id'] for g in selected['games']}
    assert len(train)==len(dev)==len(test)==100 and not(train&dev or train&test or dev&test)
    assert not test&set(selected['excluded_ids']) and len(selected['excluded_ids'])>=4608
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
    data={k:np.concatenate(v) for k,v in chunks.items()};game_ids=np.array(game_ids);sizes=data['extra'][:,:3].astype(int)
    seeds=selection['executed_seeds'];assert seeds==r['seeds']==list(run.SEEDS) and len(r['fits'])==9
    assert r['test_games']==100 and r['positions']==len(game_ids) and r['opponent_hands']==3*len(game_ids)
    prior=run.quick.prior(data['x'],data['extra']);single={};sub={};hashes={};masks=masks_independent(data)
    actual_masks=run.stratum_masks(data);assert all(np.array_equal(masks[k],actual_masks[k]) for k in masks)
    for key in ['base',*run.reference_directories()]+[f'{c}_{s}' for s in seeds for c in run.NAMES]:
        path=OUT/'predictions'/f'{key}.npz';hashes[str(path.relative_to(OUT))]=sha(path)
        with np.load(path) as d:
            p,hands,rows,strata=d['p'],d['hands'],d['game_metrics'],d['stratum_metrics']
            assert p.shape==(len(game_ids),3,34,5) and np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(-1),1,atol=1e-6)
            assert np.all(p[prior<-1e8]<1e-8) and np.any(p[...,4][prior[...,4]>-1e8]>0)
            assert np.array_equal(hands.sum(-1),sizes) and np.all(hands.sum(-1)<=sizes)
            assert np.all(hands.sum(1)<=data['x'][:,-35:-1]) and np.all(hands<=4)
            match=np.minimum(hands,data['y']).sum(-1);exact=(hands==data['y']).all(-1)
            nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
            mae=np.abs((p*np.arange(5)).sum(-1)-data['y']).sum((1,2))
            for gi in range(100):
                use=game_ids==gi;expected=[match[use].sum(),use.sum()*3,nll[use].sum(),use.sum()*102,mae[use].sum(),sizes[use].sum(),exact[use].sum(),0]
                assert np.allclose(rows[gi],expected,atol=1e-3)
                for si,name in enumerate(run.STRATA):
                    mask=masks[name]&use[:,None]
                    assert np.allclose(strata[gi,si],[match[mask].sum(),mask.sum(),sizes[mask].sum(),exact[mask].sum()])
            single[key]=rows;sub[key]=strata
    values={c:np.mean([single[f'{c}_{s}'] for s in seeds],axis=0) for c in run.NAMES}
    w=np.random.default_rng(run.SEED+100).multinomial(100,[.01]*100,size=10000).astype(float)
    def check_metric(a,b,m):
        assert np.isclose(a.sum()/b.sum(),m['value'])
        den=w@b;v=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        assert np.allclose(np.nanpercentile(v,[2.5,97.5]),m['ci95'])
    for config,v in values.items():
        m=r['models'][config];check_metric(v[:,0],v[:,1],m['matches']);check_metric(v[:,0],v[:,5],m['match_fraction']);check_metric(v[:,6],v[:,1],m['complete_hand_accuracy'])
        ss=np.mean([sub[f'{config}_{s}'] for s in seeds],0)
        for si,name in enumerate(run.STRATA):
            a=ss[:,si];assert m['strata'][name]['hands']==a[:,1].sum()
            if a[:,1].sum():check_metric(a[:,0],a[:,1],m['strata'][name]['matches']);check_metric(a[:,0],a[:,2],m['strata'][name]['match_fraction'])
        assert m['over_size_count']==0
    den=values['dense32'][:,1]
    for key,(a,b) in run.CONTRASTS.items():
        d=values[a][:,0]-values[b][:,0];m=r['primary_contrasts'][key];boot=(w@d)/(w@den)
        assert np.isclose(d.sum()/den.sum(),m['value']) and np.allclose(np.percentile(boot,[2.5,97.5]),m['ci95'])
        assert np.allclose(np.percentile(boot,[100*.025/3,100*(1-.025/3)]),m['simultaneous95'])
    for ref in run.reference_directories():
        for config in run.NAMES:
            d=values[config][:,0]-single[ref][:,0];m=r['vs_'+ref][config];boot=(w@d)/(w@den)
            assert np.isclose(d.sum()/den.sum(),m['value']) and np.allclose(np.percentile(boot,[100*.025/3,100*(1-.025/3)]),m['simultaneous95'])
    expected_config=min(run.NAMES,key=lambda c:np.mean([r['fits'][f'{c}_{s}']['development_nll'] for s in seeds]))
    expected_seed=min(seeds,key=lambda s:r['fits'][f'{expected_config}_{s}']['development_nll'])
    assert selection['chosen']==r['selected_on_development']==dict(config=expected_config,seed=expected_seed)
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    from rank_models import make_model,PARAMETERS
    with np.load(OUT/'predictions/base.npz') as d:base=d['p'][:8]
    public=dict(x=data['x'][:8].astype(np.float32),extra=data['extra'][:8],events=data['events'][:8],base=base)
    assert 'y' not in public;f=run.features(public)
    backbone=tf.saved_model.load(str(run.quick.OLD/'models/history_joint/saved_model'))
    actual=temperature(public_forward(backbone,'history_joint',public['x'],public['extra'],public['events'])['p'],selection['base_temperature'])
    assert np.allclose(actual,base,atol=3e-6)
    active=run.parent.feature_mask('full_joint');neighbor_norms={};prefix_parity={}
    for config in run.NAMES:
        for seed in seeds:
            key=f'{config}_{seed}';directory=OUT/'models'/config/str(seed);info=read(directory/'complete.json')
            assert sha(directory/'best.weights.h5')==info['weights_sha256']==selection['weights'][key]
            model=make_model(config,seed,active);model({k:tf.constant(v) for k,v in f.items()});model.load_weights(directory/'best.weights.h5')
            assert model.count_params()==info['parameters']==PARAMETERS[config]
            if config!='dense32':
                kernel=model.rank.kernel.numpy();norm=float(np.linalg.norm(kernel[[0,1,3,4]]));neighbor_norms[key]=norm
                assert norm>1e-8 if config=='rank_cnn24' else norm==0
            else:
                old=read(run.PREVIOUS/'models/full_joint'/str(seed)/'complete.json')
                prefix_parity[str(seed)]=bool(np.allclose([h['development_nll'] for h in info['history']],
                    [h['development_nll'] for h in old['history'][:len(info['history'])]],atol=2e-6))
                assert prefix_parity[str(seed)]
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            assert set(fn.structured_input_signature[1])=={'public_features','public_log_prior','frozen_probabilities'}
            def infer(t):return fn(public_features=tf.constant(t),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
            p=infer(f['t']);assert np.allclose(p,tf.exp(model({k:tf.constant(v) for k,v in f.items()})).numpy(),atol=1e-6)
            with np.load(OUT/'predictions'/f'{key}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
            changed=f['t'].copy();changed[...,active==0]+=3;assert np.allclose(p,infer(changed),atol=1e-7)
    for ref,directory in run.reference_directories().items():
        fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
        p=fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
        with np.load(OUT/'predictions'/f'{ref}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
    require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    assert len(game_ids)==len(data['x'])==r['positions'] and not list(OUT.rglob('*.tmp'))
    save(OUT/'integrity.json',dict(complete=True,verification_source_sha256=sha(Path(__file__)),excluded_prior_games=len(selected['excluded_ids']),
        fresh_test_games=100,test_positions=len(game_ids),trained_models=9,prediction_sets=len(single),parameters=PARAMETERS,
        data_splits_and_payloads_disjoint=True,same_train_and_development_as_prior=True,test_labels_after_selection=True,
        size_limit_violations=0,all_hypotheses_match_public_concealed_size=True,counts_0_to_4_and_shared_remaining_limits_valid=True,
        independent_strata_reconstruction=True,match_fraction_and_complete_hand_accuracy_verified=True,
        metrics_and_cluster_intervals_recomputed=True,cnn_neighbor_kernel_norms=neighbor_norms,old_dense_prefix_parity=prefix_parity,
        public_inputs_without_teacher=True,opponent_draws_hidden=True,predictions_match_exports_and_weights=True,
        seed_means_not_ensembles=True,independent_test_games=100,production_unchanged=True,previous_studies_unchanged=True,
        prediction_hashes=hashes,tensorflow=tf.__version__,numpy=np.__version__))
    print('Rank CNN verification passed',len(game_ids),'positions',len(single),'prediction sets; size violations=0',flush=True)

if __name__=='__main__':main()
