"""Independently recompute both decoder scores and paired cluster intervals."""
from pathlib import Path
import importlib.util,hashlib
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('river_attention_verify',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline

def independent_masks(data):
    turns=np.zeros((len(data['x']),3),int)
    for i,stream in enumerate(data['events']):
        for seat,action,kind,flags,source,ordinal in stream:
            if action==3 and seat in (1,2,3):turns[i,seat-1]=max(turns[i,seat-1],ordinal)
    meld=np.stack([data['x'][:,run.quick.FEATURES.index(f'seat{j}_meld_count')]>0 for j in (1,2,3)],1)
    riichi=np.stack([data['x'][:,run.quick.FEATURES.index(f'seat{j}_riichi')]>0 for j in (1,2,3)],1)
    return dict(no_discards=turns==0,early1_5=(turns>=1)&(turns<=5),middle6_10=(turns>=6)&(turns<=10),late11_plus=turns>=11,closed=~meld,open=meld,riichi=riichi,not_riichi=~riichi)

def main():
    done=read(OUT/'completion.json');protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json');r=read(OUT/'results.json');pre=read(OUT/'preflight.json')
    assert done['complete'] and done['within_one_hour'] and done['trained_models']==6 and done['frozen_abc_models']==9
    assert done['source_sha256']==protocol['source_sha256']==pre['source_sha256']==sha(OUT/'run.py')
    assert pre['passed'] and pre['head_sha256']==sha(OUT/'head.py') and pre['history_sha256']==sha(OUT/'history.py') and pre['analysis_sha256']==sha(OUT/'analysis.py')
    assert done['report_sha256']==sha(OUT/'比較結果.txt') and done['results_sha256']==sha(OUT/'results.json')
    assert selection['protocol_sha256']==sha(OUT/'protocol.json') and not selection['final_labels_opened']
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    for s,h in selection['cnn_weights'].items():assert sha(OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/s/'best.weights.h5')==h
    assert sha(run.quick.OLD/'models/history_joint/best.weights.h5')==selection['base_weights_sha256']
    selected=read(OUT/'test_selection.json');assert sha(OUT/'test_selection.json')==protocol['test_selection_sha256']
    a={g['game_id'] for g in protocol['train']};b={g['game_id'] for g in protocol['development']};c={g['game_id'] for g in selected['games']}
    assert len(a)==len(b)==100 and len(c)==200 and not(a&b or a&c or b&c)
    assert len(selected['excluded_ids'])>=5008 and not(c&set(selected['excluded_ids']))
    assert selected['historical_payloads_checked']==len(selected['excluded_ids']) and len({g['xml_sha256'] for g in selected['games']})==200
    old=read(run.ABC/'protocol.json');assert protocol['train']==old['train'] and protocol['development']==old['development'] and protocol['training_position_seed']==old['training_position_seed']
    assert min(p.stat().st_mtime_ns for p in (OUT/'test_data').glob('*.npz')) >= (OUT/'model_selection.json').stat().st_mtime_ns
    index=read(OUT/'test_index.json')['games'];chunks={k:[] for k in ('x','extra','events','y')};ids=[]
    for gi,g in enumerate(index):
        path=OUT/'test_data'/(g['game_id']+'.npz');meta=read(path.with_suffix('.json'))
        assert sha(path)==meta['npz_sha256']==g['npz_sha256'] and meta['label_version']==4
        with np.load(path) as d:
            e=d['events'];hidden=(e[:,:,1]==2)&np.isin(e[:,:,0],[1,2,3])
            assert np.all(e[:,:,2][hidden]==0) and np.all(e[:,:,3][hidden]==0)
            assert np.array_equal(d['y'].sum(-1),d['extra'][:,:3])
            for k in chunks:chunks[k].append(d[k])
            ids.extend([gi]*len(e))
    data={k:np.concatenate(v) for k,v in chunks.items()};ids=np.asarray(ids);sizes=data['extra'][:,:3].astype(int)
    assert r['positions']==len(ids) and r['opponent_hands']==3*len(ids) and r['test_games']==200 and r['decoded_prediction_sets']==38
    prior=run.quick.prior(data['x'],data['extra']);single={};stratum={};confusion={};hashes={};masks=independent_masks(data)
    assert all(np.array_equal(v,run.cnn.stratum_masks(data)[k]) for k,v in masks.items())
    from moderu_jikko import allocate_hands
    from pifw_overlap_allocation import allocate_max_expected_overlap,model_expected_overlap
    all_configs=('A','B','C','D','E');keys=['base']+[f'{c}_{s}' for c in (*all_configs,'cnn') for s in run.SEEDS]
    for key in keys:
        path=OUT/'predictions'/f'{key}.npz';hashes[key]=sha(path);assert hashes[key]==r['prediction_hashes'][key]
        with np.load(path) as d:
            p=d['p'];assert p.shape==(len(ids),3,34,5) and np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(-1),1,atol=1e-6)
            assert np.all(p[prior<-1e8]<1e-8) and np.any(p[...,4][prior[...,4]>-1e8]>0)
            with np.load(OUT/'probabilities'/f'{key}.npz') as q:assert np.array_equal(q['p'],p)
            nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2));mae=np.abs((p*np.arange(5)).sum(-1)-data['y']).sum((1,2))
            for decoder in run.DECODERS:
                h=d['hands_'+decoder];rows=d['metrics_'+decoder];ss=d['strata_'+decoder];cm=d['confusion_'+decoder]
                assert np.array_equal(h.sum(-1),sizes) and np.all(h<=4) and np.all(h.sum(1)<=data['x'][:,-35:-1])
                matches=np.minimum(h,data['y']).sum(-1);exact=(h==data['y']).all(-1)
                for gi in range(200):
                    use=ids==gi
                    assert np.allclose(rows[gi],[matches[use].sum(),use.sum()*3,nll[use].sum(),use.sum()*102,mae[use].sum(),sizes[use].sum(),exact[use].sum(),0],atol=1e-3)
                    expected_cm=np.bincount((data['y'][use].astype(int)*5+h[use]).ravel(),minlength=25).reshape(5,5);assert np.array_equal(cm[gi],expected_cm)
                    for si,name in enumerate(run.STRATA):
                        m=masks[name]&use[:,None];assert np.allclose(ss[gi,si],[matches[m].sum(),m.sum(),sizes[m].sum(),exact[m].sum()])
                assert np.all(d['decoder_seconds_'+decoder]>=0)
                single[key+'_'+decoder]=rows;stratum[key+'_'+decoder]=ss;confusion[key+'_'+decoder]=cm
            assert np.array_equal(d['metrics_overlap'][:,2:5],d['metrics_squared'][:,2:5])
            # Re-run both allocations on an evenly spaced sample, independent of truth.
            for i in np.linspace(0,len(ids)-1,8,dtype=int):
                rem=data['x'][i,-35:-1].astype(int);sz=sizes[i]
                h1=allocate_max_expected_overlap(p[i],rem,sz)[0];h2=allocate_hands((p[i]*np.arange(5)).sum(-1),rem,sz)
                assert np.array_equal(h1,d['hands_overlap'][i]) and np.array_equal(h2,d['hands_squared'][i])
                assert model_expected_overlap(h1,p[i])>=model_expected_overlap(h2,p[i])-1e-6
    values={};ss_values={};cm_values={}
    for c in (*all_configs,'cnn'):
        for decoder in run.DECODERS:
            key=c+'_'+decoder
            values[key]=np.mean([single[f'{c}_{s}_{decoder}'] for s in run.SEEDS],0)
            ss_values[key]=np.mean([stratum[f'{c}_{s}_{decoder}'] for s in run.SEEDS],0)
            cm_values[key]=np.mean([confusion[f'{c}_{s}_{decoder}'] for s in run.SEEDS],0)
    w=np.random.default_rng(run.SEED+100).multinomial(200,[1/200]*200,size=10000).astype(float)
    def check(a,b,m):
        if b.sum()==0:assert m['value'] is None;return
        assert np.isclose(a.sum()/b.sum(),m['value']);den=w@b;boot=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        assert np.allclose(np.nanpercentile(boot,[2.5,97.5]),m['ci95'])
    for key,v in values.items():
        m=(r['models'] if key[0] in 'ABCDE' else r['references'])[key]
        for a,b,name in [(0,1,'matches'),(0,5,'match_fraction'),(6,1,'complete_hand_accuracy'),(2,3,'nll'),(4,3,'mae')]:check(v[:,a],v[:,b],m[name])
        for si,name in enumerate(run.STRATA):
            z=ss_values[key][:,si];assert m['strata'][name]['hands']==z[:,1].sum()
            for a,b,n in [(0,1,'matches'),(0,2,'match_fraction'),(3,1,'complete_hand_accuracy')]:check(z[:,a],z[:,b],m['strata'][name][n])
        cm=cm_values[key]
        for k in range(5):
            z=m['count_classes'][str(k)];assert np.isclose(z['actual'],cm[:,k,:].sum()) and np.isclose(z['predicted'],cm[:,:,k].sum())
            check(cm[:,k,k],cm[:,:,k].sum(-1),z['precision']);check(cm[:,k,k],cm[:,k,:].sum(-1),z['recall'])
        assert m['over_size_count']==0
    den=values['A_overlap'][:,1]
    def contrast_check(a,b,m,family):
        delta=values[a][:,0]-values[b][:,0];boot=(w@delta)/(w@den)
        assert np.isclose(delta.sum()/den.sum(),m['value']) and np.allclose(np.percentile(boot,[2.5,97.5]),m['ci95'])
        assert np.allclose(np.percentile(boot,[100*.025/family,100*(1-.025/family)]),m['simultaneous95'])
    for key,(a,b) in run.CONTRASTS.items():contrast_check(a,b,r['primary_contrasts'][key],3)
    for c in all_configs:contrast_check(c+'_overlap','cnn_overlap',r['secondary_vs_cnn'][c],5)
    for key,(a,b) in dict(neighbors=('C_overlap','B_overlap'),center=('B_overlap','A_overlap')).items():contrast_check(a,b,r['replication_abc'][key],2)
    for c in all_configs:contrast_check(c+'_overlap',c+'_squared',r['exploratory_decoders'][c],5)
    config=min(run.NAMES,key=lambda c:np.mean([r['fits'][f'{c}_{s}']['development_nll'] for s in run.SEEDS]))
    expected=dict(config=config,seed=min(run.SEEDS,key=lambda s:r['fits'][f'{config}_{s}']['development_nll']),decoder='overlap')
    assert selection['chosen']==r['selected_on_development']==expected
    for seed in run.SEEDS:assert len({r['fits'][f'{c}_{seed}']['initial_weights_sha256'] for c in run.NAMES})==1
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    from head import make_model,feature_mask,PARAMETERS
    from evaluate import public_forward,temperature
    with np.load(OUT/'predictions/base.npz') as d:base=d['p'][:8]
    public=dict(x=data['x'][:8].astype(np.float32),extra=data['extra'][:8],events=data['events'][:8],base=base)
    assert 'y' not in public;f=run.features(public)
    backbone=tf.saved_model.load(str(run.quick.OLD/'models/history_joint/saved_model'))
    actual=temperature(public_forward(backbone,'history_joint',public['x'],public['extra'],public['events'])['p'],selection['base_temperature'])
    assert np.allclose(actual,base,atol=3e-6)
    active_parity={}
    for c in run.NAMES:
        assert feature_mask(c).tolist()==protocol['feature_masks'][c]
        for seed in run.SEEDS:
            key=f'{c}_{seed}';directory=OUT/'models'/c/str(seed);info=read(directory/'complete.json')
            assert sha(directory/'best.weights.h5')==info['weights_sha256']==selection['weights'][key]
            model=make_model(c,seed);model({k:tf.constant(v) for k,v in f.items()});assert model.count_params()==info['parameters']==PARAMETERS
            init=hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest();assert init==info['initial_weights_sha256']
            model.load_weights(directory/'best.weights.h5')
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            assert set(fn.structured_input_signature[1])=={'public_features','public_log_prior','frozen_probabilities','history_fractions','query_features'}
            def infer(t):return fn(public_features=tf.constant(t),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']),history_fractions=tf.constant(f['h']),query_features=tf.constant(f['q']))['count_probabilities'].numpy()
            p=infer(f['t']);assert np.allclose(p,tf.exp(model({k:tf.constant(v) for k,v in f.items()})).numpy(),atol=1e-6)
            with np.load(OUT/'predictions'/f'{key}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
            changed=f['t'].copy();changed[...,feature_mask(c)==0]+=7;assert np.allclose(p,infer(changed),atol=1e-7)
            active_parity[key]=True
    cf=run.cnn.features(public)
    for seed in run.SEEDS:
        fn=tf.saved_model.load(str(OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/str(seed)/'saved_model')).signatures['serving_default']
        p=fn(public_features=tf.constant(cf['t']),public_log_prior=tf.constant(cf['prior']),frozen_probabilities=tf.constant(cf['base']))['count_probabilities'].numpy()
        with np.load(OUT/'predictions'/f'cnn_{seed}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
    # Frozen A/B/C weights and their re-evaluated exports must remain identical.
    for c in ('A','B','C'):
        for seed in run.SEEDS:
            key=f'{c}_{seed}';directory=run.ABC/'models'/c/str(seed)
            assert sha(directory/'best.weights.h5')==selection['abc_weights'][key]
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            p=fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
            with np.load(OUT/'predictions'/f'{key}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
    # Independently rebuild history categories from public events; hidden draws are irrelevant.
    from history import fractions,RIVER_INDICES
    manual=np.zeros((8,3,34,6),np.float32)
    for i,stream in enumerate(public['events']):
        for seat in range(1,4):
            discards=[e for e in stream if e[0]==seat and e[1]==3]
            if not discards:continue
            last=max(int(e[5]) for e in discards)
            for e in discards:
                age=last-int(e[5]);bucket=(0 if age<=2 else 1 if age<=5 else 2)*2+(int(e[3])&1)
                manual[i,seat-1,int(e[2])-1,bucket]+=1
    totals=manual.sum(-1,keepdims=True);manual=np.divide(manual,totals,out=np.full_like(manual,1/6),where=totals>0)
    for k in range(34):
        for j,offset in enumerate((-2,-1,0,1,2)):
            other=k+offset;valid=offset==0 or k<27 and 0<=other<27 and k//9==other//9
            expected_h=manual[:,:,other] if valid else np.full((8,3,6),1/6)
            assert np.allclose(f['h'][:,:,k,j],expected_h)
    changed=public['events'].copy();hidden=(changed[:,:,1]==2)&np.isin(changed[:,:,0],[1,2,3]);changed[:,:,2][hidden]=33;changed[:,:,3][hidden]=3
    assert np.array_equal(fractions(changed),f['h'])
    # D ignores nonconstant query fields; uniform history categories restore the C-form head.
    for c in run.NAMES:
        m=make_model(c,run.SEEDS[0]);m({k:tf.constant(v) for k,v in f.items()});m.load_weights(OUT/'models'/c/str(run.SEEDS[0])/'best.weights.h5')
        q=f['q'].copy();q[...,1:]+=.5
        a=m.attention(tf.constant(f['q'])).numpy();b=m.attention(tf.constant(q)).numpy()
        if c=='D':assert np.allclose(a,b)
        assert np.allclose(a.sum(-1),6,atol=1e-5) and np.all(a>0)
        sample={k:tf.constant(v) for k,v in f.items()};sample['h']=tf.fill(tf.shape(sample['h']),tf.constant(1/6,tf.float32))
        uniform=m(sample).numpy();m.history_kernel.assign(tf.zeros_like(m.history_kernel));assert np.allclose(uniform,m({k:tf.constant(v) for k,v in f.items()}).numpy(),atol=1e-6)
    require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    assert not list(OUT.rglob('*.tmp'))
    save(OUT/'integrity.json',dict(complete=True,verification_source_sha256=sha(Path(__file__)),excluded_prior_games=len(selected['excluded_ids']),fresh_test_games=200,
        test_positions=len(ids),trained_models=6,frozen_abc_models=9,probability_sets=19,decoded_prediction_sets=38,data_splits_and_payloads_disjoint=True,
        same_train_and_development_as_prior=True,test_labels_after_selection=True,size_limit_violations=0,shared_remaining_and_0_to_4_valid=True,
        both_decoders_recomputed=True,model_expected_overlap_not_lower=True,metrics_confusions_strata_cluster_intervals_recomputed=True,
        public_inputs_without_teacher=True,opponent_draws_hidden=True,initial_weights_identical_per_seed=True,
        public_history_categories_independently_recomputed=True,hidden_draws_do_not_affect_history=True,
        D_ignores_nonconstant_query_fields=True,uniform_history_recovers_C_form=True,frozen_abc_exports_reproduced=True,
        masked_features_have_no_effect=active_parity,predictions_match_weights_and_exports=True,seed_means_not_ensembles=True,independent_test_games=200,
        production_unchanged=True,previous_studies_unchanged=True,prediction_hashes=hashes,tensorflow=tf.__version__,numpy=np.__version__))
    print('D/E independent verification passed:',len(ids),'positions, 6 new models, 38 decoded prediction sets; violations=0',flush=True)

if __name__=='__main__':main()
