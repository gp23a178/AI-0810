"""Recompute held-out scores and audit physical constraints, causality and exports."""
from pathlib import Path
import importlib.util
import hashlib
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sequential_audit_run',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline

def main():
    done=read(OUT/'completion.json');protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json');r=read(OUT/'results.json')
    assert done['complete'] and done['within_one_hour'] and done['new_models']==9
    assert done['source_sha256']==protocol['source_sha256']==sha(OUT/'run.py')
    assert done['report_sha256']==sha(OUT/'比較結果.txt') and done['results_sha256']==sha(OUT/'results.json')
    assert selection['protocol_sha256']==sha(OUT/'protocol.json') and not selection['final_labels_opened']
    pre=read(OUT/'preflight.json');assert pre['passed'] and pre['source_sha256']==sha(OUT/'run.py')
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    for seed in run.SEEDS:assert sha(run.PREVIOUS/'models/rank_cnn24'/str(seed)/'best.weights.h5')==selection['cnn_weights'][str(seed)]
    assert sha(run.quick.OLD/'models/history_joint/best.weights.h5')==selection['base_weights_sha256']
    selected=read(OUT/'test_selection.json');assert sha(OUT/'test_selection.json')==protocol['test_selection_sha256']
    train={g['game_id'] for g in protocol['train']};dev={g['game_id'] for g in protocol['development']};test={g['game_id'] for g in selected['games']}
    assert len(train)==len(dev)==len(test)==100 and not(train&dev or train&test or dev&test)
    assert len(selected['excluded_ids'])>=4708 and not test&set(selected['excluded_ids'])
    assert selected['historical_payloads_checked']==len(selected['excluded_ids']) and len({g['xml_sha256'] for g in selected['games']})==100
    old=read(run.PREVIOUS/'protocol.json');assert protocol['train']==old['train'] and protocol['development']==old['development']
    assert protocol['training_position_seed']==old['training_position_seed']
    assert min(p.stat().st_mtime_ns for p in (OUT/'test_data').glob('*.npz')) >= (OUT/'model_selection.json').stat().st_mtime_ns
    index=read(OUT/'test_index.json')['games'];chunks={k:[] for k in ('x','extra','events','y')};ids=[];states={}
    for gi,g in enumerate(index):
        path=OUT/'test_data'/(g['game_id']+'.npz');meta=read(path.with_suffix('.json'));assert sha(path)==meta['npz_sha256']==g['npz_sha256'] and meta['label_version']==4
        with np.load(path) as d:
            e=d['events'];hidden=(e[:,:,1]==2)&np.isin(e[:,:,0],[1,2,3])
            assert np.all(e[:,:,2][hidden]==0) and np.all(e[:,:,3][hidden]==0)
            assert np.array_equal(d['y'].sum(-1),d['extra'][:,:3])
            for k in chunks:chunks[k].append(d[k])
            ids.extend([gi]*len(e));states[g['game_id']]=d['state_index']
    data={k:np.concatenate(v) for k,v in chunks.items()};ids=np.asarray(ids);sizes=data['extra'][:,:3].astype(int)
    assert r['test_games']==100 and r['positions']==len(ids) and r['opponent_hands']==3*len(ids) and len(r['fits'])==12
    prior=run.quick.prior(data['x'],data['extra']);single={};sub={};hashes={};masks=run.cnn.stratum_masks(data)
    for key in ['base','previous_cnn']+[f'{c}_{s}' for s in run.SEEDS for c in run.NAMES]:
        path=OUT/'predictions'/f'{key}.npz';hashes[str(path.relative_to(OUT))]=sha(path)
        with np.load(path) as d:
            p,h,rows,strata=d['p'],d['hands'],d['game_metrics'],d['stratum_metrics']
            assert p.shape==(len(ids),3,34,5) and np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(-1),1,atol=1e-6)
            assert np.all(p[prior<-1e8]<1e-8) and np.any(p[...,4][prior[...,4]>-1e8]>0)
            assert np.array_equal(h.sum(-1),sizes) and np.all(h<=4) and np.all(h.sum(1)<=data['x'][:,-35:-1])
            matches=np.minimum(h,data['y']).sum(-1);exact=(h==data['y']).all(-1)
            nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
            mae=np.abs((p*np.arange(5)).sum(-1)-data['y']).sum((1,2))
            for gi in range(100):
                use=ids==gi;assert np.allclose(rows[gi],[matches[use].sum(),use.sum()*3,nll[use].sum(),use.sum()*102,mae[use].sum(),sizes[use].sum(),exact[use].sum(),0],atol=1e-3)
                for si,name in enumerate(run.STRATA):
                    m=masks[name]&use[:,None];assert np.allclose(strata[gi,si],[matches[m].sum(),m.sum(),sizes[m].sum(),exact[m].sum()])
            single[key]=rows;sub[key]=strata
    values={c:np.mean([single[f'{c}_{s}'] for s in run.SEEDS],0) for c in run.NAMES}
    w=np.random.default_rng(run.SEED+100).multinomial(100,[.01]*100,size=10000).astype(float)
    def check(a,b,m):
        assert np.isclose(a.sum()/b.sum(),m['value']);den=w@b;v=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        assert np.allclose(np.nanpercentile(v,[2.5,97.5]),m['ci95'])
    for c,v in values.items():
        m=r['models'][c]
        for j,k,metric in [(0,1,'matches'),(0,5,'match_fraction'),(6,1,'complete_hand_accuracy'),(2,3,'nll'),(4,3,'mae')]:check(v[:,j],v[:,k],m[metric])
        ss=np.mean([sub[f'{c}_{s}'] for s in run.SEEDS],0)
        for si,name in enumerate(run.STRATA):
            a=ss[:,si];assert m['strata'][name]['hands']==a[:,1].sum()
            if a[:,1].sum():check(a[:,0],a[:,1],m['strata'][name]['matches']);check(a[:,0],a[:,2],m['strata'][name]['match_fraction'])
        assert m['over_size_count']==0
    den=values['cnn'][:,1]
    for key,(a,b) in run.CONTRASTS.items():
        d=values[a][:,0]-values[b][:,0];m=r['primary_contrasts'][key];boot=(w@d)/(w@den)
        assert np.isclose(d.sum()/den.sum(),m['value']) and np.allclose(np.percentile(boot,[2.5,97.5]),m['ci95'])
        assert np.allclose(np.percentile(boot,[100*.025/3,100*(1-.025/3)]),m['simultaneous95'])
    for c in run.NAMES:
        d=values[c][:,0]-single['previous_cnn'][:,0];m=r['vs_previous_cnn'][c]
        assert np.isclose(d.sum()/den.sum(),m['value']) and np.allclose(np.percentile((w@d)/(w@den),[100*.025/4,100*(1-.025/4)]),m['simultaneous95'])
    expected=dict(config='sequential',seed=min(run.SEEDS,key=lambda s:r['fits'][f'sequential_{s}']['development_nll']))
    assert selection['chosen']==r['selected_on_development']==expected
    # All 300 game caches: physical worlds and selection positions, independently of labels.
    candidate_hashes={};first_train=None;first_train_c=None
    for role,source_role in [('training','calibration'),('development','threshold'),('final',None)]:
        ci=read(OUT/f'{role}_candidate_index.json');offset=0
        if source_role:
            public,index_role=run.quick.load_existing(source_role);specs=run.existing_specs(source_role,index_role)
        else:public=data;index_role=index;specs=[(g,states[g['game_id']]) for g in selected['games']]
        for g,src,(game,st) in zip(ci['games'],index_role,specs):
            assert g['game_id']==src['game_id']==game['game_id'];n=g['positions'];path=OUT/'candidate_data'/role/(g['game_id']+'.npz')
            assert sha(path)==g['npz_sha256']==read(path.with_suffix('.json'))['npz_sha256'];candidate_hashes[str(path.relative_to(OUT))]=sha(path)
            with np.load(path) as d:
                assert set(d.files)=={'states','independent','sequential'} and np.array_equal(d['states'],st)
                rem=public['x'][offset:offset+n,-35:-1];sz=public['extra'][offset:offset+n,:3]
                for mode in ('independent','sequential'):
                    c=d[mode];assert c.shape==(3,n,128,3,34) and c.dtype==np.uint8 and np.all(c<=4)
                    assert np.array_equal(c.sum(-1),np.broadcast_to(sz[None,:,None,:],c.shape[:-1]))
                    assert np.all(c.sum(3)<=rem[None,:,None,:])
                if role=='training' and first_train is None:
                    first_train=(game,st,rem.astype(int),sz.astype(int),{k:v[offset:offset+n].copy() for k,v in public.items() if isinstance(v,np.ndarray) and len(v)==len(public['x'])})
                    first_train_c={mode:d[mode].copy() for mode in ('independent','sequential')}
            offset+=n
        assert offset==len(public['x']) and len(ci['games'])==100
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    from fusion_model import Fusion
    game,st,rem,sz,tdata=first_train
    # Fresh frozen-CNN predictions and exact candidate replay: audit construction, then poison future inputs.
    backbone=tf.saved_model.load(str(run.quick.OLD/'models/history_joint/saved_model'))
    from evaluate import public_forward,temperature
    tdata['base']=temperature(public_forward(backbone,'history_joint',tdata['x'],tdata['extra'],tdata['events'])['p'],selection['base_temperature'])
    prob=run.cnn_predictions(tdata)
    replay,stats=run.game_candidates(game,st,rem,sz,prob,run.SEEDS)
    for mode in replay:assert np.array_equal(replay[mode],first_train_c[mode])
    poisoned=prob.copy();cut=len(st)//2;poisoned[:,cut:]=np.roll(poisoned[:,cut:],1,axis=-1)
    replay2,_=run.game_candidates(game,st,rem,sz,poisoned,run.SEEDS)
    for mode in replay:assert np.array_equal(replay[mode][:,:cut],replay2[mode][:,:cut])
    # Sanitation must never read another player's hand field, even internally reconstructed rows.
    import paifu_csv_henkan as converter
    import xml.etree.ElementTree as ET
    from pifw_ron_arrow_audit import xml_bytes
    from particles import public_stream
    observer=int.from_bytes(hashlib.sha256(f'2026120901:{game["game_id"]}'.encode()).digest()[:8],'big')%4
    original=converter.snapshots
    class Guard(dict):
        def __getitem__(self,key):
            if '_hand_' in key:assert key.startswith(f'p{observer}_hand_'),key
            return super().__getitem__(key)
    def guarded(*a,**kw):
        for row in original(*a,**kw):yield Guard(row)
    converter.snapshots=guarded
    try:
        for event in public_stream(ET.fromstring(xml_bytes(game)),observer):
            if event['action']==1 and event['actor']!=observer:assert event['tile']==-1
    finally:converter.snapshots=original
    # Each of nine exports matches its weights and saved held-out predictions.
    sample={k:v[:8] for k,v in data.items()};
    with np.load(OUT/'predictions/base.npz') as d:sample['base']=d['p'][:8]
    pcnn=np.stack([np.load(OUT/'predictions'/f'cnn_{s}.npz')['p'][:8] for s in run.SEEDS])
    first=selected['games'][0]['game_id']
    with np.load(OUT/'candidate_data/final'/(first+'.npz')) as d:sc={m:d[m][:,:8] for m in ('independent','sequential')}
    assert len(sample['x'])==8
    for si,seed in enumerate(run.SEEDS):
        for mode in run.TRAINED:
            key=f'{mode}_{seed}';directory=OUT/'models'/mode/str(seed);info=read(directory/'complete.json')
            assert sha(directory/'best.weights.h5')==info['weights_sha256']==selection['weights'][key]
            assert info['trainable_parameters']==9 and info['parameters']==4262 and info['epochs']<=25
            f=run.input_features(mode,si,sample,pcnn,sc);model=Fusion(mode);inputs={k:tf.constant(v) for k,v in f.items()};model(inputs);model.load_weights(directory/'best.weights.h5')
            assert model.count_params()==9
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            assert set(fn.structured_input_signature[1])=={'cnn_probabilities','public_context','candidate_counts','candidate_scores'}
            actual=fn(cnn_probabilities=inputs['cnn'],public_context=inputs['context'],candidate_counts=inputs['counts'],candidate_scores=inputs['scores'])['count_probabilities'].numpy()
            assert np.allclose(actual,tf.exp(model(inputs)).numpy(),atol=1e-6)
            with np.load(OUT/'predictions'/f'{key}.npz') as d:assert np.allclose(actual,d['p'][:8],atol=1e-6)
    require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
    for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
    assert not list(OUT.rglob('*.tmp'))
    save(OUT/'integrity.json',dict(complete=True,verification_source_sha256=sha(Path(__file__)),excluded_prior_games=len(selected['excluded_ids']),fresh_test_games=100,
        test_positions=len(ids),new_models=9,frozen_cnn_models=3,prediction_sets=len(single),candidate_caches=300,particles=128,
        data_splits_and_payloads_disjoint=True,same_train_and_development_as_cnn=True,test_labels_after_selection=True,
        size_limit_violations=0,all_candidates_exact_public_size=True,counts_0_to_4_and_shared_remaining_valid=True,
        metrics_and_game_cluster_intervals_recomputed=True,candidate_replay_exact=True,future_cnn_causality=True,opponent_private_hand_access_guarded=True,
        public_inputs_without_teacher=True,opponent_draws_hidden=True,predictions_match_exports_and_weights=True,
        seed_means_not_ensembles=True,independent_test_games=100,production_unchanged=True,previous_studies_unchanged=True,
        prediction_hashes=hashes,candidate_hashes=candidate_hashes,tensorflow=tf.__version__,numpy=np.__version__))
    print('Sequential candidate audit passed:',len(ids),'positions,',len(single),'prediction sets, 300 candidate caches; size violations=0',flush=True)

if __name__=='__main__':main()
