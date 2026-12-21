"""Resumable fixed-policy evaluation, one durable game at a time."""
import os,time
from common_new import *
from beam import load_body,make_search,encode,tf
from evaluate import temperature
from pifw_overlap_allocation import allocate_max_expected_overlap

METHODS=tuple(NAMES)+('cnn_reference',)
def summarize():
    split=read(OUT/'datasets.json');ng=len(split['final']);rows={k:[] for k in METHODS};strata={k:[] for k in METHODS};latency={k:[] for k in METHODS};counts={k:[] for k in METHODS};unique={}
    for g in split['final']:
        with np.load(OUT/'predictions'/(g['game_id']+'.npz')) as z:
            for k in METHODS:
                rows[k].append(z[k+'_metrics']);strata[k].append(z[k+'_strata']);latency[k].append(z[k+'_seconds']);counts[k].append(z[k+'_counts'])
    rows={k:np.asarray(v) for k,v in rows.items()};w=np.random.default_rng(SEED+100).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
    def metric(a,b):
        if b.sum()==0:return dict(value=None,ci95=[None,None])
        den=w@b;boot=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        return dict(value=float(a.sum()/b.sum()),ci95=np.nanpercentile(boot,[2.5,97.5]).tolist())
    result=dict(games=ng,positions=int(rows['allocation'][:,5].sum()),opponent_hands=int(rows['allocation'][:,1].sum()),methods={},primary_contrasts={},secondary_width_contrasts={},no_training=True,uncertainty='10000 paired whole-game bootstrap conditional on fixed model, family3 for primary comparisons',scope=read(OUT/'protocol.json')['scope'])
    old=legacy()
    for k,r in rows.items():
        s=np.asarray(strata[k]);cm=np.asarray(counts[k]);secs=np.asarray(latency[k])
        m=dict(name=NAMES.get(k,'従来CNNの配分・固定参照'),matches=metric(r[:,0],r[:,1]),match_fraction=metric(r[:,0],r[:,2]),complete_hand_accuracy=metric(r[:,3],r[:,1]),strata={},counts={},batch_seconds_per_position=metric(secs,r[:,5]),total_seconds=float(secs.sum()))
        for si,name in enumerate(old.STRATA):m['strata'][name]=dict(hands=int(s[:,si,1].sum()),matches=metric(s[:,si,0],s[:,si,1]),match_fraction=metric(s[:,si,0],s[:,si,2]))
        for c in range(5):m['counts'][str(c)]=dict(true_cells=int(cm[:,c,:].sum()),correct=int(cm[:,c,c].sum()),exact_recall=metric(cm[:,c,c],cm[:,c,:].sum(-1)))
        result['methods'][k]=m
    def contrast(a,b,family=1):
        den=rows[b][:,1];d=rows[a][:,0]-rows[b][:,0];boot=(w@d)/(w@den)
        return dict(value=float(d.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),simultaneous95=np.percentile(boot,[.025/family*100,(1-.025/family)*100]).tolist())
    for k in ('beam1','beam4','beam8'):result['primary_contrasts'][k+'_minus_allocation']=contrast(k,'allocation',3)
    for a,b in [('beam4','beam1'),('beam8','beam1'),('beam8','beam4')]:result['secondary_width_contrasts'][a+'_minus_'+b]=contrast(a,b,3)
    result['vs_cnn_reference']={k:contrast(k,'cnn_reference',4) for k in NAMES}
    result['elapsed_seconds_at_scoring']=time.time()-START
    save(OUT/'results.json',result);status('analysis_complete')
def main():
    frozen=read(OUT/'models_frozen.json');assert sha(OUT/'score.py')==frozen['score_sha256']
    assert sha(OUT/'protocol.json')==frozen['protocol_sha256']
    assert sha(OLD/'models/history_joint/best.weights.h5')==frozen['weights_sha256']
    for p,h in read(OUT/'protocol.json')['sources'].items():assert sha(ROOT/p)==h
    split=read(OUT/'datasets.json');data=load_public_role('final');features=load_features('final');old=legacy()
    model=load_body();searches={k:make_search(model,k) for k in (1,4,8)}
    ref=tf.saved_model.load(str(OUT.parent/'quick_rank_cnn100/models/rank_cnn24/2026121302/saved_model')).signatures['serving_default']
    pred=OUT/'predictions';pred.mkdir(exist_ok=True)
    warm_started=time.perf_counter()
    with np.load(OUT.parent/'quick_local_global100_20261220/development_public.npz') as z: warm={k:z[k][:1] for k in ('x','extra','events')}
    wh=encode(model,warm['x'],warm['extra'],warm['events'])
    for search in searches.values(): search(wh,tf.constant(warm['x'][:,-35:-1],tf.float32),tf.constant(warm['extra'][:,:3],tf.float32))
    save(OUT/'runtime_setup.json',dict(warmup_seconds=time.perf_counter()-warm_started,latency_excludes_graph_compilation=True))
    for gi,g in enumerate(split['final']):
        path=pred/(g['game_id']+'.npz');meta=path.with_suffix('.json')
        if path.exists() and meta.exists():
            assert sha(path)==read(meta)['sha256'];continue
        assert remaining()>420,'Reserve reporting time'
        use=data['game']==gi;d={k:v[use] for k,v in data.items()};n=len(d['x']);pack={}
        t=time.perf_counter();h=encode(model,d['x'],d['extra'],d['events']);h.numpy();encoding=time.perf_counter()-t
        t=time.perf_counter();p=model.outputs_from_context(h,tf.constant(d['x'],tf.float32),tf.constant(d['extra'],tf.float32))['probabilities'].numpy()
        p=temperature(p,read(OUT/'protocol.json')['temperature']);marginal_seconds=time.perf_counter()-t
        assert np.allclose(p,features['base'][use],atol=2e-6)
        sizes=d['extra'][:,:3].astype(int);remaining_copies=d['x'][:,-35:-1].astype(int)
        def allocate(prob):return np.asarray([allocate_max_expected_overlap(prob[i],remaining_copies[i],sizes[i])[0] for i in range(n)],np.uint8)
        t=time.perf_counter();hands=allocate(p);base_seconds=encoding+marginal_seconds+time.perf_counter()-t
        hypotheses=dict(allocation=hands);seconds=dict(allocation=base_seconds)
        for width,search in searches.items():
            t=time.perf_counter();candidates,scores=search(h,tf.constant(remaining_copies,tf.float32),tf.constant(sizes,tf.float32));candidates=candidates.numpy();scores=scores.numpy()
            seconds['beam'+str(width)]=encoding+time.perf_counter()-t
            assert np.array_equal(candidates.sum(-1),np.broadcast_to(sizes[:,None],candidates.shape[:3]))
            assert np.all(candidates.sum(2)<=remaining_copies[:,None])
            assert np.isfinite(scores[:,0]).all()
            hypotheses['beam'+str(width)]=candidates[:,0].astype(np.uint8)
            pack['beam'+str(width)+'_candidates']=candidates.astype(np.uint8);pack['beam'+str(width)+'_scores']=scores
        t=time.perf_counter();rp=ref(public_features=tf.constant(features['t'][use]),public_log_prior=tf.constant(features['prior'][use]),frozen_probabilities=tf.constant(features['base'][use]))['count_probabilities'].numpy()
        hypotheses['cnn_reference']=allocate(rp);seconds['cnn_reference']=encoding+marginal_seconds+time.perf_counter()-t
        masks=old.stratum_masks(d)
        for key,hands in hypotheses.items():
            assert np.array_equal(hands.sum(-1),sizes) and np.all(hands<=4) and np.all(hands.sum(1)<=remaining_copies)
            match=np.minimum(hands,d['y']).sum(-1);exact=(hands==d['y']).all(-1)
            pack[key+'_hands']=hands;pack[key+'_metrics']=np.array([match.sum(),n*3,sizes.sum(),exact.sum(),0,n],float);pack[key+'_seconds']=seconds[key]
            pack[key+'_strata']=np.array([[match[mask].sum(),mask.sum(),sizes[mask].sum(),exact[mask].sum()] for mask in masks.values()],float)
            cm=np.zeros((5,5),np.int64);np.add.at(cm,(d['y'].reshape(-1),hands.reshape(-1)),1);pack[key+'_counts']=cm
        with path.open('wb') as out:np.savez_compressed(out,**pack);out.flush();os.fsync(out.fileno())
        save(meta,dict(sha256=sha(path),positions=n,encoding_seconds=encoding,scoring_protocol_sha256=frozen['protocol_sha256']))
        if (gi+1)%5==0:status('games_scored',games=gi+1,total=50)
    assert baseline_hashes()==split['baseline_hashes']
    assert sha(OLD/'models/history_joint/best.weights.h5')==frozen['weights_sha256']
    summarize()
if __name__=='__main__':main()
