"""Score fixed weights on fresh final games; no model selection here."""
import os,time,csv
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
from common_new import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

def predict(path,f):
    path=Path(path)
    key=(path.parent.parent.name+'_'+path.parent.name) if path.is_relative_to(OUT/'models') else ('previous_cnn_'+path.parent.name)
    cached=OUT/'predictions'/(key+'.npz')
    if cached.exists():
        with np.load(cached) as z:p=z['p']
        auxfile=OUT/'predictions'/(key+'_aux.npz');aux={}
        if auxfile.exists():
            with np.load(auxfile) as z:aux={k:z[k] for k in z.files if k!='game_metrics'}
        return p,aux,0.
    fn=tf.saved_model.load(str(path)).signatures['serving_default']
    start=time.perf_counter();chunks={}
    for i in range(0,len(f['base']),256):
        outputs=fn(public_features=tf.constant(f['t'][i:i+256]),public_log_prior=tf.constant(f['prior'][i:i+256]),frozen_probabilities=tf.constant(f['base'][i:i+256]))
        for key,value in outputs.items():chunks.setdefault(key,[]).append(value.numpy())
    all_outputs={k:np.concatenate(v) for k,v in chunks.items()}
    return all_outputs.pop('count_probabilities'),all_outputs,time.perf_counter()-start

def main():
    frozen=read(OUT/'models_frozen.json')
    assert sha(OUT/'protocol.json')==frozen['protocol_sha256']
    for path,digest in frozen['export_hashes'].items():assert sha(OUT/path)==digest
    assert (OUT/'final_prepared.json').exists()
    evaluation=read(OUT/'evaluation_frozen.json');assert evaluation['score_sha256']==sha(OUT/'score.py')
    old=legacy();data=load_public_role('final');f=load_features('final')
    from shape_labels import derive,CLASSES
    teachers=derive(data['y'],data['x'],old.quick.FEATURES)
    with (OUT/'final_teachers.npz').open('wb') as stream:np.savez_compressed(stream,targets=teachers);stream.flush();os.fsync(stream.fileno())
    ng=50;groups=data['game'];assert set(groups.tolist())==set(range(ng))
    n=len(groups);rows={};strata={};counts={};latency={};aux_rows={}
    pred_dir=OUT/'predictions';pred_dir.mkdir(exist_ok=True)
    def score(key,p,infer_seconds,aux=None):
        cached=pred_dir/(key+'.npz')
        if cached.exists():
            with np.load(cached) as z:
                rows[key]=z['game_metrics'];strata[key]=z['stratum_metrics'];counts[key]=z['count_confusion']
            auxfile=pred_dir/(key+'_aux.npz')
            if auxfile.exists():
                with np.load(auxfile) as z:aux_rows[key]=z['game_metrics']
            latency[key]=dict(restored_from_durable_cache=True)
            status('score_restored',model=key)
            return
        start=time.perf_counter()
        hands,r,s=old.evaluate_one(p,data,groups,ng)
        latency[key]=dict(correction_batch_seconds=infer_seconds,allocation_and_metrics_seconds=time.perf_counter()-start,positions=n)
        assert np.array_equal(hands.sum(-1),data['extra'][:,:3])
        assert np.all(hands.sum(1)<=data['x'][:,-35:-1]) and np.all((hands>=0)&(hands<=4))
        assert np.all(p[f['prior']<=-1e8]==0)
        cm=np.zeros((ng,5,5),np.int64)
        for gi in range(ng):
            ix=groups==gi
            np.add.at(cm[gi],(data['y'][ix].reshape(-1),hands[ix].reshape(-1)),1)
        if aux:
            ar=np.zeros((ng,4,4),float)
            for ti,name in enumerate(('current_shanten_probabilities','pair_kind_probabilities','triplet_kind_probabilities','quad_kind_probabilities')):
                prob=aux[name];target=teachers[:,:,ti]
                assert prob.shape==(n,3,CLASSES[ti]) and np.allclose(prob.sum(-1),1,atol=1e-6)
                correct=prob.argmax(-1)==target
                nll=-np.log(np.maximum(np.take_along_axis(prob,target[...,None],-1)[...,0],1e-10))
                ae=np.abs((prob*np.arange(CLASSES[ti])).sum(-1)-target)
                for gi in range(ng):
                    use=groups==gi;ar[gi,ti]=[correct[use].sum(),use.sum()*3,nll[use].sum(),ae[use].sum()]
            aux_rows[key]=ar
            with (pred_dir/(key+'_aux.npz')).open('wb') as stream:np.savez_compressed(stream,**aux,game_metrics=ar);stream.flush();os.fsync(stream.fileno())
        with (pred_dir/(key+'.npz')).open('wb') as out:
            np.savez_compressed(out,p=p,hands=hands,game_metrics=r,stratum_metrics=s,count_confusion=cm);out.flush();os.fsync(out.fileno())
        rows[key]=r;strata[key]=s;counts[key]=cm
        status('scored',model=key,matches=float(r[:,0].sum()/r[:,1].sum()))
    score('frozen_base',f['base'],0.)
    for config in NAMES:
        for seed in SEEDS:
            key=f'{config}_{seed}';p,aux,seconds=predict(OUT/'models'/config/str(seed)/'saved_model',f);score(key,p,seconds,aux)
    for seed in SEEDS:
        key=f'previous_cnn_{seed}';p,aux,seconds=predict(OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/str(seed)/'saved_model',f);score(key,p,seconds)
    w=np.random.default_rng(SEED+100).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
    def metric(a,b):
        if b.sum()==0:return dict(value=None,ci95=[None,None])
        den=w@b;boot=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        return dict(value=float(a.sum()/b.sum()),ci95=np.nanpercentile(boot,[2.5,97.5]).tolist())
    def summarize(r,s,cm):
        ans=dict(matches=metric(r[:,0],r[:,1]),match_fraction=metric(r[:,0],r[:,5]),count_nll=metric(r[:,2],r[:,3]),expected_count_mae=metric(r[:,4],r[:,3]),complete_hand_accuracy=metric(r[:,6],r[:,1]),over_size_count=int(r[:,7].sum()),strata={},counts={})
        for si,name in enumerate(old.STRATA):
            a=s[:,si];ans['strata'][name]=dict(hands=int(a[:,1].sum()),matches=metric(a[:,0],a[:,1]),match_fraction=metric(a[:,0],a[:,2]))
        for k in range(5):
            ans['counts'][str(k)]=dict(true_cells=int(cm[:,k,:].sum()),exact_recall=metric(cm[:,k,k],cm[:,k,:].sum(-1)),exact_precision=metric(cm[:,k,k],cm[:,:,k].sum(-1)))
        return ans
    values={};result=dict(test_games=ng,positions=n,opponent_hands=n*3,additional_training_games=100,development_games=100,frozen_backbone_games=2000,seeds=list(SEEDS),models={},references={},fits=frozen['fits'],selected_on_development=frozen['selected'],latency=latency,uncertainty='10000 paired whole-game bootstrap; conditional on 3 executed seeds; mean metrics, no probability ensembling')
    for c in NAMES:
        keys=[f'{c}_{seed}' for seed in SEEDS];r=np.mean([rows[k] for k in keys],0);s=np.mean([strata[k] for k in keys],0);cm=np.mean([counts[k] for k in keys],0)
        values[c]=r;m=summarize(r,s,cm)
        m.update(name=NAMES[c],parameters=5428,epochs=25,per_seed_matches=[float(rows[k][:,0].sum()/rows[k][:,1].sum()) for k in keys])
        result['models'][c]=m
    keys=[f'previous_cnn_{seed}' for seed in SEEDS]
    r=np.mean([rows[k] for k in keys],0);values['previous_cnn']=r
    result['references']['previous_cnn']=summarize(r,np.mean([strata[k] for k in keys],0),np.mean([counts[k] for k in keys],0))
    values['frozen_base']=rows['frozen_base']
    result['references']['frozen_base']=summarize(rows['frozen_base'],strata['frozen_base'],counts['frozen_base'])
    den=values['hand'][:,1]
    def contrast(a,b,family=1):
        d=values[a][:,0]-values[b][:,0];boot=(w@d)/(w@den)
        return dict(value=float(d.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),simultaneous95=np.percentile(boot,[.025/family*100,(1-.025/family)*100]).tolist())
    result['primary_contrasts']={f'{a}_minus_{b}':contrast(a,b,3) for a,b in [('progress','hand'),('shape','hand'),('both','hand')]}
    result['secondary_contrasts']={f'{a}_minus_{b}':contrast(a,b) for a,b in [('both','progress'),('both','shape')]}
    interaction=values['both'][:,0]-values['progress'][:,0]-values['shape'][:,0]+values['hand'][:,0]
    result['interaction_exploratory']=dict(value=float(interaction.sum()/den.sum()),ci95=np.percentile((w@interaction)/(w@den),[2.5,97.5]).tolist())
    result['vs_previous_cnn']={c:contrast(c,'previous_cnn',4) for c in NAMES}
    choice=frozen['selected'];k=f"{choice['config']}_{choice['seed']}"
    result['selected_actual_model']=dict(**choice,metrics=summarize(rows[k],strata[k],counts[k]))
    result['auxiliary_prediction_metrics']={}
    for config in NAMES:
        ar=np.mean([aux_rows[f'{config}_{seed}'] for seed in SEEDS],0)
        task_names=('current_shanten','kinds_at_least2','kinds_at_least3','kinds_equal4')
        result['auxiliary_prediction_metrics'][config]={}
        for ti,name in enumerate(task_names):
            enabled=(ti==0 and config in ('progress','both')) or (ti>0 and config in ('shape','both'))
            result['auxiliary_prediction_metrics'][config][name]=dict(trained=enabled,accuracy=metric(ar[:,ti,0],ar[:,ti,1]),nll=metric(ar[:,ti,2],ar[:,ti,1]),expected_value_mae=metric(ar[:,ti,3],ar[:,ti,1]))
    training_teachers=np.load(OUT/'train_teachers.npz')['targets']
    result['teacher_frequency_baselines']={}
    result['final_teacher_histograms']={}
    for ti,(name,c) in enumerate(zip(('current_shanten','kinds_at_least2','kinds_at_least3','kinds_equal4'),CLASSES)):
        histogram=np.bincount(training_teachers[:,:,ti].reshape(-1),minlength=c)
        prior=(histogram+.5)/(histogram.sum()+.5*c);majority=int(histogram.argmax())
        target=teachers[:,:,ti];gr=np.zeros((ng,4),float)
        for gi in range(ng):
            t=target[groups==gi]
            gr[gi]=[(t==majority).sum(),t.size,-np.log(prior[t]).sum(),np.abs(np.sum(prior*np.arange(c))-t).sum()]
        result['teacher_frequency_baselines'][name]=dict(majority_class=majority,training_class_prior=prior.tolist(),accuracy=metric(gr[:,0],gr[:,1]),nll=metric(gr[:,2],gr[:,1]),expected_value_mae=metric(gr[:,3],gr[:,1]))
        result['final_teacher_histograms'][name]=np.bincount(target.reshape(-1),minlength=c).tolist()
    result['final_rank_by_point_estimate']=sorted(NAMES,key=lambda c:result['models'][c]['matches']['value'],reverse=True)
    assert baseline_hashes()==read(OUT/'datasets.json')['baseline_hashes'],'Production changed'
    result['production_hashes_unchanged']=True;result['elapsed_seconds_at_scoring']=time.time()-START
    save(OUT/'results.json',result);status('analysis_complete',elapsed=time.time()-START)

if __name__=='__main__':main()
