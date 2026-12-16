"""Resume interrupted final evaluation; frozen weights/selection/source stay untouched."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util,os,time
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sequential_resume_source',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline
from evaluate import public_forward,temperature
START=time.time()

def main():
    import fcntl
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json')
        assert sha(OUT/'run.py')==protocol['source_sha256']
        assert sha(OUT/'protocol.json')==selection['protocol_sha256']
        assert sha(OUT/'test_selection.json')==protocol['test_selection_sha256']
        for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
        for seed,h in selection['cnn_weights'].items():assert sha(run.PREVIOUS/'models/rank_cnn24'/seed/'best.weights.h5')==h
        for mode in run.TRAINED:
            for seed in run.SEEDS:
                path=OUT/'models'/mode/str(seed)/'best.weights.h5'
                assert sha(path)==selection['weights'][f'{mode}_{seed}']==read(path.parent/'complete.json')['weights_sha256']
        require_baseline()
        if not (OUT/'resumption.json').exists():
            # Files existing before this resumption, excluding its newly authored source.
            prior_paths=[p for p in OUT.rglob('*') if p.is_file() and p.name!='resume.py']
            end=max(p.stat().st_mtime for p in prior_paths)
            save(OUT/'resumption.json',dict(resume_start_utc=datetime.fromtimestamp(START,timezone.utc).isoformat(),
                original_task_start_utc=protocol['task_start_utc'],prior_last_artifact_utc=datetime.fromtimestamp(end,timezone.utc).isoformat(),
                prior_active_seconds=end-datetime.fromisoformat(protocol['task_start_utc']).timestamp(),
                interpretation='prior active duration estimated through last artifact; interruption gap excluded only from active time, never from wall time',
                resume_source_sha256=sha(Path(__file__)),frozen_selection_sha256=sha(OUT/'model_selection.json'),
                fixed_weights_preserved=True,additional_training=False,existing_final_candidate_caches=len(list((OUT/'candidate_data/final').glob('*.npz')))))
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
        from fusion_model import Fusion
        run.status('resume_verify_and_load')
        dev,_=run.quick.load_existing('threshold');dev_prob=run.cnn_predictions(dev);fits={}
        for si,seed in enumerate(run.SEEDS):
            old=read(run.PREVIOUS/'models/rank_cnn24'/str(seed)/'complete.json')
            nll=float(-np.log(np.maximum(np.take_along_axis(dev_prob[si],dev['y'][...,None],-1)[...,0],1e-10)).mean())
            fits[f'cnn_{seed}']=dict(config='cnn',seed=seed,parameters=4253,trainable_parameters=0,best_epoch=old['best_epoch'],development_nll=nll,training_seconds=0.,weights_sha256=selection['cnn_weights'][str(seed)])
            for mode in run.TRAINED:fits[f'{mode}_{seed}']=read(OUT/'models'/mode/str(seed)/'complete.json')
        assert selection['chosen']==dict(config='sequential',seed=min(run.SEEDS,key=lambda s:fits[f'sequential_{s}']['development_nll']))
        del dev,dev_prob
        games=read(OUT/'test_selection.json')['games'];index=read(OUT/'test_index.json')['games']
        backbone=tf.saved_model.load(str(run.quick.OLD/'models/history_joint/saved_model'))
        chunks={k:[] for k in ('x','extra','events','y','base')};groups=[];specs=[]
        for gi,(g,game) in enumerate(zip(index,games)):
            assert g['game_id']==game['game_id'];path=OUT/'test_data'/(g['game_id']+'.npz')
            assert sha(path)==g['npz_sha256']
            with np.load(path) as d:
                x=d['x'].astype(np.float32);extra=d['extra'];events=d['events']
                for k,v in dict(x=x,extra=extra,events=events,y=d['y']).items():chunks[k].append(v)
                chunks['base'].append(temperature(public_forward(backbone,'history_joint',x,extra,events)['p'],selection['base_temperature']))
                groups.extend([gi]*len(x));specs.append((game,d['state_index'].copy()))
        data={k:np.concatenate(v) for k,v in chunks.items()};data['game']=np.asarray(groups)
        prob=run.cnn_predictions(data);metadata=[];offset=0;reused=0;regenerated=[]
        run.status('resume_final_candidates')
        for g,(game,states) in zip(index,specs):
            n=g['positions'];path=OUT/'candidate_data/final'/(g['game_id']+'.npz');meta_path=path.with_suffix('.json')
            if path.exists() and meta_path.exists():
                meta=read(meta_path);assert sha(path)==meta['npz_sha256']
                with np.load(path) as d:
                    assert np.array_equal(d['states'],states)
                    for mode in ('independent','sequential'):assert d[mode].shape==(3,n,128,3,34)
                reused+=1
            else:
                meta=run.candidate_worker('final',game,states,data['x'][offset:offset+n,-35:-1].astype(int),data['extra'][offset:offset+n,:3].astype(int),prob[:,offset:offset+n])
                regenerated.append(g['game_id'])
            metadata.append(meta);offset+=n
        save(OUT/'final_candidate_index.json',dict(games=metadata,elapsed_seconds=sum(g['seconds'] for g in metadata),
            elapsed_time_basis='sum of per-game candidate work; original interrupted concurrent wall time unavailable',particles=128,seeds=run.SEEDS,reused_caches=reused,generated_on_resume=regenerated))
        test_c={m:[] for m in ('independent','sequential')}
        for g in index:
            with np.load(OUT/'candidate_data/final'/(g['game_id']+'.npz')) as d:
                for mode in test_c:test_c[mode].append(d[mode])
        test_c={k:np.concatenate(v,axis=1) for k,v in test_c.items()}
        predictions={'base':data['base'],'previous_cnn':prob[list(run.SEEDS).index(read(run.PREVIOUS/'model_selection.json')['chosen']['seed'])]}
        for si,seed in enumerate(run.SEEDS):
            predictions[f'cnn_{seed}']=prob[si]
            for mode in run.TRAINED:
                model=Fusion(mode);f=run.input_features(mode,si,data,prob,test_c)
                model({k:tf.constant(v[:1]) for k,v in f.items()});model.load_weights(OUT/'models'/mode/str(seed)/'best.weights.h5')
                predictions[f'{mode}_{seed}']=np.concatenate([tf.exp(model({k:tf.constant(v[i:i+256]) for k,v in f.items()})).numpy() for i in range(0,len(data['x']),256)])
        (OUT/'predictions').mkdir(exist_ok=True);run.status('resume_evaluate',models=len(predictions))
        r=run.analyze(predictions,data,index,fits,selection['chosen']);run.report(r)
        require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
        for p,h in protocol['dependency_hashes'].items():assert sha(Path(p))==h
        assert sha(OUT/'model_selection.json')==read(OUT/'resumption.json')['frozen_selection_sha256']
        prior=read(OUT/'resumption.json')['prior_active_seconds'];resume_seconds=time.time()-START;active=prior+resume_seconds
        done=dict(complete=True,within_one_hour=active<3600,one_hour_basis='estimated active time excluding user-reported interruption; original wall time exceeds one hour',
            active_task_seconds=active,prior_active_seconds=prior,resume_seconds=resume_seconds,
            wall_seconds_since_original_task_start=time.time()-run.TASK_START,wall_time_within_one_hour=False,
            completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=resume_seconds,
            training_seconds=sum(v['training_seconds'] for v in fits.values()),new_models=9,frozen_cnn_models=3,
            source_sha256=sha(OUT/'run.py'),report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),
            reused_final_candidate_caches=reused,generated_final_candidate_caches=len(regenerated),additional_training_on_resume=False,
            production_unchanged=True,previous_studies_unchanged=True)
        save(OUT/'completion.json',done);run.status('complete',**done)

if __name__=='__main__':
    try:main()
    except Exception as error:run.status('resume_failed',error=repr(error));raise
