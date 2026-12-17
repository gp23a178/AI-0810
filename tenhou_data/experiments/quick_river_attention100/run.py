"""Global versus query-conditioned public-history weighting with frozen A/B/C references."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util,os,sys,time,math,hashlib,csv,random,re
import numpy as np
OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'quick_visible_ablation100'
ABC=OUT.parent/'quick_river_neighborhood100'
spec=importlib.util.spec_from_file_location('visible_neighborhood_parent',PREVIOUS/'run.py')
visible=importlib.util.module_from_spec(spec);spec.loader.exec_module(visible)
quick=visible.quick
spec=importlib.util.spec_from_file_location('frozen_cnn_parent',OUT.parent/'quick_rank_cnn100/run.py')
cnn=importlib.util.module_from_spec(spec);spec.loader.exec_module(cnn)
from common import ROOT,read,save,sha,fsync,require_baseline
from evaluate import public_forward,temperature
sys.path.insert(0,str(OUT))
SEED=2026121602
SEEDS=(2026121301,2026121302,2026121303)
TEST_GAMES=200
TASK_START=datetime(2026,12,16,2,38,30,tzinfo=timezone.utc).timestamp()
DEADLINE=datetime(2026,12,16,3,32,tzinfo=timezone.utc).timestamp()
START=time.time()
NAMES=dict(D='牌種共通の履歴重み',E='対象牌に応じた履歴重み')
DECODERS=('overlap','squared')
STRATA=cnn.STRATA
CONTRASTS=dict(shared_history=('D_overlap','C_overlap'),query_conditioning=('E_overlap','D_overlap'),query_vs_C=('E_overlap','C_overlap'))

def status(stage,**kw):
    d=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-START,pid=os.getpid());d.update(kw)
    save(OUT/'status.json',d);print(stage,kw,flush=True)

def features(data):
    from history import fractions,query_features
    f=visible.features(data);f['h']=fractions(data['events']);f['q']=query_features(f)
    return f

def select_test():
    import pifw_ron_arrow_audit as audit
    import pifw_moderu_seisei as training
    old=read(quick.OLD/'datasets.json');excluded=set(old['excluded_ids']);hashes=set()
    for role in ('train','development','calibration','threshold','final'):
        for g in old[role]:excluded.add(g['game_id']);hashes.add(g['xml_sha256'])
    for p in (ROOT/'tenhou_data/experiments').rglob('*.json'):
        if OUT in p.parents:continue
        excluded.update(audit.ID_RE.findall(str(p)))
        if any(word in p.name for word in ('dataset','split','selection','manifest','complete','summary')):
            s=p.read_text(encoding='utf-8',errors='replace');excluded.update(audit.ID_RE.findall(s));hashes.update(re.findall(r'"xml_sha256"\s*:\s*"([0-9a-f]{64})"',s))
    directory=ROOT/'tenhou_data/converted/after'
    with (directory/'selected_players.csv').open(encoding='utf-8-sig',newline='') as f:players=list(csv.DictReader(f))
    by_name={p['player']:p for p in players};historical_checked=set()
    with (directory/'logs_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['game_id'] not in excluded or row['game_id'] in historical_checked or row['source_player'] not in by_name:continue
            game={**row,'source_zip':str(ROOT/'tenhou_data/archives'/Path(by_name[row['source_player']]['zip_filename']).name)}
            try:hashes.add(audit.digest(audit.xml_bytes(game)));historical_checked.add(row['game_id'])
            except (KeyError,ValueError):continue
    candidates=training.high_dan_games(directory,players,excluded,400,SEED,per_player_limit=100)
    bins={18:[],19:[]}
    import xml.etree.ElementTree as ET
    for g in candidates:
        xml=audit.xml_bytes(g);h=audit.digest(xml);go=int(next(ET.fromstring(xml).iter('GO')).get('type'))
        if h in hashes or go&(16|4):continue
        hashes.add(h);bins[g['starting_rank_code']].append({**g,'xml_sha256':h,'go_type':go})
    selected=[]
    for rank,games in bins.items():
        random.Random(SEED+rank).shuffle(games);assert len(games)>=TEST_GAMES//2,(rank,len(games))
        selected.extend(games[:TEST_GAMES//2])
    random.Random(SEED).shuffle(selected)
    save(OUT/'test_selection.json',dict(games=selected,excluded_ids=sorted(excluded),historical_payloads_checked=len(historical_checked),known_payloads=len(hashes),rank_counts={'18':100,'19':100},labels_opened=False))
    if hasattr(training.cached_zip,'cache_clear'):training.cached_zip.cache_clear()
    return selected

def prepare_one(game):
    quick.OUT=OUT
    return quick.prepare_one(game)

def fit(config,seed,train,dev,train_y,dev_y):
    import tensorflow as tf
    from head import make_model,feature_mask,PARAMETERS
    model=make_model(config,seed);sample={k:tf.constant(v[:8]) for k,v in train.items()};model(sample)
    assert model.count_params()==PARAMETERS and np.allclose(tf.exp(model(sample)).numpy(),train['base'][:8],atol=2e-6)
    initial=hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest()
    optimizer=tf.keras.optimizers.AdamW(.0005,weight_decay=1e-4);optimizer.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(f,y):
        with tf.GradientTape() as tape:
            logp=model(f);ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*logp,-1))
            kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-logp),-1));loss=ce+.05*kl
        grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.)
        optimizer.apply_gradients(zip(grads,model.trainable_variables));return loss
    def predict(f):return np.concatenate([tf.exp(model({k:tf.constant(v[i:i+256]) for k,v in f.items()})).numpy() for i in range(0,len(f['base']),256)])
    directory=OUT/'models'/config/str(seed);directory.mkdir(parents=True,exist_ok=True)
    tick=time.monotonic();history=[];best=math.inf;best_epoch=0;bad=0
    for epoch in range(25):
        order=np.random.default_rng(seed+epoch).permutation(len(train_y));losses=[]
        for start in range(0,len(order),128):
            ix=order[start:start+128];loss=float(step({k:tf.constant(v[ix]) for k,v in train.items()},tf.constant(train_y[ix])).numpy());assert math.isfinite(loss);losses.append(loss)
        p=predict(dev);nll=float(-np.log(np.maximum(np.take_along_axis(p,dev_y[...,None],-1)[...,0],1e-10)).mean());assert math.isfinite(nll)
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),development_nll=nll))
        if nll<best-1e-5:best=nll;best_epoch=epoch+1;bad=0;model.save_weights(directory/'best.weights.h5');fsync(directory/'best.weights.h5')
        else:bad+=1
        if bad==2:optimizer.learning_rate.assign(float(optimizer.learning_rate.numpy())*.5)
        if (epoch>=4 and bad>=4) or time.monotonic()-tick>=180 or time.time()>DEADLINE-900:break
    seconds=time.monotonic()-tick;model.load_weights(directory/'best.weights.h5')
    module=tf.Module();module.export_variables=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,3,34,140],tf.float32,name='public_features'),tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities'),tf.TensorSpec([None,3,34,5,6],tf.float32,name='history_fractions'),tf.TensorSpec([None,3,34,8],tf.float32,name='query_features')])
    def infer(t,prior,base,h,q):return dict(count_probabilities=tf.exp(model(dict(t=t,prior=prior,base=base,h=h,q=q))))
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for p in (directory/'saved_model').rglob('*'):
        if p.is_file():fsync(p)
    fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
    actual=fn(public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'],history_fractions=sample['h'],query_features=sample['q'])['count_probabilities'].numpy()
    assert np.allclose(actual,predict({k:v[:8] for k,v in train.items()}),atol=1e-6)
    info=dict(config=config,seed=seed,parameters=PARAMETERS,active_features=int(feature_mask(config).sum()),initial_weights_sha256=initial,
        training_games=100,training_positions=len(train_y),frozen_backbone_games=2000,epochs=len(history),best_epoch=best_epoch,development_nll=best,training_seconds=seconds,
        history=history,history_kernel=model.history_kernel.numpy().tolist(),query_rows_active=1 if config=='D' else 8,weights_sha256=sha(directory/'best.weights.h5'),export_parity=True)
    save(directory/'complete.json',info);status('trained',config=config,seed=seed,seconds=round(seconds,2),development_nll=best)
    return predict,info

def score_task(key,path,data,ng):
    from moderu_jikko import allocate_hands
    from pifw_overlap_allocation import allocate_max_expected_overlap,validated_probabilities,model_expected_overlap
    with np.load(path) as z:p=z['p']
    expected=(p*np.arange(5)).sum(-1);hands={d:[] for d in DECODERS};seconds={d:[] for d in DECODERS};utility_gap=[]
    for i in range(len(p)):
        rem=data['x'][i,-35:-1].astype(int);sizes=data['extra'][i,:3].astype(int);validated_probabilities(p[i],rem,sizes)
        tick=time.perf_counter();h=allocate_max_expected_overlap(p[i],rem,sizes)[0];seconds['overlap'].append(time.perf_counter()-tick);hands['overlap'].append(h)
        tick=time.perf_counter();h=allocate_hands(expected[i],rem,sizes);seconds['squared'].append(time.perf_counter()-tick);hands['squared'].append(h)
        utility_gap.append(model_expected_overlap(hands['overlap'][-1],p[i])-model_expected_overlap(h,p[i]))
    assert min(utility_gap)>-1e-6
    metrics={};strata={};matrices={};masks=cnn.stratum_masks(data)
    nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2));mae=np.abs(expected-data['y']).sum((1,2))
    for d in DECODERS:
        h=np.asarray(hands[d],np.uint8);sizes=data['extra'][:,:3].astype(int)
        assert np.array_equal(h.sum(-1),sizes) and np.all(h<=4) and np.all(h.sum(1)<=data['x'][:,-35:-1])
        matches=np.minimum(h,data['y']).sum(-1);exact=(h==data['y']).all(-1)
        rows=np.zeros((ng,8),float);ss=np.zeros((ng,len(STRATA),4),float);cm=np.zeros((ng,5,5),np.int64)
        for gi in range(ng):
            use=data['game']==gi;rows[gi]=[matches[use].sum(),use.sum()*3,nll[use].sum(),use.sum()*102,mae[use].sum(),sizes[use].sum(),exact[use].sum(),0]
            cm[gi]=np.bincount((data['y'][use].astype(int)*5+h[use]).ravel(),minlength=25).reshape(5,5)
            for si,name in enumerate(STRATA):
                mask=masks[name]&use[:,None];ss[gi,si]=[matches[mask].sum(),mask.sum(),sizes[mask].sum(),exact[mask].sum()]
        metrics[d]=rows;strata[d]=ss;matrices[d]=cm;hands[d]=h
    out=OUT/'predictions'/f'{key}.npz'
    with out.open('wb') as f:
        np.savez_compressed(f,p=p,**{f'hands_{d}':hands[d] for d in DECODERS},**{f'metrics_{d}':metrics[d] for d in DECODERS},
            **{f'strata_{d}':strata[d] for d in DECODERS},**{f'confusion_{d}':matrices[d] for d in DECODERS},
            **{f'decoder_seconds_{d}':np.asarray(seconds[d]) for d in DECODERS});f.flush();os.fsync(f.fileno())
    return dict(key=key,metrics=metrics,strata=strata,confusion=matrices,decoder_seconds=seconds,
        minimum_expected_overlap_advantage=float(min(utility_gap)),npz_sha256=sha(out))

def main():
    import fcntl
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        assert time.time()<DEADLINE-1800
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        source=sha(Path(__file__));deps={str(p):sha(p) for p in [OUT/'head.py',OUT/'history.py',OUT/'analysis.py',ABC/'run.py',ABC/'head.py',ABC/'model_selection.json',PREVIOUS/'run.py',visible.PREVIOUS/'run.py',OUT.parent/'quick_rank_cnn100/run.py',OUT.parent/'quick_rank_cnn100/rank_models.py',ROOT/'pifw_overlap_allocation.py',ROOT/'moderu_jikko.py']}
        status('load_common_data');train,train_index=quick.load_existing('calibration');dev,dev_index=quick.load_existing('threshold')
        status('select_unseen_games',games=TEST_GAMES);games=select_test()
        from head import feature_mask
        save(OUT/'protocol.json',dict(source_sha256=source,dependency_hashes=deps,configs=NAMES,seeds=SEEDS,history_categories=['last3_tedashi','last3_tsumogiri','previous3_tedashi','previous3_tsumogiri','older_tedashi','older_tsumogiri'],history_parameter_shape=[8,6],
            history_definition='reweight existing five current-river counts by public discard category proportions; uniform weights recover C inputs; no new count channel',
            history_unknown='no category observations in last256 events -> uniform fractions; no future or private events',
            reference_abc_weights=read(ABC/'model_selection.json')['weights'],train=train_index,development=dev_index,
            training_position_seed=quick.SEED,test_selection_sha256=sha(OUT/'test_selection.json'),test_games=TEST_GAMES,max_points_per_game=32,
            additional_training_games=100,frozen_backbone_games=2000,parameters=4725,feature_masks={c:feature_mask(c).tolist() for c in NAMES},
            primary_contrasts=CONTRASTS,primary_family_size=3,cnn_comparisons='secondary descriptive, 5 simultaneous intervals; not primary',
            max_epochs=25,batch=128,learning_rate=.0005,weight_decay=.0001,loss='CE+0.05KL',per_model_seconds_cap=180,
            decoders=dict(overlap='maximize model expected min(predicted,true) matches',squared='minimize squared error to predicted expected counts, same shared limits'),
            display_constraint='same exact public concealed size, no display threshold, 0-4 counts and shared remaining limits',
            actual_model_selection='lowest mean development NLL of D/E then lowest seed development NLL; frozen before final labels',
            production_changes=False,task_start_utc=datetime.fromtimestamp(TASK_START,timezone.utc).isoformat(),deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat()))
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
        train_f=features(train);dev_f=features(dev);fits={};predictors={}
        for seed in SEEDS:
            for c in NAMES:
                key=f'{c}_{seed}';predictors[key],fits[key]=fit(c,seed,train_f,dev_f,train['y'],dev['y'])
            assert len({fits[f'{c}_{seed}']['initial_weights_sha256'] for c in NAMES})==1
            save(OUT/'training_sweeps.json',dict(completed_models=list(fits),fits=fits))
        config=min(NAMES,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]));seed=min(SEEDS,key=lambda s:fits[f'{config}_{s}']['development_nll']);chosen=dict(config=config,seed=seed,decoder='overlap')
        cnn_weights={str(s):sha(OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/str(s)/'best.weights.h5') for s in SEEDS}
        save(OUT/'model_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),chosen=chosen,executed_seeds=SEEDS,weights={k:v['weights_sha256'] for k,v in fits.items()},
            cnn_weights=cnn_weights,abc_weights=read(ABC/'model_selection.json')['weights'],base_weights_sha256=read(quick.OLD/'models/history_joint/complete.json')['weights_sha256'],
            base_temperature=read(quick.OLD/'probability_calibration.json')['history_joint']['count_temperature'],final_labels_opened=False))
        for c in ('A','B','C'):
            for s in SEEDS:
                old=read(ABC/'models'/c/str(s)/'complete.json');fits[f'{c}_{s}']={**old,'training_seconds':0.,'historical_training_seconds':old['training_seconds'],'frozen_reference':True}
        del train,dev,train_f,dev_f
        import gc;gc.collect()
        status('prepare_unseen_test',chosen=chosen)
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
            idx=[]
            for f in as_completed([pool.submit(prepare_one,g) for g in games]):
                idx.append(f.result())
                if len(idx)%50==0:status('test_data_prepared',games=len(idx))
        by_id={g['game_id']:g for g in idx};index=[by_id[g['game_id']] for g in games];save(OUT/'test_index.json',dict(games=index))
        backbone=tf.saved_model.load(str(quick.OLD/'models/history_joint/saved_model'));temp=read(OUT/'model_selection.json')['base_temperature']
        chunks={k:[] for k in ('x','extra','events','y','base')};groups=[]
        for gi,g in enumerate(index):
            with np.load(OUT/'test_data'/(g['game_id']+'.npz')) as d:
                x=d['x'].astype(np.float32);extra=d['extra'];events=d['events']
                for k,v in dict(x=x,extra=extra,events=events,y=d['y']).items():chunks[k].append(v)
                chunks['base'].append(temperature(public_forward(backbone,'history_joint',x,extra,events)['p'],temp));groups.extend([gi]*len(x))
        data={k:np.concatenate(v) for k,v in chunks.items()};data['game']=np.asarray(groups);test_f=features(data);predictions={'base':data['base']};inference_seconds={}
        for key,fn in predictors.items():
            tick=time.perf_counter();predictions[key]=fn(test_f);inference_seconds[key]=(time.perf_counter()-tick)/len(data['x'])
        for c in ('A','B','C'):
            for s in SEEDS:
                key=f'{c}_{s}';directory=ABC/'models'/c/str(s);fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
                tick=time.perf_counter();predictions[key]=np.concatenate([fn(public_features=tf.constant(test_f['t'][i:i+256]),public_log_prior=tf.constant(test_f['prior'][i:i+256]),frozen_probabilities=tf.constant(test_f['base'][i:i+256]))['count_probabilities'].numpy() for i in range(0,len(data['x']),256)])
                inference_seconds[key]=(time.perf_counter()-tick)/len(data['x'])
        cnn_f=cnn.features(data)
        for s in SEEDS:
            fn=tf.saved_model.load(str(OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/str(s)/'saved_model')).signatures['serving_default']
            tick=time.perf_counter();predictions[f'cnn_{s}']=np.concatenate([fn(public_features=tf.constant(cnn_f['t'][i:i+256]),public_log_prior=tf.constant(cnn_f['prior'][i:i+256]),frozen_probabilities=tf.constant(cnn_f['base'][i:i+256]))['count_probabilities'].numpy() for i in range(0,len(data['x']),256)])
            inference_seconds[f'cnn_{s}']=(time.perf_counter()-tick)/len(data['x'])
        (OUT/'probabilities').mkdir(exist_ok=True);(OUT/'predictions').mkdir(exist_ok=True)
        for key,p in predictions.items():
            with (OUT/'probabilities'/f'{key}.npz').open('wb') as f:np.savez_compressed(f,p=p);f.flush();os.fsync(f.fileno())
        del predictions,test_f,cnn_f,backbone;gc.collect();status('score_both_decoders',probability_sets=19)
        scored=[]
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(score_task,p.stem,p,data,len(index)) for p in sorted((OUT/'probabilities').glob('*.npz'))]
            for future in as_completed(futures):
                v=future.result();scored.append(v);status('scored',model=v['key'],matches=float(v['metrics']['overlap'][:,0].sum()/v['metrics']['overlap'][:,1].sum()))
        from analysis import analyze,report
        r=analyze(scored,data,index,fits,chosen,inference_seconds);report(r)
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        assert source==sha(Path(__file__))
        for p,h in deps.items():assert sha(Path(p))==h
        for key,h in read(OUT/'model_selection.json')['abc_weights'].items():
            c,s=key.split('_');assert sha(ABC/'models'/c/s/'best.weights.h5')==h
        for s,h in cnn_weights.items():assert sha(OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/s/'best.weights.h5')==h
        done=dict(complete=True,within_one_hour=time.time()-TASK_START<3600,task_elapsed_seconds=time.time()-TASK_START,elapsed_seconds=time.time()-START,
            training_seconds=sum(v['training_seconds'] for v in fits.values()),trained_models=6,frozen_abc_models=9,probability_sets=19,decoded_prediction_sets=38,
            source_sha256=source,report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),production_unchanged=True,previous_studies_unchanged=True)
        save(OUT/'completion.json',done);status('complete',**done)

if __name__=='__main__':
    try:main()
    except Exception as error:status('failed',error=repr(error));raise
