"""Shared training prefixes, matched checkpoint sets, NLL versus overlap selection."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util,os,sys,time,math
import numpy as np

OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'quick_river_timing100'
spec=importlib.util.spec_from_file_location('river_parent',PREVIOUS/'run.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
quick=parent.quick
from common import read,save,sha,fsync,require_baseline
from evaluate import public_forward,temperature

SEED=2026121401
SEEDS=(2026121301,2026121302,2026121303)
TASK_START=datetime(2026,12,14,12,0,8,tzinfo=timezone.utc).timestamp()
DEADLINE=datetime(2026,12,14,12,55,tzinfo=timezone.utc).timestamp()
START=time.time()
CAPS=(25,50,100)
SCHEDULE=tuple(sorted({1,23,*range(5,101,5)}))
NAMES={f'cap{cap}_{criterion}':f'上限{cap}周・'+('NLL選択' if criterion=='nll' else '一致枚数選択')
    for cap in CAPS for criterion in ('nll','overlap')}
CONTRASTS={**{f'{criterion}_{cap}_vs_25':(f'cap{cap}_{criterion}',f'cap25_{criterion}')
    for criterion in ('nll','overlap') for cap in (50,100)},
    **{f'selection_at_{cap}':(f'cap{cap}_overlap',f'cap{cap}_nll') for cap in CAPS}}

def status(stage,**kw):
    value=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-START,pid=os.getpid())
    value.update(kw);save(OUT/'status.json',value);print(stage,kw,flush=True)

def select_test():
    old_out,old_seed=quick.OUT,quick.SEED
    try:
        quick.OUT=OUT;quick.SEED=SEED
        return quick.select_test()
    finally:quick.OUT=old_out;quick.SEED=old_seed

def prepare_one(game):
    quick.OUT=OUT
    return quick.prepare_one(game)

def features(data):return parent.features(parent.shared_features(data),'full_joint')

def reference_directories():
    selection=read(PREVIOUS/'model_selection.json')['chosen']
    older=parent.reference_directories()
    return dict(previous_river=PREVIOUS/'models'/selection['config']/str(selection['seed']),
        previous_selected=older['previous_selected'],previous_full=older['previous_full'],previous_v=older['previous_v'])

def make_model(seed):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed);active=parent.feature_mask('full_joint')
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='ablation_full_joint')
            self.hidden=tf.keras.layers.Dense(32,activation='gelu')
            self.output_layer=tf.keras.layers.Dense(5,kernel_initializer='zeros',bias_initializer='zeros')
        def call(self,f):
            delta=2*tf.tanh(self.output_layer(self.hidden(f['t']*active)))
            logits=tf.math.log(tf.maximum(f['base'],1e-30))+delta
            return tf.nn.log_softmax(tf.where(f['prior']>-1e8,logits,tf.constant(-1e9)),-1)
    return Model()

def predict(model,f):
    import tensorflow as tf
    return np.concatenate([tf.exp(model({k:tf.constant(v[i:i+256]) for k,v in f.items()})).numpy()
        for i in range(0,len(f['base']),256)])

def score(p,data,group_ids,ng):return parent.evaluate_one(p,data,group_ids,ng)

def choose(records,cap,criterion):
    candidates=[r for r in records if r['epoch']<=cap]
    assert candidates
    if criterion=='nll':return min(candidates,key=lambda r:(r['development_nll'],r['epoch']))
    return min(candidates,key=lambda r:(-r['development_matches'],r['development_nll'],r['epoch']))

def export(model,directory,sample):
    import tensorflow as tf
    module=tf.Module();module.export_variables=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,3,34,140],tf.float32,name='public_features'),
        tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities')])
    def infer(t,prior,base):return {'count_probabilities':tf.exp(model(dict(t=t,prior=prior,base=base)))}
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for p in (directory/'saved_model').rglob('*'):
        if p.is_file():fsync(p)
    fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
    actual=fn(public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'])['count_probabilities'].numpy()
    assert np.allclose(actual,predict(model,{k:v.numpy() for k,v in sample.items()}),atol=1e-6)

def fit_trajectory(seed,train_f,dev_f,train,dev):
    import tensorflow as tf
    model=make_model(seed);sample={k:tf.constant(v[:8]) for k,v in train_f.items()}
    assert np.allclose(tf.exp(model(sample)).numpy(),train_f['base'][:8],atol=2e-6)
    optimizer=tf.keras.optimizers.AdamW(.0005,weight_decay=1e-4);optimizer.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(f,y):
        with tf.GradientTape() as tape:
            logp=model(f);ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*logp,-1))
            kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-logp),-1));loss=ce+.05*kl
        grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.)
        optimizer.apply_gradients(zip(grads,model.trainable_variables));return loss
    directory=OUT/'trajectories'/str(seed);directory.mkdir(parents=True,exist_ok=True)
    history=[];records=[];best=math.inf;bad=0;learning_seconds=0.;allocation_seconds=0.;start=time.monotonic()
    for epoch in range(1,101):
        assert time.time()<DEADLINE-600
        tick=time.monotonic();order=np.random.default_rng(seed+epoch-1).permutation(len(train['y']));losses=[]
        for b in range(0,len(order),128):
            ix=order[b:b+128];loss=float(step({k:tf.constant(v[ix]) for k,v in train_f.items()},tf.constant(train['y'][ix])).numpy())
            assert math.isfinite(loss);losses.append(loss)
        p=predict(model,dev_f)
        nll=float(-np.log(np.maximum(np.take_along_axis(p,dev['y'][...,None],-1)[...,0],1e-10)).mean());assert math.isfinite(nll)
        learning_seconds+=time.monotonic()-tick
        if nll<best-1e-5:best=nll;bad=0
        else:bad+=1
        if bad==2:optimizer.learning_rate.assign(float(optimizer.learning_rate.numpy())*.5)
        stop=(epoch>=25 and bad>=12) or epoch==100
        row=dict(epoch=epoch,train_loss=float(np.mean(losses)),development_nll=nll,learning_rate=float(optimizer.learning_rate.numpy()),bad_epochs=bad)
        history.append(row)
        if epoch in SCHEDULE or stop:
            weights=directory/f'epoch{epoch:03d}.weights.h5';model.save_weights(weights);fsync(weights)
            tick=time.monotonic();hands,metrics=score(p,dev,dev['game'],100);seconds=time.monotonic()-tick;allocation_seconds+=seconds
            evidence=directory/f'epoch{epoch:03d}.development.npz'
            with evidence.open('wb') as f:np.savez_compressed(f,hands=hands,game_metrics=metrics);f.flush();os.fsync(f.fileno())
            rec=dict(epoch=epoch,development_nll=nll,development_matches=float(metrics[:,0].sum()/metrics[:,1].sum()),
                weights_file=str(weights.relative_to(OUT)),weights_sha256=sha(weights),score_file=str(evidence.relative_to(OUT)),
                score_sha256=sha(evidence),development_allocation_seconds=seconds)
            records.append(rec);status('checkpoint_scored',seed=seed,epoch=epoch,nll=nll,matches=rec['development_matches'])
        save(directory/'progress.json',dict(seed=seed,epochs=epoch,history=history,checkpoints=records,learning_seconds=learning_seconds,
            development_allocation_seconds=allocation_seconds,elapsed_seconds=time.monotonic()-start,complete=False))
        if stop:break
    result=dict(seed=seed,epochs=len(history),history=history,checkpoints=records,learning_seconds=learning_seconds,
        development_allocation_seconds=allocation_seconds,elapsed_seconds=time.monotonic()-start,complete=True,
        stopping_reason='100_epoch_cap' if len(history)==100 else '12_bad_NLL_epochs_after_minimum_25')
    save(directory/'complete.json',result)
    fits={}
    import shutil
    for config in NAMES:
        cap=int(config.split('_')[0][3:]);criterion=config.split('_')[1];selected=choose(records,cap,criterion)
        target=OUT/'models'/config/str(seed);target.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(OUT/selected['weights_file'],target/'best.weights.h5');fsync(target/'best.weights.h5')
        model.load_weights(target/'best.weights.h5');export(model,target,sample)
        info=dict(config=config,seed=seed,parameters=model.count_params(),cap=cap,criterion=criterion,
            selected_epoch=selected['epoch'],training_games=100,training_positions=len(train['y']),frozen_backbone_games=2000,
            trajectory_epochs=len(history),candidate_epochs=[r['epoch'] for r in records if r['epoch']<=cap],
            development_nll=selected['development_nll'],development_matches=selected['development_matches'],
            weights_sha256=sha(target/'best.weights.h5'),source_weights_sha256=selected['weights_sha256'],export_parity=True)
        assert info['weights_sha256']==info['source_weights_sha256'];save(target/'complete.json',info);fits[f'{config}_{seed}']=info
    status('trajectory_complete',seed=seed,epochs=len(history),learning_seconds=learning_seconds,development_allocation_seconds=allocation_seconds)
    return fits,result

def select_actual(fits):
    config=min(NAMES,key=lambda c:(-np.mean([fits[f'{c}_{s}']['development_matches'] for s in SEEDS]),
        np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]),list(NAMES).index(c)))
    seed=min(SEEDS,key=lambda s:(-fits[f'{config}_{s}']['development_matches'],fits[f'{config}_{s}']['development_nll'],s))
    return dict(config=config,seed=seed)

def analyze(predictions,data,index,fits,trajectories,chosen):
    ng=len(index);w=np.random.default_rng(SEED+100).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
    r=dict(test_games=ng,positions=len(data['x']),opponent_hands=len(data['x'])*3,training_games=100,seeds=list(SEEDS),
        fits=fits,trajectories=trajectories,selected_on_development=chosen,models={},references={},
        uncertainty='paired whole-game bootstrap conditional on observed seeds; shared trajectory prefixes; not probability ensembling')
    single={};values={}
    def metric(a,b):return dict(value=float(a.sum()/b.sum()),ci95=np.percentile((w@a)/(w@b),[2.5,97.5]).tolist())
    for key,p in predictions.items():
        hands,rows=score(p,data,data['game'],ng)
        with (OUT/'predictions'/f'{key}.npz').open('wb') as f:np.savez_compressed(f,p=p,hands=hands,game_metrics=rows);f.flush();os.fsync(f.fileno())
        single[key]=rows;status('scored',model=key,matches=float(rows[:,0].sum()/rows[:,1].sum()))
    for config in NAMES:
        rep=np.asarray([single[f'{config}_{s}'] for s in SEEDS]);v=rep.mean(0);values[config]=v
        r['models'][config]=dict(name=NAMES[config],matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),mae=metric(v[:,4],v[:,3]),
            per_seed_matches=[float(a[:,0].sum()/a[:,1].sum()) for a in rep],selected_epochs=[fits[f'{config}_{s}']['selected_epoch'] for s in SEEDS])
    for name in ('base',*reference_directories()):
        v=single[name];values[name]=v;r['references'][name]=dict(matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),mae=metric(v[:,4],v[:,3]))
    den=values['cap25_nll'][:,1]
    def contrast(a,b,family):
        numerator=values[a][:,0]-values[b][:,0];boot=(w@numerator)/(w@den)
        return dict(value=float(numerator.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
            simultaneous95=np.percentile(boot,[100*.025/family,100*(1-.025/family)]).tolist())
    r['primary_contrasts']={}
    for name,(a,b) in CONTRASTS.items():
        m=contrast(a,b,len(CONTRASTS));m['comparison']=[a,b]
        m['per_seed_values']=[float((single[f'{a}_{s}'][:,0]-single[f'{b}_{s}'][:,0]).sum()/den.sum()) for s in SEEDS]
        r['primary_contrasts'][name]=m
    for reference in reference_directories():r['vs_'+reference]={c:contrast(c,reference,len(NAMES)) for c in NAMES}
    config,seed=chosen['config'],chosen['seed'];v=single[f'{config}_{seed}']
    r['selected_actual_model']=dict(config=config,seed=seed,epoch=fits[f'{config}_{seed}']['selected_epoch'],matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),differences={})
    for reference in reference_directories():
        d=v[:,0]-single[reference][:,0]
        r['selected_actual_model']['differences'][reference]=dict(value=float(d.sum()/den.sum()),ci95=np.percentile((w@d)/(w@den),[2.5,97.5]).tolist())
    r['elapsed_seconds']=time.time()-START;save(OUT/'results.json',r);return r

def report(r):
    def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    lines=['河タイミング補正・学習上限と保存基準の比較（2026-12-14）','',
        '既存履歴2000モデルを凍結し、前回の全構造＋時期×手出し/ツモ切り（4677パラメータ）を同じ学習100・開発100対局、各3200局面で追加学習。GUI/engine変更なし。',
        '3seedの共通学習を最大100周まで実施し、25/50/100周以内の保存候補からNLL最小または一致枚数最大で選択。6方式×3seedの18候補重み。18本を別々に学習したものではない。',
        f'共通チェックポイント予定={SCHEDULE}。早期終了した最終周も両基準の候補に追加。両基準で候補集合は同じ。',
        'NLLは毎周確認し、改善幅1e-5、2周停滞で学習率半減、25周以降に12周改善がなければ終了。最大100周。100周上限でも実際に100周学ぶとは限らない。',
        'チェックポイントの候補限定と12周の早期終了猶予は今回の条件として固定。過去の25周版は固定参照としても評価する。',
        '初期値・局面順序・損失CE＋KL0.05・AdamW0.0005・batch128・入力140・隠れ幅32・0〜4枚確率・物理制約付き最大期待一致枚数配分は共通。',
        '各方式の値は3seedの評価値平均であり、確率を混ぜたアンサンブルではない。固定参照は各1モデル。',
        f"最終評価は新規{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。全方式同一局面。",
        '95%区間は対局単位10000回の対応ブートストラップ。実行seedに条件付け、3seedを300対局とは数えない。',
        '平均一致枚数は相手1人の予測と正解で共通する枚数、NLLは0〜4枚の正解クラス確率の負の対数誤差。',
        f"勾配更新＋開発NLL計算{sum(t['learning_seconds'] for t in r['trajectories'].values()):.2f}秒、開発手牌配分{sum(t['development_allocation_seconds'] for t in r['trajectories'].values()):.2f}秒。実行開始から集計{r['elapsed_seconds']:.2f}秒（コード作成と追加検査を除く）。",'',
        '方式 | 平均一致枚数 [95%区間] | NLL [95%区間] | seed別一致枚数 | 選択周']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {m['per_seed_matches']} | {m['selected_epochs']}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','学習経過（各seed）']
    for seed,t in r['trajectories'].items():lines.append(f"{seed}: {t['epochs']}周、{t['stopping_reason']}、候補周={[c['epoch'] for c in t['checkpoints']]}")
    lines+=['','事前固定した7対比。正なら左が一致枚数で有利。7比較同時95%区間を主に判断。']
    for k,m in r['primary_contrasts'].items():lines.append(f"{k} {m['comparison']}: {fmt(m)}、同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}")
    for reference in reference_directories():
        lines+=['',reference+'との差（参照ごとに6方式の同時区間）']
        for c,m in r['vs_'+reference].items():lines.append(f"{c}: {fmt(m)}、同時95%区間={m['simultaneous95']}")
    lines+=['','最終正解展開前に、3seed平均開発一致枚数で方式、開発一致枚数でseedを選択。NLLと早い周を同点処理に使用。',str(r['selected_actual_model']),
        '入力は公開情報・自分の手牌・凍結予測のみ。相手実手牌は教師と採点だけ。役意図・合法ロン・警告矢印は今回未検証。',
        '過去の別評価セットの絶対値と直接比較しない。今回の同じ新規対局で固定参照も再評価している。']
    p=OUT/'比較結果.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)

def main():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        assert time.time()<DEADLINE-1800
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        source=sha(Path(__file__));dependencies={str(p):sha(p) for p in (PREVIOUS/'run.py',PREVIOUS/'history_features.py',PREVIOUS/'model_selection.json',
            parent.PREVIOUS/'run.py',parent.methods.PREVIOUS/'run.py',parent.PRIOR/'model_selection.json',parent.STRUCTURE/'model_selection.json')}
        status('load_common_data');train,train_index=quick.load_existing('calibration');dev,dev_index=quick.load_existing('threshold')
        status('select_unseen_games');selected_games=select_test()
        save(OUT/'protocol.json',dict(source_sha256=source,dependency_hashes=dependencies,train=train_index,development=dev_index,
            training_position_seed=quick.SEED,test_replay_seed=quick.legacy.SEED,test_selection_sha256=sha(OUT/'test_selection.json'),
            seeds=SEEDS,caps=CAPS,configs=NAMES,checkpoint_schedule=SCHEDULE,parameters=4677,primary_contrasts=CONTRASTS,
            shared_trajectories=True,matching_candidate_sets=True,minimum_epochs=25,maximum_epochs=100,early_stop_bad_nll_epochs=12,
            nll_stopping_delta=1e-5,learning_rate_half_at_bad_epochs=2,selection_nll='minimum development NLL then earliest epoch',
            selection_overlap='maximum development matches, then minimum NLL, then earliest epoch',
            actual_model_selection='maximum mean development matches config then maximum development matches seed; NLL tie-break',
            frozen_backbone_games=2000,additional_training_games=100,max_points_per_game=32,production_changes=False,
            prior_references={k:str(v) for k,v in reference_directories().items()},
            task_start_utc=datetime.fromtimestamp(TASK_START,timezone.utc).isoformat(),deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat()))
        train_f=features(train);dev_f=features(dev)
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
        fits={};trajectories={}
        for seed in SEEDS:
            new,trajectory=fit_trajectory(seed,train_f,dev_f,train,dev);fits.update(new);trajectories[str(seed)]=trajectory
            save(OUT/'training_sweeps.json',dict(executed_seeds=[int(s) for s in trajectories],completed_models=list(fits)))
        chosen=select_actual(fits)
        save(OUT/'model_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),executed_seeds=SEEDS,chosen=chosen,
            weights={k:i['weights_sha256'] for k,i in fits.items()},selected_epochs={k:i['selected_epoch'] for k,i in fits.items()},
            reference_weights={k:sha(v/'best.weights.h5') for k,v in reference_directories().items()},
            base_weights_sha256=read(quick.OLD/'models/history_joint/complete.json')['weights_sha256'],
            base_temperature=read(quick.OLD/'probability_calibration.json')['history_joint']['count_temperature'],final_labels_opened=False))
        assert source==sha(Path(__file__))
        del train_f,dev_f,train,dev
        import gc;gc.collect()
        status('prepare_unseen_test',chosen=chosen)
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(prepare_one,g) for g in selected_games];index=[f.result() for f in as_completed(futures)]
        by_id={g['game_id']:g for g in index};index=[by_id[g['game_id']] for g in selected_games];save(OUT/'test_index.json',dict(games=index))
        backbone=tf.saved_model.load(str(quick.OLD/'models/history_joint/saved_model'));chunks={k:[] for k in ('x','extra','events','y','base')};groups=[]
        temp=read(OUT/'model_selection.json')['base_temperature']
        for gi,g in enumerate(index):
            with np.load(OUT/'test_data'/(g['game_id']+'.npz')) as d:
                x=d['x'].astype(np.float32);extra=d['extra'];events=d['events']
                for k,v in dict(x=x,extra=extra,events=events,y=d['y']).items():chunks[k].append(v)
                chunks['base'].append(temperature(public_forward(backbone,'history_joint',x,extra,events)['p'],temp));groups.extend([gi]*len(x))
        data={k:np.concatenate(v) for k,v in chunks.items()};data['game']=np.array(groups);f=features(data)
        predictions={'base':data['base']}
        def exported_predict(directory):
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            return np.concatenate([fn(public_features=tf.constant(f['t'][i:i+256]),public_log_prior=tf.constant(f['prior'][i:i+256]),
                frozen_probabilities=tf.constant(f['base'][i:i+256]))['count_probabilities'].numpy() for i in range(0,len(data['x']),256)])
        for key,directory in reference_directories().items():predictions[key]=exported_predict(directory)
        for key,info in fits.items():predictions[key]=exported_predict(OUT/'models'/info['config']/str(info['seed']))
        (OUT/'predictions').mkdir(exist_ok=True);status('evaluate',models=len(predictions))
        result=analyze(predictions,data,index,fits,trajectories,chosen);report(result)
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        assert source==sha(Path(__file__))
        for p,h in dependencies.items():assert sha(Path(p))==h
        done=dict(complete=True,within_one_hour=time.time()-TASK_START<3600,task_elapsed_seconds=time.time()-TASK_START,
            elapsed_seconds=time.time()-START,learning_seconds=sum(t['learning_seconds'] for t in trajectories.values()),
            development_allocation_seconds=sum(t['development_allocation_seconds'] for t in trajectories.values()),
            training_trajectories=3,selected_weight_sets=len(fits),source_sha256=source,report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),
            production_unchanged=True,previous_studies_unchanged=True)
        save(OUT/'completion.json',done);status('complete',**done)

if __name__=='__main__':
    try:main()
    except Exception as error:status('failed',error=repr(error));raise
