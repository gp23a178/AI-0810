"""Time-bounded 2^3 feature ablation with matched training seeds and fresh game holdout."""
from pathlib import Path
import importlib.util
import math
import os
import time
from datetime import datetime,timezone
import numpy as np

OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'quick_methods100'
spec=importlib.util.spec_from_file_location('previous_methods',PREVIOUS/'run.py')
methods=importlib.util.module_from_spec(spec);spec.loader.exec_module(methods)
quick=methods.quick
from common import ROOT,read,save,sha,fsync,require_baseline
from evaluate import public_forward,temperature


SEED=2026121305
SEEDS=(2026121301,2026121302,2026121303)
TASK_START=datetime(2026,12,13,5,3,39,tzinfo=timezone.utc).timestamp()
DEADLINE=datetime(2026,12,13,5,58,tzinfo=timezone.utc).timestamp()
START=time.time()
import sys
sys.path.insert(0,str(OUT))
from history_features import aggregate,self_check
PRIOR=OUT.parent/'quick_visible_ablation100'
STRUCTURE=OUT.parent/'quick_structure_ablation100'
NAMES=dict(river_static='河周辺・既存対照',history_static='河周辺＋公開打牌履歴の合計',
    time='河周辺＋時期別',type='河周辺＋手出し／ツモ切り別',additive='河周辺＋時期と種別の別々集計',
    joint='河周辺＋時期×手出し／ツモ切り',full_static='全構造・既存対照',full_joint='全構造＋時期×手出し／ツモ切り')
WIDTHS=dict(river_static=0,history_static=5,time=30,type=10,additive=40,joint=60,full_static=0,full_joint=60)
CONTRASTS=dict(history_coverage=('history_static','river_static'),time=('time','history_static'),
    type=('type','history_static'),interaction=('joint','additive'),linked_total=('joint','history_static'),
    linked_full=('full_joint','full_static'))

def status(stage,**kw):
    d=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-START,pid=os.getpid())
    d.update(kw);save(OUT/'status.json',d);print(stage,kw,flush=True)

def select_test():
    old_out,old_seed=quick.OUT,quick.SEED
    try:
        quick.OUT=OUT;quick.SEED=SEED
        return quick.select_test()
    finally:quick.OUT=old_out;quick.SEED=old_seed

def prepare_one(game):
    quick.OUT=OUT
    return quick.prepare_one(game)

def reference_directories():
    s=read(STRUCTURE/'model_selection.json')['chosen']
    v=read(PRIOR/'model_selection.json')['chosen']
    seeds=read(PRIOR/'training_sweeps.json')['executed_seeds']
    ds=min(seeds,key=lambda seed:read(PRIOR/'models/D'/str(seed)/'complete.json')['development_nll'])
    return dict(previous_full=PREVIOUS/'models/tile_structure',
        previous_selected=STRUCTURE/'models'/s['config']/str(s['seed']),
        previous_v=PRIOR/'models'/v['config']/str(v['seed']),previous_d=PRIOR/'models/D'/str(ds))

def shared_features(data):
    f=quick.features(data['x'],data['extra'],data['events'],data['base'])
    f['t']=np.concatenate([f['t'],methods.structure(data['x'],data['base']),
        np.zeros((len(data['x']),3,34,64),np.float32)],-1)
    return dict(t=f['t'],prior=f['prior'],base=f['base'],history=aggregate(data['events']))

def features(shared,config):
    t=shared['t'].copy();h=shared['history']
    if config=='history_static':extra=h['total']
    elif config=='time':extra=h['time']
    elif config=='type':extra=h['type']
    elif config=='additive':extra=np.concatenate([h['time'],h['type']],-1)
    elif config in ('joint','full_joint'):extra=h['joint']
    else:extra=None
    if extra is not None:t[...,76:76+extra.shape[-1]]=extra
    return dict(t=t,prior=shared['prior'],base=shared['base'])

def feature_mask(config):
    active=np.zeros(140,np.float32);active[:40]=1
    if config.startswith('full_'):active[40:76]=1
    else:active[40+np.array(list(range(12,16))+[33])]=1
    active[76:76+WIDTHS[config]]=1
    return active

def checks(data,shared):
    details=self_check()
    for config in NAMES:
        f=features(shared,config);active=feature_mask(config)
        assert np.isfinite(f['t']).all() and np.all(f['t'][...,76+WIDTHS[config]:]==0)
        assert active.sum()==40+(36 if config.startswith('full_') else 5)+WIDTHS[config]
        assert np.all(np.take_along_axis(f['prior'],data['y'][...,None],-1)>-1e8)
    save(OUT/'checks.json',dict(passed=True,synthetic=details,input_width=140,parameters=4677,public_only=True))

def fit(config,seed,train,dev,train_y,dev_y):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed);active=feature_mask(config)
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='ablation_'+config)
            self.hidden=tf.keras.layers.Dense(32,activation='gelu')
            self.output_layer=tf.keras.layers.Dense(5,kernel_initializer='zeros',bias_initializer='zeros')
        def call(self,f):
            delta=2*tf.tanh(self.output_layer(self.hidden(f['t']*active)))
            logits=tf.math.log(tf.maximum(f['base'],1e-30))+delta
            return tf.nn.log_softmax(tf.where(f['prior']>-1e8,logits,tf.constant(-1e9)),-1)
    model=Model();sample={k:tf.constant(v[:8]) for k,v in train.items()}
    assert np.allclose(tf.exp(model(sample)).numpy(),train['base'][:8],atol=2e-6)
    optimizer=tf.keras.optimizers.AdamW(.0005,weight_decay=1e-4);optimizer.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(f,y):
        with tf.GradientTape() as tape:
            logp=model(f)
            ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*logp,-1))
            kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-logp),-1))
            loss=ce+.05*kl
        grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.)
        optimizer.apply_gradients(zip(grads,model.trainable_variables));return loss
    def predict(f):
        return np.concatenate([tf.exp(model({k:tf.constant(v[i:i+256]) for k,v in f.items()})).numpy()
                               for i in range(0,len(f['base']),256)])
    directory=OUT/'models'/config/str(seed);directory.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();history=[];best=math.inf;best_epoch=0;bad=0
    for epoch in range(25):
        order=np.random.default_rng(seed+epoch).permutation(len(train_y));losses=[]
        for start_batch in range(0,len(order),128):
            ix=order[start_batch:start_batch+128]
            loss=float(step({k:tf.constant(v[ix]) for k,v in train.items()},tf.constant(train_y[ix])).numpy())
            assert math.isfinite(loss);losses.append(loss)
        p=predict(dev)
        nll=float(-np.log(np.maximum(np.take_along_axis(p,dev_y[...,None],-1)[...,0],1e-10)).mean())
        assert math.isfinite(nll)
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),development_nll=nll))
        if nll<best-1e-5:
            best=nll;best_epoch=epoch+1;bad=0;model.save_weights(directory/'best.weights.h5');fsync(directory/'best.weights.h5')
        else:bad+=1
        if bad==2:optimizer.learning_rate.assign(float(optimizer.learning_rate.numpy())*.5)
        if (epoch>=4 and bad>=4) or time.monotonic()-start>=90 or time.time()>DEADLINE-900:break
    seconds=time.monotonic()-start;model.load_weights(directory/'best.weights.h5')
    module=tf.Module();module.export_variables=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,3,34,140],tf.float32,name='public_features'),
        tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities')])
    def infer(t,prior,base):return {'count_probabilities':tf.exp(model(dict(t=t,prior=prior,base=base)))}
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for p in (directory/'saved_model').rglob('*'):
        if p.is_file():fsync(p)
    fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
    exported=fn(public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'])['count_probabilities'].numpy()
    assert np.allclose(exported,tf.exp(model(sample)).numpy(),atol=1e-6)
    info=dict(config=config,seed=seed,parameters=model.count_params(),training_games=100,training_positions=len(train_y),
        frozen_backbone_games=2000,epochs=len(history),best_epoch=best_epoch,development_nll=best,training_seconds=seconds,
        feature_variant=config,history=history,weights_sha256=sha(directory/'best.weights.h5'),export_parity=True)
    save(directory/'complete.json',info);status('trained',config=config,seed=seed,seconds=round(seconds,2),development_nll=best)
    return predict,info


def evaluate_one(p,data,group_ids,ng):
    from pifw_overlap_allocation import allocate_max_expected_overlap
    assert p.shape==(len(data['x']),3,34,5) and np.isfinite(p).all() and np.allclose(p.sum(-1),1,atol=1e-6)
    hands=np.asarray([allocate_max_expected_overlap(p[i],data['x'][i,-35:-1].astype(int),data['extra'][i,:3].astype(int))[0]
                      for i in range(len(p))],np.uint8)
    match=np.minimum(hands,data['y']).sum((1,2))
    nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
    mae=np.abs((p*np.arange(5)).sum(-1)-data['y']).sum((1,2));rows=[]
    for gi in range(ng):
        use=group_ids==gi;rows.append([match[use].sum(),use.sum()*3,nll[use].sum(),use.sum()*102,mae[use].sum()])
    return hands,np.asarray(rows,float)


def analyze(predictions,data,index,fits,seeds,chosen):
    ng=len(index);w=np.random.default_rng(SEED+100).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
    result=dict(test_games=ng,positions=len(data['x']),opponent_hands=len(data['x'])*3,training_games=100,
        seeds=seeds,selected_on_development=chosen,models={},references={},fits=fits,
        uncertainty='paired whole-game bootstrap conditional on 3 executed training seeds; not an ensemble')
    single={};values={}
    def metric(a,b):return dict(value=float(a.sum()/b.sum()),ci95=np.percentile((w@a)/(w@b),[2.5,97.5]).tolist())
    for key,p in predictions.items():
        hands,rows=evaluate_one(p,data,data['game'],ng)
        with (OUT/'predictions'/f'{key}.npz').open('wb') as out:
            np.savez_compressed(out,p=p,hands=hands,game_metrics=rows);out.flush();os.fsync(out.fileno())
        single[key]=rows;status('scored',model=key,matches=float(rows[:,0].sum()/rows[:,1].sum()))
    for config in NAMES:
        rep=np.asarray([single[f'{config}_{seed}'] for seed in seeds]);avg=rep.mean(0);values[config]=avg
        result['models'][config]=dict(name=NAMES[config],matches=metric(avg[:,0],avg[:,1]),nll=metric(avg[:,2],avg[:,3]),
            mae=metric(avg[:,4],avg[:,3]),per_seed_matches=[float(v[:,0].sum()/v[:,1].sum()) for v in rep],
            per_seed_development_nll=[fits[f'{config}_{s}']['development_nll'] for s in seeds])
    for name in ('base',*reference_directories()):
        v=single[name];values[name]=v
        result['references'][name]=dict(matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),mae=metric(v[:,4],v[:,3]))
    den=values['river_static'][:,1]
    def contrast(a,b,family=1):
        delta=values[a][:,0]-values[b][:,0];boot=(w@delta)/(w@den)
        return dict(value=float(delta.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
            simultaneous95=np.percentile(boot,[100*.025/family,100*(1-.025/family)]).tolist())
    result['primary_contrasts']={}
    for key,(a,b) in CONTRASTS.items():
        m=contrast(a,b,len(CONTRASTS));m['comparison']=[a,b]
        m['per_seed_values']=[float((single[f'{a}_{s}'][:,0]-single[f'{b}_{s}'][:,0]).sum()/den.sum()) for s in seeds]
        result['primary_contrasts'][key]=m
    for reference in reference_directories():
        result['vs_'+reference]={c:contrast(c,reference,len(NAMES)) for c in NAMES}
    config,seed=chosen['config'],chosen['seed'];v=single[f'{config}_{seed}']
    result['selected_actual_model']=dict(config=config,seed=seed,matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),differences={})
    for reference in reference_directories():
        old=single[reference];delta=v[:,0]-old[:,0]
        result['selected_actual_model']['differences'][reference]=dict(value=float(delta.sum()/den.sum()),ci95=np.percentile((w@delta)/(w@den),[2.5,97.5]).tolist())
    result['elapsed_seconds']=time.time()-START;save(OUT/'results.json',result);return result

def report(r):
    def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    lines=['河周辺×打牌時期×手出し／ツモ切り（2026-12-13）','',
        '既存履歴2000モデルを凍結。補正部分は前回と同じ学習100対局・開発100対局、各3200局面。GUI/engineは変更しない。',
        '全構成: 入力140、隠れ幅32、4677パラメータ、0〜4枚5クラス、AdamW0.0005、CE＋KL0.05、batch128、最大25周。',
        '同じseedでは初期値と局面順序を揃え、共通の物理制約付き最大期待一致枚数配分で評価。',
        '時期=捨て牌の記録された順番1〜6/7〜12/13枚目以降、および直近3打牌/その前3打牌/それより前。実時間ではない。',
        '手出し／ツモ切り=公開打牌イベントのflag最下位bit。赤牌flagとは区別。',
        '新特徴は対象牌種と同色±1・±2の5関係を使う。字牌は同牌種だけ。残る64入力枠に集計を入れる。',
        '公開イベントは従来と同じ直近256件。鳴かれて河から消えた公開打牌も含むため、history_staticで履歴追加自体の効果を切り分ける。',
        'timeは時期別30、typeは種別10、additiveは両者を別々に40、jointは時期×種別60特徴。full_jointは元の全構造36特徴にもjointを加える。',
        f"最終評価{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。新規対局で固定参照も再評価。",
        f"学習seed={r['seeds']}。表は3seedの評価値平均で、確率を平均したアンサンブルではない。固定参照は各1モデル。",
        '95%区間は同じ対局を全構成・seedで対応させた10000回ブートストラップ。区間は実行seedに条件付けており、未知seedの全変動を表さない。',
        '平均一致枚数は相手1人あたりの予測・実手牌で共通する枚数、NLLは牌種ごとの正解枚数確率の負の対数誤差。',
        f"学習合計{sum(v['training_seconds'] for v in r['fits'].values()):.2f}秒、実行開始から集計{r['elapsed_seconds']:.2f}秒（コード作成・追加検査を除く）。",'',
        '構成 | 平均一致枚数 [95%区間] | NLL [95%区間] | seed別一致枚数']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {m['per_seed_matches']}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','base=履歴2000、previous_full=以前の全構造、previous_selected=事前選択PRV、previous_v=前回V単独、previous_d=前回河単独（開発NLLでseed固定）。',
        '事前固定した6対比。6比較同時95%区間を記録する。正なら左の構成が一致枚数で有利。']
    for key,m in r['primary_contrasts'].items():lines.append(f"{key} {m['comparison']}: {fmt(m)}、同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}")
    for reference in reference_directories():
        lines+=['',reference+'との差（参照ごとに8比較同時区間）']
        for c,m in r['vs_'+reference].items():lines.append(f"{c}: {fmt(m)}、同時95%区間={m['simultaneous95']}")
    lines+=['','平均開発NLLで構成、その構成内の開発NLLでseedを選択し、最終正解の展開前に固定。',str(r['selected_actual_model']),
        '相手の実手牌は教師・採点のみ。今回の新特徴は公開打牌イベントだけで計算し、隠れたツモ牌や未来の打牌を使わない。',
        '既存の基本特徴とTransformerも履歴を利用する。本試験は公開情報の追加ではなく、情報を使いやすい表現にする追加効果を測る。',
        '放銃・役意図・警告矢印は今回の評価対象外。学習100対局の短時間探索であり、理論上限を測る試験ではない。']
    p=OUT/'比較結果.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)

def main():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        assert time.time()<DEADLINE-1800
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        original_source=sha(Path(__file__))
        dependency_paths=(OUT/'history_features.py',PREVIOUS/'run.py',methods.PREVIOUS/'run.py',
            PRIOR/'run.py',PRIOR/'model_selection.json',STRUCTURE/'run.py',STRUCTURE/'model_selection.json')
        dependencies={str(p):sha(p) for p in dependency_paths}
        status('load_common_training')
        train,train_index=quick.load_existing('calibration');dev,dev_index=quick.load_existing('threshold')
        status('select_new_holdout');selected_games=select_test()
        save(OUT/'protocol.json',dict(source_sha256=original_source,dependency_hashes=dependencies,
            configs=NAMES,widths=WIDTHS,seeds=SEEDS,train=train_index,development=dev_index,training_position_seed=quick.SEED,
            test_replay_seed=quick.legacy.SEED,test_selection_sha256=sha(OUT/'test_selection.json'),
            prior_references={k:str(v) for k,v in reference_directories().items()},primary_contrasts=CONTRASTS,
            additional_training_games=100,frozen_backbone_games=2000,max_points_per_game=32,max_epochs=25,batch=128,
            actual_model_selection='minimum mean development NLL config then minimum development NLL seed',
            feature_inputs='past public discard events, own hand, static public state and frozen public predictions only',
            time_bins=dict(absolute_turn=[6,12],age_in_own_discards=[2,5]),history_window=256,
            deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat(),
            task_start_utc=datetime.fromtimestamp(TASK_START,timezone.utc).isoformat(),production_changes=False))
        train_shared=shared_features(train);dev_shared=shared_features(dev);checks(train,train_shared)
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
        predictors={};fits={}
        for seed in SEEDS:
            for config in NAMES:
                assert time.time()<DEADLINE-900
                key=f'{config}_{seed}';train_f=features(train_shared,config);dev_f=features(dev_shared,config)
                predictors[key],fits[key]=fit(config,seed,train_f,dev_f,train['y'],dev['y'])
                del train_f,dev_f
            save(OUT/'training_sweeps.json',dict(executed_seeds=list(SEEDS[:list(SEEDS).index(seed)+1]),completed_models=list(fits)))
        chosen_config=min(NAMES,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]))
        chosen_seed=min(SEEDS,key=lambda s:fits[f'{chosen_config}_{s}']['development_nll']);chosen=dict(config=chosen_config,seed=chosen_seed)
        save(OUT/'model_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),executed_seeds=SEEDS,chosen=chosen,
            weights={k:i['weights_sha256'] for k,i in fits.items()},reference_weights={k:sha(v/'best.weights.h5') for k,v in reference_directories().items()},
            base_weights_sha256=read(quick.OLD/'models/history_joint/complete.json')['weights_sha256'],
            base_temperature=read(quick.OLD/'probability_calibration.json')['history_joint']['count_temperature'],final_labels_opened=False))
        assert sha(Path(__file__))==original_source
        del train_shared,dev_shared,train,dev
        import gc;gc.collect()
        status('prepare_unseen_test',models=len(fits),chosen=chosen)
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing
        index=[]
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(prepare_one,g) for g in selected_games]
            for future in as_completed(futures):index.append(future.result())
        by_id={g['game_id']:g for g in index};index=[by_id[g['game_id']] for g in selected_games]
        save(OUT/'test_index.json',dict(games=index))
        backbone=tf.saved_model.load(str(quick.OLD/'models/history_joint/saved_model'))
        chunks={k:[] for k in ('x','extra','events','y','base')};groups=[];temp=read(OUT/'model_selection.json')['base_temperature']
        for gi,g in enumerate(index):
            with np.load(OUT/'test_data'/(g['game_id']+'.npz')) as d:
                x=d['x'].astype(np.float32);extra=d['extra'];events=d['events']
                for k,v in dict(x=x,extra=extra,events=events,y=d['y']).items():chunks[k].append(v)
                chunks['base'].append(temperature(public_forward(backbone,'history_joint',x,extra,events)['p'],temp));groups.extend([gi]*len(x))
        data={k:np.concatenate(v) for k,v in chunks.items()};data['game']=np.array(groups);test_shared=shared_features(data)
        predictions={'base':data['base']}
        for key,directory in reference_directories().items():
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            predictions[key]=np.concatenate([fn(public_features=tf.constant(test_shared['t'][i:i+256]),
                public_log_prior=tf.constant(test_shared['prior'][i:i+256]),frozen_probabilities=tf.constant(test_shared['base'][i:i+256]))
                ['count_probabilities'].numpy() for i in range(0,len(data['x']),256)])
        for key,fn in predictors.items():predictions[key]=fn(features(test_shared,fits[key]['config']))
        (OUT/'predictions').mkdir(exist_ok=True);status('evaluate_models',models=len(predictions))
        result=analyze(predictions,data,index,fits,list(SEEDS),chosen);report(result)
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        assert sha(Path(__file__))==original_source
        for path,h in dependencies.items():assert sha(Path(path))==h
        for key,directory in reference_directories().items():assert sha(directory/'best.weights.h5')==read(OUT/'model_selection.json')['reference_weights'][key]
        done=dict(complete=True,within_one_hour=time.time()-TASK_START<3600,task_elapsed_seconds=time.time()-TASK_START,
            elapsed_seconds=time.time()-START,training_seconds=sum(i['training_seconds'] for i in fits.values()),trained_models=len(fits),seeds=SEEDS,
            source_sha256=original_source,report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),
            production_unchanged=True,previous_studies_unchanged=True)
        save(OUT/'completion.json',done);status('complete',**done)

if __name__=='__main__':
    try:main()
    except Exception as error:status('failed',error=repr(error));raise
