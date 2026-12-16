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

SEED=2026121304
SEEDS=(2026121301,2026121302,2026121303)
DEADLINE=datetime(2026,12,13,5,7,tzinfo=timezone.utc).timestamp()
TASK_START=datetime(2026,12,13,4,12,41,tzinfo=timezone.utc).timestamp()
START=time.time()
GROUPS={'H':list(range(8,12))+[32], 'D':list(range(12,16))+[33],
        'M':list(range(16,20))+[34]}
BITS={'H':1,'D':2,'M':4}
CONFIGS={mask:('none' if mask==0 else ''.join(k for k,b in BITS.items() if mask&b)) for mask in range(8)}
NAMES={'none':'V追加なし・対照','H':'自分の手牌','D':'相手の河','HD':'自分の手牌＋相手の河',
       'M':'相手の副露','HM':'自分の手牌＋相手の副露','DM':'相手の河＋相手の副露','HDM':'V全部入り'}
PRIOR=OUT.parent/'quick_structure_ablation100'


def reference_directories():
    chosen=read(PRIOR/'model_selection.json')['chosen']
    seeds=read(PRIOR/'training_sweeps.json')['executed_seeds']
    v_seed=min(seeds,key=lambda seed:read(PRIOR/'models/V'/str(seed)/'complete.json')['development_nll'])
    return {'previous_full':PREVIOUS/'models/tile_structure',
            'previous_v':PRIOR/'models/V'/str(v_seed),
            'previous_selected':PRIOR/'models'/chosen['config']/str(chosen['seed'])}


def status(stage,**kwargs):
    d=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-START,pid=os.getpid())
    d.update(kwargs);save(OUT/'status.json',d);print(stage,kwargs,flush=True)


def select_test():
    old_out,old_seed=quick.OUT,quick.SEED
    try:
        quick.OUT=OUT;quick.SEED=SEED
        return quick.select_test()
    finally:quick.OUT=old_out;quick.SEED=old_seed


def prepare_one(game):
    quick.OUT=OUT
    return quick.prepare_one(game)


def features(data):
    f=quick.features(data['x'],data['extra'],data['events'],data['base'])
    f['t']=np.concatenate([f['t'],methods.structure(data['x'],data['base']),
                           np.zeros((len(data['x']),3,34,64),np.float32)],-1)
    return {k:f[k] for k in ('t','prior','base')}


def feature_mask(config):
    active=np.zeros(140,np.float32);active[:40]=1
    for group,indices in GROUPS.items():
        if group in config:active[40+np.array(indices)]=1
    return active


def checks(data,f):
    flat=[i for indices in GROUPS.values() for i in indices]
    assert len(flat)==15 and sorted(flat)==list(range(8,20))+list(range(32,35))
    assert feature_mask('HDM')[40:76].sum()==15
    assert np.all(feature_mask('HDM')[40:48]==0) and np.all(feature_mask('HDM')[60:72]==0) and feature_mask('HDM')[75]==0
    assert np.all(feature_mask('none')[40:]==0)
    for group,indices in GROUPS.items():assert feature_mask(group)[40:76].sum()==len(indices)
    assert np.isfinite(f['t']).all() and np.all(f['t'][...,76:]==0)
    assert np.all(np.take_along_axis(f['prior'],data['y'][...,None],-1)>-1e8)
    save(OUT/'checks.json',dict(passed=True,group_partition_disjoint_and_complete=True,
        fixed_basic_features=40,structure_groups={k:len(v) for k,v in GROUPS.items()},unused_latent_features_zero=True))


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
        groups=[g for g in GROUPS if g in config],history=history,weights_sha256=sha(directory/'best.weights.h5'),export_parity=True)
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


def analyze(predictions,data,index,fits,executed_seeds,chosen):
    ng=len(index);w=np.random.default_rng(SEED+100).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
    result=dict(test_games=ng,positions=len(data['x']),opponent_hands=len(data['x'])*3,training_games=100,
        seeds=executed_seeds,selected_on_development=chosen,models={},references={},fits=fits,
        uncertainty='whole-game bootstrap; seed averages conditional on the executed seeds; seed results shown separately; no probability ensembling')
    values={};single={}
    def metric(a,b):
        a=np.asarray(a,float);b=np.asarray(b,float)
        return dict(value=float(a.sum()/b.sum()),ci95=np.percentile((w@a)/(w@b),[2.5,97.5]).tolist())
    for key,p in predictions.items():
        hands,rows=evaluate_one(p,data,data['game'],ng)
        with (OUT/'predictions'/f'{key}.npz').open('wb') as out:
            np.savez_compressed(out,p=p,hands=hands,game_metrics=rows);out.flush();os.fsync(out.fileno())
        single[key]=rows
        status('scored',model=key,matches=float(rows[:,0].sum()/rows[:,1].sum()))
    for config in NAMES:
        rep=np.asarray([single[f'{config}_{seed}'] for seed in executed_seeds])
        avg=rep.mean(0);values[config]=avg
        result['models'][config]=dict(name=NAMES[config],matches=metric(avg[:,0],avg[:,1]),nll=metric(avg[:,2],avg[:,3]),
            mae=metric(avg[:,4],avg[:,3]),per_seed_matches=[float(v[:,0].sum()/v[:,1].sum()) for v in rep],
            per_seed_development_nll=[fits[f'{config}_{seed}']['development_nll'] for seed in executed_seeds])
    for name in ('base','previous_full','previous_v','previous_selected'):
        v=single[name];values[name]=v
        result['references'][name]=dict(matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),mae=metric(v[:,4],v[:,3]))
    den=values['none'][:,1]
    def contrast(coefficients,family=1):
        numerator=sum(values[c][:,0]*co for c,co in coefficients.items())
        boot=(w@numerator)/(w@den)
        return dict(value=float(numerator.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
            simultaneous95=np.percentile(boot,[100*.025/family,100*(1-.025/family)]).tolist())
    effects={}
    for group,bit in BITS.items():
        coeff={}
        for mask in range(8):
            if not mask&bit:
                for m,co in ((mask|bit,.25),(mask,-.25)):
                    c=CONFIGS[m];coeff[c]=coeff.get(c,0)+co
        main=contrast(coeff,6)
        without=CONFIGS[7^bit];drop=contrast({'HDM':1,without:-1},6)
        main['per_seed_values']=[];drop['per_seed_values']=[]
        for seed in executed_seeds:
            total=sum(single[f'{c}_{seed}'][:,0]*co for c,co in coeff.items())
            main['per_seed_values'].append(float(total.sum()/den.sum()))
            delta=single[f'PRV_{seed}'][:,0]-single[f'{without}_{seed}'][:,0]
            drop['per_seed_values'].append(float(delta.sum()/den.sum()))
        effects[group]=dict(average_marginal_effect=main,drop_from_full=drop)
    result['group_effects']=effects
    result['vs_previous_full']={c:contrast({c:1,'previous_full':-1},8) for c in NAMES}
    result['full_vs_none']=contrast({'HDM':1,'none':-1})
    for reference in ('previous_v','previous_selected'):
        result['vs_'+reference]={c:contrast({c:1,reference:-1},8) for c in NAMES}
    config,seed=chosen['config'],chosen['seed'];v=single[f'{config}_{seed}'];old=single['previous_full']
    boot=(w@v[:,0])/(w@v[:,1])-(w@old[:,0])/(w@old[:,1])
    result['selected_actual_model']=dict(config=config,seed=seed,matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),
        difference_vs_previous=dict(value=float(v[:,0].sum()/v[:,1].sum()-old[:,0].sum()/old[:,1].sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist()))
    result['elapsed_seconds']=time.time()-START;save(OUT/'results.json',result)
    return result


def report(r):
    def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f},{m['ci95'][1]:.5f}]"
    lines=['V群3要素の全組み合わせ比較（2026-12-13）','',
        'GUI/engineと現行モデルは変更していない。既存履歴2000モデルを凍結し補正部分だけ追加学習。',
        'H=自分の手牌、D=予測対象の相手の河、M=予測対象の相手の副露。各5特徴。',
        '各群は対象牌種と同色の±1・±2の枚数。前回Vの15特徴を重複なく分割。P/R群と潜在64特徴は無効化。',
        '基本40特徴と凍結予測は全構成共通。なし群でも基本入力や元モデルがこれらの公開情報を利用するため、情報源全体を消す試験ではなく追加の局所特徴の効果を測る。',
        '全構成で学習100対局・開発100対局、各3200局面、前回と同一。最終100対局は過去使用分を除外した新規対局。',
        '同一入力140次元、隠れ幅32、4677パラメータ、0〜4枚の5クラス、AdamW0.0005、CE＋KL0.05、batch128、最大25周。',
        '同じseed同士は初期重みと学習順序を一致させた。全構成共通の物理制約付き最大期待一致枚数配分を使用。',
        f"seed={r['seeds']}。新構成は3seedの評価値平均であり、確率を混ぜたアンサンブルではない。",
        '区間は対局単位10000回の対応ブートストラップ。実行seedに条件付けており、未知seedの変動全体は表さない。',
        f"最終評価{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。seed数で件数を水増ししない。",
        '平均一致枚数は相手1人あたり、予測枚数と実枚数の小さい方を34牌種で合計。NLLは牌種ごとの正解枚数への負の対数確率、MAEは期待枚数の絶対誤差。',
        f"学習合計{sum(v['training_seconds'] for v in r['fits'].values()):.2f}秒。実行開始から集計{r['elapsed_seconds']:.2f}秒（コード作成・追加検査を除く）。",'',
        '構成 | 平均一致枚数 [95%区間] | NLL [95%区間] | seed別一致枚数']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {m['per_seed_matches']}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','base=凍結履歴2000、previous_full=quick_methods100全部入り、previous_v=前回V単独（前回開発NLLでseed選択）、previous_selected=前回事前選択PRV。',
        '過去の評価数値との直接比較はせず、全固定参照を今回と同じ新規最終対局で再評価。',
        '平均限界効果=他の2群の有無4通りについて、その群を追加した差の平均。',
        'drop_from_full=全部入りHDMからその群を除いたときの低下量。正なら追加が有利。',
        '3平均効果と3除去差の計6比較で同時95%区間を計算。']
    for group,effects in r['group_effects'].items():
        for label,m in effects.items():lines.append(f"{group} {label}: {fmt(m)}、6比較同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}")
    for ref in ('previous_full','previous_v','previous_selected'):
        lines+=['',ref+'に対する差（各8比較同時区間）']
        for c,m in r['vs_'+ref].items():lines.append(f"{c}: {fmt(m)}、同時95%区間={m['simultaneous95']}")
    lines+=['','最終正解の展開前に、平均開発NLLで構成、その構成内の開発NLLでseedを選択。',str(r['selected_actual_model']),
        '相手の実手牌は教師・採点のみ。相手のツモ牌と未来情報は予測入力に含まない。役意図・合法ロン・警告矢印は今回の評価対象外。']
    p=OUT/'比較結果.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)


def main():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        assert time.time()<DEADLINE-1800
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        original_source=sha(Path(__file__));dependencies={str(p):sha(p) for p in (PREVIOUS/'run.py',PREVIOUS/'比較結果.txt',methods.PREVIOUS/'run.py',methods.PREVIOUS/'比較結果.txt',PRIOR/'run.py',PRIOR/'model_selection.json',PRIOR/'completion.json')}
        status('load_common_training')
        train,train_index=quick.load_existing('calibration');dev,dev_index=quick.load_existing('threshold')
        status('select_new_holdout');selected_games=select_test()
        save(OUT/'protocol.json',dict(source_sha256=original_source,dependency_hashes=dependencies,
            group_indices=GROUPS,configs=CONFIGS,planned_seeds=SEEDS,prior_references={k:str(v) for k,v in reference_directories().items()},seed_count_policy='up to 3 matched complete sweeps; remaining-time estimate only',
            train=train_index,development=dev_index,training_position_seed=quick.SEED,test_replay_seed=quick.legacy.SEED,
            test_selection_sha256=sha(OUT/'test_selection.json'),feature_inputs='public only, own hand and frozen public predictions',
            additional_training_games=100,frozen_backbone_games=2000,max_points_per_game=32,max_epochs=25,batch=128,
            primary_effects='3 factorial-average effects and 3 drop-from-full effects; 6-way Bonferroni intervals',
            actual_model_selection='minimum mean development NLL config, then minimum development NLL seed within config',
            deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat(),production_changes=False,task_start_utc=datetime.fromtimestamp(TASK_START,timezone.utc).isoformat()))
        train_f=features(train);dev_f=features(dev);checks(train,train_f)
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
        predictors={};fits={};executed=[]
        for seed in SEEDS:
            if executed:
                mean_seconds=np.mean([i['training_seconds'] for i in fits.values()])
                projected_fit=8*(mean_seconds*1.2+3)
                # Reserve 12ms per position/model for physical allocation, plus data and validation.
                projected_eval=(8*(len(executed)+1)+2)*3200*.012+240
                if time.time()+projected_fit+projected_eval>DEADLINE:
                    status('seed_sweep_skipped_for_budget',seed=seed);break
            for config in NAMES:
                key=f'{config}_{seed}';predictors[key],fits[key]=fit(config,seed,train_f,dev_f,train['y'],dev['y'])
            executed.append(seed)
            save(OUT/'training_sweeps.json',dict(executed_seeds=executed,completed_models=list(fits)))
        chosen_config=min(NAMES,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in executed]))
        chosen_seed=min(executed,key=lambda s:fits[f'{chosen_config}_{s}']['development_nll'])
        chosen=dict(config=chosen_config,seed=chosen_seed)
        save(OUT/'model_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),executed_seeds=executed,
            chosen=chosen,weights={key:i['weights_sha256'] for key,i in fits.items()},
            previous_full_weights_sha256=read(PREVIOUS/'models/tile_structure/complete.json')['weights_sha256'],
            base_weights_sha256=read(quick.OLD/'models/history_joint/complete.json')['weights_sha256'],
            reference_weights={k:sha(v/'best.weights.h5') for k,v in reference_directories().items()},
            base_temperature=read(quick.OLD/'probability_calibration.json')['history_joint']['count_temperature'],final_labels_opened=False))
        assert sha(Path(__file__))==original_source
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
        chunks={k:[] for k in ('x','extra','events','y','base')};groups=[]
        temp=read(OUT/'model_selection.json')['base_temperature']
        for gi,g in enumerate(index):
            with np.load(OUT/'test_data'/(g['game_id']+'.npz')) as d:
                x=d['x'].astype(np.float32);extra=d['extra'];events=d['events']
                for k,v in dict(x=x,extra=extra,events=events,y=d['y']).items():chunks[k].append(v)
                chunks['base'].append(temperature(public_forward(backbone,'history_joint',x,extra,events)['p'],temp))
                groups.extend([gi]*len(x))
        data={k:np.concatenate(v) for k,v in chunks.items()};data['game']=np.array(groups);test_f=features(data)
        predictions={'base':data['base']}
        for key,directory in reference_directories().items():
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            predictions[key]=np.concatenate([fn(public_features=tf.constant(test_f['t'][i:i+256]),
                public_log_prior=tf.constant(test_f['prior'][i:i+256]),frozen_probabilities=tf.constant(test_f['base'][i:i+256]))
                ['count_probabilities'].numpy() for i in range(0,len(data['x']),256)])
        for key,fn in predictors.items():predictions[key]=fn(test_f)
        (OUT/'predictions').mkdir(exist_ok=True)
        status('evaluate_models',models=len(predictions));result=analyze(predictions,data,index,fits,executed,chosen);report(result)
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        assert sha(Path(__file__))==original_source
        for path,h in dependencies.items():assert sha(Path(path))==h
        complete=dict(complete=True,within_one_hour=time.time()-TASK_START<3600,task_elapsed_seconds=time.time()-TASK_START,elapsed_seconds=time.time()-START,
            training_seconds=sum(i['training_seconds'] for i in fits.values()),trained_models=len(fits),seeds=executed,
            source_sha256=original_source,report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),
            production_unchanged=True,previous_studies_unchanged=True)
        save(OUT/'completion.json',complete);status('complete',**complete)


if __name__=='__main__':
    try:main()
    except Exception as error:status('failed',error=repr(error));raise
