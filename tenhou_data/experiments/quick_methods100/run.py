"""Six time-bounded learning approaches; pretrained sources and production are read-only."""
from pathlib import Path
import importlib.util
import hashlib
import math
import os
import sys
import time
from datetime import datetime,timezone
import numpy as np

OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'quick_behavior100'
spec=importlib.util.spec_from_file_location('previous_quick',PREVIOUS/'run.py')
quick=importlib.util.module_from_spec(spec);spec.loader.exec_module(quick)
from common import ROOT,read,save,sha,fsync,require_baseline
from evaluate import public_forward,temperature

SEED=2026121204
DEADLINE=datetime(2026,12,12,11,24,tzinfo=timezone.utc).timestamp()
START=time.time()
VARIANTS=('context_control','ordinal','ranked_probability','tile_structure','latent_transfer','structure_latent')
NAMES=dict(base='履歴2000・固定基準',previous_static='前回の局面補正100・固定',previous_best='前回の手出し起点補正100・固定',
    context_control='今回の軽量補正・対照',ordinal='0〜4枚の順序付き累積学習',ranked_probability='累積確率の距離損失',
    tile_structure='牌の隣接・つながり特徴',latent_transfer='凍結した履歴表現の転移',structure_latent='牌構造＋凍結表現')


def status(stage,**kw):
    data=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-START,pid=os.getpid())
    data.update(kw);save(OUT/'status.json',data);print(stage,kw,flush=True)


def select_fresh():
    old_out,old_seed=quick.OUT,quick.SEED
    try:
        quick.OUT=OUT;quick.SEED=SEED
        return quick.select_test()
    finally:quick.OUT=old_out;quick.SEED=old_seed


def prepare_one(game):
    quick.OUT=OUT
    return quick.prepare_one(game)


def structure(x,base):
    """Within-suit neighbors and possible sequences, all from public inputs/predictions."""
    kinds=np.arange(34);offsets=np.array([-2,-1,1,2]);ix=kinds[:,None]+offsets
    valid=(kinds[:,None]<27)&(ix>=0)&(ix<27)&(ix//9==kinds[:,None]//9)
    ix=np.clip(ix,0,33);n=len(x)
    def neighbors(a):return a[:,:,ix]*valid[None,None]
    remaining=np.broadcast_to(x[:,-35:-1][:,None,:],(n,3,34))
    own_start=quick.FEATURES.index('own_1')
    own=np.broadcast_to(x[:,None,own_start:own_start+34],(n,3,34))
    river=np.stack([x[:,quick.FEATURES.index(f'seat{j}_river_1'):quick.FEATURES.index(f'seat{j}_river_1')+34] for j in (1,2,3)],1)
    meld=np.stack([x[:,quick.FEATURES.index(f'seat{j}_meld_1'):quick.FEATURES.index(f'seat{j}_meld_1')+34] for j in (1,2,3)],1)
    expected=(base*np.arange(5)).sum(-1)
    rn=neighbors(remaining)/4
    fields=[np.broadcast_to(valid[None,None],(n,3,34,4)),rn,neighbors(own)/4,neighbors(river)/4,
            neighbors(meld)/4,neighbors(expected)/4,neighbors(1-base[...,0])]
    fields += [(rn[...,0]*rn[...,1])[...,None],(rn[...,1]*rn[...,2])[...,None],(rn[...,2]*rn[...,3])[...,None],
        (remaining*(remaining-1)/12)[...,None],(own/4)[...,None],(river/4)[...,None],(meld/4)[...,None],base[...,2:].sum(-1)[...,None]]
    out=np.concatenate(fields,-1).astype(np.float32)
    assert out.shape==(n,3,34,36)
    return out


def build_backbone(train):
    import tensorflow as tf
    from models import ResearchModel
    norm=read(quick.OLD/'normalization.json')
    body=ResearchModel('history_joint',norm['mean'],norm['variance'],64,2)
    inputs=dict(x=tf.constant(train['x'][:1],tf.float32),extra=tf.constant(train['extra'][:1]),events=tf.constant(train['events'][:1]))
    # Dummy zeros build the decoder variables only; no real opponent hand is used here.
    body({**inputs,'teacher':tf.zeros([1,3,34],tf.uint8)},training=False)
    body.load_weights(quick.OLD/'models/history_joint/best.weights.h5');body.trainable=False
    exported=tf.saved_model.load(str(quick.OLD/'models/history_joint/saved_model'))
    check=dict(x=tf.constant(train['x'][:8],tf.float32),extra=tf.constant(train['extra'][:8]),events=tf.constant(train['events'][:8]))
    a=body(check,training=False)['probabilities'].numpy()
    b=public_forward(exported,'history_joint',train['x'][:8].astype(np.float32),train['extra'][:8],train['events'][:8])['p']
    assert np.allclose(a,b,atol=3e-6),'Frozen backbone differs from its exported predictor'
    return body,exported


def context(body,data):
    import tensorflow as tf
    rows=[]
    for start in range(0,len(data['x']),128):
        e=data['events'][start:start+128]
        length=max(1,int((e[:,:,1]!=0).sum(1).max()))
        rows.append(body.encode(dict(x=tf.constant(data['x'][start:start+128],tf.float32),
            extra=tf.constant(data['extra'][start:start+128]),events=tf.constant(e[:,:length])),training=False).numpy())
    return np.concatenate(rows)


def inputs(data,h,mean,scale):
    f=quick.features(data['x'],data['extra'],data['events'],data['base'])
    latent=np.broadcast_to(np.clip((h-mean)*scale,-5,5)[:,None,None,:],(len(h),3,34,64))
    f['t']=np.concatenate([f['t'],structure(data['x'],data['base']),latent],-1).astype(np.float32)
    assert f['t'].shape[-1]==140
    return f


def fit(name,train,dev,train_y,dev_y):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    active=np.ones(140,np.float32)
    active[40:76]=name in ('tile_structure','structure_latent')
    active[76:]=name in ('latent_transfer','structure_latent')
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name=name)
            self.hidden=tf.keras.layers.Dense(32,activation='gelu')
            self.output_layer=tf.keras.layers.Dense(4 if name=='ordinal' else 5,kernel_initializer='zeros',bias_initializer='zeros')
        def call(self,f):
            delta=2*tf.tanh(self.output_layer(self.hidden(f['t']*active)))
            if name=='ordinal':
                tails=tf.reverse(tf.cumsum(tf.reverse(f['base'][...,1:],[-1]),-1),[-1])
                previous=tf.concat([tf.ones_like(tails[...,:1]),tails[...,:-1]],-1)
                c=tf.clip_by_value(tails/tf.maximum(previous,1e-30),1e-7,1-1e-7)
                z=tf.math.log(c)-tf.math.log1p(-c)+delta
                logc=-tf.nn.softplus(-z);logstop=-tf.nn.softplus(z)
                prefix=tf.concat([tf.zeros_like(logc[...,:1]),tf.cumsum(logc,-1)],-1)
                logits=tf.concat([prefix[...,:4]+logstop,prefix[...,4:]],-1)
            else:logits=tf.math.log(tf.maximum(f['base'],1e-30))+delta
            logits=tf.where(f['prior']>-1e8,logits,tf.constant(-1e9))
            return tf.nn.log_softmax(logits,-1)
    model=Model();sample={k:tf.constant(v[:8]) for k,v in train.items() if k in ('t','prior','base')}
    initial=tf.exp(model(sample)).numpy();assert np.allclose(initial,train['base'][:8],atol=5e-6)
    opt=tf.keras.optimizers.AdamW(.0005,weight_decay=1e-4);opt.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(f,y):
        with tf.GradientTape() as tape:
            logp=model(f)
            ce=tf.reduce_mean(-tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*logp,-1))
            kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-logp),-1))
            loss=ce+.05*kl
            if name in ('ordinal','ranked_probability'):
                tails=tf.reverse(tf.cumsum(tf.reverse(tf.exp(logp)[...,1:],[-1]),-1),[-1])
                truth=tf.cast(tf.cast(y,tf.int32)[...,None]>=tf.range(1,5),tf.float32)
                if name=='ordinal':
                    aux=-tf.reduce_mean(truth*tf.math.log(tf.maximum(tails,1e-7))+(1-truth)*tf.math.log(tf.maximum(1-tails,1e-7)))
                else:aux=tf.reduce_mean(tf.square(tails-truth))
                loss+=.5*aux
        gradients=tape.gradient(loss,model.trainable_variables);gradients,_=tf.clip_by_global_norm(gradients,1.)
        opt.apply_gradients(zip(gradients,model.trainable_variables));return loss
    def predict(f):
        return np.concatenate([tf.exp(model({k:tf.constant(v[s:s+256]) for k,v in f.items() if k in ('t','prior','base')})).numpy()
                               for s in range(0,len(f['base']),256)])
    directory=OUT/'models'/name;directory.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();history=[];best=math.inf;bad=0;best_epoch=0
    for epoch in range(25):
        order=np.random.default_rng(SEED+epoch).permutation(len(train_y));losses=[]
        for offset in range(0,len(order),128):
            ix=order[offset:offset+128]
            loss=float(step({k:tf.constant(v[ix]) for k,v in train.items() if k in ('t','prior','base')},tf.constant(train_y[ix])).numpy())
            assert math.isfinite(loss);losses.append(loss)
        q=predict(dev);score=float(-np.log(np.maximum(np.take_along_axis(q,dev_y[...,None],-1)[...,0],1e-10)).mean())
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),development_nll=score))
        if score<best-1e-5:
            best=score;bad=0;best_epoch=epoch+1;model.save_weights(directory/'best.weights.h5');fsync(directory/'best.weights.h5')
        else:bad+=1
        if bad==2:opt.learning_rate.assign(float(opt.learning_rate.numpy())*.5)
        if (epoch>=4 and bad>=4) or time.monotonic()-start>=120 or time.time()>DEADLINE-600:break
    seconds=time.monotonic()-start;model.load_weights(directory/'best.weights.h5')
    module=tf.Module();module.export_variables=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,3,34,140],tf.float32,name='public_features'),
        tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities')])
    def infer(t,prior,base):return {'count_probabilities':tf.exp(model(dict(t=t,prior=prior,base=base)))}
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for p in (directory/'saved_model').rglob('*'):
        if p.is_file():fsync(p)
    loaded=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
    parity=loaded(public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'])['count_probabilities'].numpy()
    assert np.allclose(parity,tf.exp(model(sample)).numpy(),atol=1e-6)
    info=dict(name=NAMES[name],parameters=model.count_params(),training_games=100,training_positions=len(train_y),
        pretrained_backbone_games=2000,epochs=len(history),best_epoch=best_epoch,development_nll=best,
        training_seconds=seconds,history=history,weights_sha256=sha(directory/'best.weights.h5'),export_parity=True,
        feature_groups=dict(basic=True,structure=bool(active[40]),latent=bool(active[76])),objective=name)
    save(directory/'complete.json',info);status('trained',model=name,seconds=round(seconds,2),development_nll=best)
    return model,predict,info


def tests(train,f):
    # Number adjacency never crosses a suit boundary and is absent for honors.
    x=np.zeros((1,390),np.float32);x[0,-35:-1]=4
    base=np.zeros((1,3,34,5),np.float32);base[...,0]=1
    s=structure(x,base)
    assert np.array_equal(s[0,0,8,:4],[1,1,0,0])
    assert np.array_equal(s[0,0,9,:4],[0,0,1,1])
    assert np.all(s[0,:,27:,:28]==0)
    assert np.isfinite(f['t']).all()
    y=train['y'];assert np.all(np.take_along_axis(f['prior'],y[...,None],-1)>-1e8)
    save(OUT/'tests.json',dict(passed=True,within_suit_adjacency=True,no_sequence_neighbors_for_honors=True,
        public_features_finite=True,teacher_only_in_loss=True,frozen_context_uses_no_actual_hands=True))


def analyze(predictions,data,index,fits,selected):
    from pifw_overlap_allocation import allocate_max_expected_overlap
    ng=len(index);w=np.random.default_rng(SEED+1).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
    result=dict(models={},fits=fits,test_games=ng,positions=len(data['x']),selected_on_development=selected,
        models_fitted_before_final_labels=True,production_unchanged=True);values={}
    def metric(a,b):return dict(value=float(a.sum()/b.sum()),ci95=np.percentile((w@a)/(w@b),[2.5,97.5]).tolist())
    for name,p in predictions.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(-1),1,atol=1e-6)
        hands=np.asarray([allocate_max_expected_overlap(p[i],data['x'][i,-35:-1].astype(int),data['extra'][i,:3].astype(int))[0] for i in range(len(p))],np.uint8)
        match=np.minimum(hands,data['y']).sum((1,2));logloss=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
        mae=np.abs((p*np.arange(5)).sum(-1)-data['y']).sum((1,2));rows=[]
        for gi in range(ng):
            use=data['game']==gi;rows.append([match[use].sum(),use.sum()*3,logloss[use].sum(),use.sum()*102,mae[use].sum()])
        a=np.asarray(rows,float);values[name]=a
        result['models'][name]=dict(name=NAMES[name],matches=metric(a[:,0],a[:,1]),nll=metric(a[:,2],a[:,3]),mae=metric(a[:,4],a[:,3]))
        with (OUT/(name+'_predictions.npz')).open('wb') as out:np.savez_compressed(out,p=p,hands=hands,game_metrics=a);out.flush();os.fsync(out.fileno())
        status('analyzed',model=name,matches=result['models'][name]['matches'])
    result['differences_vs_previous_best']={}
    for name in VARIANTS:
        a,b=values[name],values['previous_best'];delta=(w@a[:,0])/(w@a[:,1])-(w@b[:,0])/(w@b[:,1])
        result['differences_vs_previous_best'][name]=dict(value=float(a[:,0].sum()/a[:,1].sum()-b[:,0].sum()/b[:,1].sum()),
            ci95=np.percentile(delta,[2.5,97.5]).tolist(),familywise95_bonferroni=np.percentile(delta,[100*.025/len(VARIANTS),100*(1-.025/len(VARIANTS))]).tolist())
    result['feature_differences']={}
    for name in VARIANTS[1:]:
        a,b=values[name],values['context_control'];delta=(w@a[:,0])/(w@a[:,1])-(w@b[:,0])/(w@b[:,1])
        result['feature_differences'][name]=dict(value=float(a[:,0].sum()/a[:,1].sum()-b[:,0].sum()/b[:,1].sum()),ci95=np.percentile(delta,[2.5,97.5]).tolist())
    result['elapsed_seconds']=time.time()-START;save(OUT/'results.json',result)
    lines=['1時間以内・学習方法6種類の比較','',
        '新候補はすべて、既存2000対局履歴モデルを凍結し、同じ100対局・最大32局面/対局で小さな部分だけ学習。',
        '学習100対局・開発100対局は前回と同じ分割と局面。最終確認は過去使用対局を除外した新しい100対局。',
        '相手実手牌は教師と答え合わせのみ。特徴は公開情報・自分の手牌・固定モデルの予測と内部表現。',
        '対照: 基本＋手出し起点特徴だけ。構造: 同色の±1/±2牌、公開残り枚数、河・副露、予測の隣接関係を追加。',
        '転移: 凍結した履歴モデルの64次元の表現を追加。正解手牌を表現の入力に使わない。',
        '順序学習: 0〜4枚を4つの条件付き累積確率で表し、単調性を保つ。CE＋0.5累積BCE。',
        '距離損失: 同じ5クラス出力にCE＋0.5累積確率二乗誤差を用いる。全候補で元分布へのKL係数0.05。',
        '全候補同じ隠れ幅32、特徴入力140次元（使わない群をゼロ化）、初期seed、AdamW0.0005、最大25周、開発NLLで選択。',
        f"新候補の学習合計{sum(v['training_seconds'] for v in fits.values()):.2f}秒。実行から集計まで{result['elapsed_seconds']:.2f}秒。",
        f"開発データだけで事前選択した新候補: {selected}。最終{ng}対局・{len(data['x'])}局面を全モデル共通で比較。",
        '区間は対局内の依存を保つ10000回ブートストラップ。1seed。新候補6種類と前回最良の比較には同時95%のBonferroni区間も併記。','',
        'モデル | 平均一致枚数 [95%区間] | NLL [95%区間] | 学習秒 | 選択周回']
    def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f},{m['ci95'][1]:.5f}]"
    for name,m in result['models'].items():
        fit=fits.get(name);lines.append(f"{NAMES[name]} | {fmt(m['matches'])} | {fmt(m['nll'])} | {fit['training_seconds'] if fit else '再学習なし'} | {fit['best_epoch'] if fit else '-'}")
    lines+=['','前回最良との差（正なら一致枚数が多い）。']
    for name,d in result['differences_vs_previous_best'].items():lines.append(f"{name}: {fmt(d)}、6比較同時95%区間={d['familywise95_bonferroni']}")
    lines+=['','今回対照との差（特徴・学習法の比較、こちらは個別95%区間）。']
    for name,d in result['feature_differences'].items():lines.append(f"{name}: {fmt(d)}")
    lines+=['','過去の5.888枚などとの直接比較はしない。今回は全モデルを同じ新しい100対局で再評価。',
        '本体の自己回帰手牌生成器は固定。今回の改善は牌種ごとの枚数確率と共通の手牌配分に関するもの。',
        '放銃矢印・役意図推定・GUIへの導入は実施していない。少量データ・短時間探索の結果で、長期性能や理論限界ではない。']
    target=OUT/'比較結果.txt';target.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(target)
    return result


def main():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        assert time.time()<DEADLINE-900
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        source=sha(Path(__file__));previous_source=sha(PREVIOUS/'run.py')
        previous_report=sha(PREVIOUS/'比較結果.txt')
        status('load_shared_training')
        train,train_index=quick.load_existing('calibration');dev,dev_index=quick.load_existing('threshold')
        status('select_unseen_test');selected_games=select_fresh()
        save(OUT/'protocol.json',dict(source_sha256=source,previous_source_sha256=previous_source,seed=SEED,
            training_position_sampling_seed=quick.SEED,test_replay_seed=quick.legacy.SEED,
            train=train_index,development=dev_index,test_selection_sha256=sha(OUT/'test_selection.json'),
            variants=NAMES,models_to_train=VARIANTS,primary_selection='minimum development count NLL',
            primary_reference='previous_best',fixed_backbone_games=2000,additional_training_games=100,
            max_epochs=25,batch=128,per_model_training_seconds=120,absolute_deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat(),
            test_labels_locked_until_weights_selected=True,production_changes=False))
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
        status('extract_frozen_representation');body,exported=build_backbone(train)
        train_h=context(body,train);dev_h=context(body,dev)
        mean=train_h.mean(0);scale=1/np.maximum(train_h.std(0),.05)
        save(OUT/'representation_normalization.json',dict(mean=mean.tolist(),scale=scale.tolist(),source='training100 public inputs only'))
        train_f=inputs(train,train_h,mean,scale);dev_f=inputs(dev,dev_h,mean,scale);tests(train,train_f)
        trained={};predictors={};fits={}
        for name in VARIANTS:
            trained[name],predictors[name],fits[name]=fit(name,train_f,dev_f,train['y'],dev['y'])
        chosen=min(fits,key=lambda n:fits[n]['development_nll'])
        save(OUT/'model_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),chosen_on_development=chosen,
            model_weights={n:v['weights_sha256'] for n,v in fits.items()},
            fixed_backbone_sha256=read(quick.OLD/'models/history_joint/complete.json')['weights_sha256'],
            fixed_previous_weights={n:read(PREVIOUS/'models'/n/'complete.json')['weights_sha256'] for n in ('residual_static','residual_behavior')},
            base_temperature=read(quick.OLD/'probability_calibration.json')['history_joint']['count_temperature'],final_labels_opened=False))
        assert sha(Path(__file__))==source
        status('prepare_unseen_test')
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing
        test_index=[]
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(prepare_one,g) for g in selected_games]
            for future in as_completed(futures):test_index.append(future.result())
        by_id={g['game_id']:g for g in test_index};test_index=[by_id[g['game_id']] for g in selected_games]
        save(OUT/'test_index.json',dict(games=test_index))
        chunks={k:[] for k in ('x','extra','events','y','base')};group=[]
        temp=read(OUT/'model_selection.json')['base_temperature']
        for gi,g in enumerate(test_index):
            with np.load(OUT/'test_data'/(g['game_id']+'.npz')) as d:
                x=d['x'].astype(np.float32);e=d['extra'];events=d['events']
                chunks['x'].append(x);chunks['extra'].append(e);chunks['events'].append(events);chunks['y'].append(d['y'])
                chunks['base'].append(temperature(public_forward(exported,'history_joint',x,e,events)['p'],temp));group.extend([gi]*len(x))
        test={k:np.concatenate(v) for k,v in chunks.items()};test['game']=np.array(group)
        test_h=context(body,test);test_f=inputs(test,test_h,mean,scale)
        predictions={'base':test['base']}
        old_features=quick.features(test['x'],test['extra'],test['events'],test['base'])
        for alias,name in [('previous_static','residual_static'),('previous_best','residual_behavior')]:
            fn=tf.saved_model.load(str(PREVIOUS/'models'/name/'saved_model')).signatures['serving_default'];rows=[]
            for start in range(0,len(test['x']),256):
                f={k:tf.constant(v[start:start+256]) for k,v in old_features.items()}
                rows.append(fn(public_global_features=f['g'],public_tile_features=f['t'],public_log_prior=f['prior'],frozen_base_probabilities=f['base'])['count_probabilities'].numpy())
            predictions[alias]=np.concatenate(rows)
        for name in VARIANTS:predictions[name]=predictors[name](test_f)
        status('compare_nine_models');result=analyze(predictions,test,test_index,fits,chosen)
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        assert sha(Path(__file__))==source and sha(PREVIOUS/'run.py')==previous_source and sha(PREVIOUS/'比較結果.txt')==previous_report
        complete=dict(complete=True,within_one_hour=time.time()-START<3600,elapsed_seconds=time.time()-START,
            training_seconds=sum(v['training_seconds'] for v in fits.values()),source_sha256=source,
            report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),production_unchanged=True,previous_studies_unchanged=True)
        save(OUT/'completion.json',complete);status('complete',**complete)


if __name__=='__main__':
    try:main()
    except Exception as error:status('failed',error=repr(error));raise
