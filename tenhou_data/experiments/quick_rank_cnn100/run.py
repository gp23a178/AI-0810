"""Matched architecture experiment: local rank CNN versus pointwise controls."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util,math,os,sys,time
import numpy as np
OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'quick_river_timing100'
spec=importlib.util.spec_from_file_location('river_parent',PREVIOUS/'run.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
quick=parent.quick
from common import ROOT,read,save,sha,fsync,require_baseline
from evaluate import public_forward,temperature
sys.path.insert(0,str(OUT))
SEED=2026121501
SEEDS=(2026121301,2026121302,2026121303)
TASK_START=datetime(2026,12,15,10,24,44,tzinfo=timezone.utc).timestamp()
DEADLINE=datetime(2026,12,15,11,19,tzinfo=timezone.utc).timestamp()
START=time.time()
NAMES=dict(dense32='河タイミング・全結合32対照',pointwise24='河タイミング・隣牌経路なし24対照',rank_cnn24='河タイミング・同色牌連携CNN24')
CONTRASTS=dict(cnn_vs_matched=('rank_cnn24','pointwise24'),cnn_vs_standard=('rank_cnn24','dense32'),matched_vs_standard=('pointwise24','dense32'))
STRATA=('no_discards','early1_5','middle6_10','late11_plus','closed','open','riichi','not_riichi')

def status(stage,**kw):
    d=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-START,pid=os.getpid())
    d.update(kw);save(OUT/'status.json',d);print(stage,kw,flush=True)

def features(data):return parent.features(parent.shared_features(data),'full_joint')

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
    chosen=read(PREVIOUS/'model_selection.json')['chosen'];older=parent.reference_directories()
    budget=OUT.parent/'quick_training_budget100';s=read(budget/'model_selection.json')['chosen']
    return dict(previous_river=PREVIOUS/'models'/chosen['config']/str(chosen['seed']),previous_budget=budget/'models'/s['config']/str(s['seed']),
        previous_selected=older['previous_selected'],previous_full=older['previous_full'])

def stratum_masks(data):
    turn=np.zeros((len(data['x']),3),int)
    for j in range(3):
        e=data['events'];turn[:,j]=np.where((e[:,:,0]==j+1)&(e[:,:,1]==3),e[:,:,5],0).max(1)
    x=data['x'];riichi=np.stack([x[:,quick.FEATURES.index(f'seat{j}_riichi')]>0 for j in (1,2,3)],1)
    meld=np.stack([x[:,quick.FEATURES.index(f'seat{j}_meld_count')]>0 for j in (1,2,3)],1)
    return dict(no_discards=turn==0,early1_5=(turn>=1)&(turn<=5),middle6_10=(turn>=6)&(turn<=10),late11_plus=turn>=11,
        closed=~meld,open=meld,riichi=riichi,not_riichi=~riichi)

def evaluate_one(p,data,group_ids,ng):
    hands,rows=parent.evaluate_one(p,data,group_ids,ng)
    sizes=data['extra'][:,:3].astype(int)
    assert np.array_equal(hands.sum(-1),sizes),'A displayed hypothesis must not exceed public concealed size'
    assert np.all(hands.sum(1)<=data['x'][:,-35:-1]) and np.all(hands<=4)
    match=np.minimum(hands,data['y']).sum(-1);exact=(hands==data['y']).all(-1)
    extended=np.zeros((ng,8),float);extended[:,:5]=rows
    strata=np.zeros((ng,len(STRATA),4),float);masks=stratum_masks(data)
    for gi in range(ng):
        use=group_ids==gi;extended[gi,5]=sizes[use].sum();extended[gi,6]=exact[use].sum()
        extended[gi,7]=np.sum(hands[use].sum(-1)>sizes[use])
        for si,name in enumerate(STRATA):
            mask=masks[name]&use[:,None]
            strata[gi,si]=[match[mask].sum(),mask.sum(),sizes[mask].sum(),exact[mask].sum()]
    return hands,extended,strata

def fit(config,seed,train,dev,train_y,dev_y):
    import tensorflow as tf
    from rank_models import make_model,PARAMETERS
    active=parent.feature_mask('full_joint')
    model=make_model(config,seed,active)
    sample={k:tf.constant(v[:8]) for k,v in train.items()}
    assert np.allclose(tf.exp(model(sample)).numpy(),train['base'][:8],atol=2e-6)
    assert model.count_params()==PARAMETERS[config]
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
        if (epoch>=4 and bad>=4) or time.monotonic()-start>=180 or time.time()>DEADLINE-900:break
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


def analyze(predictions,data,index,fits,chosen):
    ng=len(index);w=np.random.default_rng(SEED+100).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
    r=dict(test_games=ng,positions=len(data['x']),opponent_hands=len(data['x'])*3,training_games=100,seeds=list(SEEDS),fits=fits,
        selected_on_development=chosen,models={},references={},display_policy='integer hypothesis at public concealed size; no display threshold; never more than concealed size',
        uncertainty='paired whole-game bootstrap conditional on 3 executed training seeds; not probability ensembling')
    def metric(a,b):
        if b.sum()==0:return dict(value=None,ci95=[None,None])
        den=w@b;boot=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        return dict(value=float(a.sum()/b.sum()),ci95=np.nanpercentile(boot,[2.5,97.5]).tolist())
    single={};sub={};values={}
    for key,p in predictions.items():
        hands,rows,strata=evaluate_one(p,data,data['game'],ng)
        with (OUT/'predictions'/f'{key}.npz').open('wb') as out:
            np.savez_compressed(out,p=p,hands=hands,game_metrics=rows,stratum_metrics=strata);out.flush();os.fsync(out.fileno())
        single[key]=rows;sub[key]=strata;status('scored',model=key,matches=float(rows[:,0].sum()/rows[:,1].sum()))
    def summarize(v,s):
        m=dict(matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),mae=metric(v[:,4],v[:,3]),
            match_fraction=metric(v[:,0],v[:,5]),complete_hand_accuracy=metric(v[:,6],v[:,1]),
            over_size_count=int(v[:,7].sum()),strata={})
        for si,name in enumerate(STRATA):
            a=s[:,si];m['strata'][name]=dict(hands=int(a[:,1].sum()),matches=metric(a[:,0],a[:,1]),match_fraction=metric(a[:,0],a[:,2]),complete_hand_accuracy=metric(a[:,3],a[:,1]))
        return m
    for config in NAMES:
        rep=np.asarray([single[f'{config}_{s}'] for s in SEEDS]);v=rep.mean(0);ss=np.mean([sub[f'{config}_{s}'] for s in SEEDS],0);values[config]=v
        m=summarize(v,ss);m.update(name=NAMES[config],parameters=fits[f'{config}_{SEEDS[0]}']['parameters'],
            per_seed_matches=[float(a[:,0].sum()/a[:,1].sum()) for a in rep],selected_epochs=[fits[f'{config}_{s}']['best_epoch'] for s in SEEDS]);r['models'][config]=m
    for reference in ('base',*reference_directories()):
        values[reference]=single[reference];r['references'][reference]=summarize(single[reference],sub[reference])
    den=values['dense32'][:,1]
    def contrast(a,b,family):
        delta=values[a][:,0]-values[b][:,0];boot=(w@delta)/(w@den)
        return dict(value=float(delta.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
            simultaneous95=np.percentile(boot,[100*.025/family,100*(1-.025/family)]).tolist())
    r['primary_contrasts']={}
    for key,(a,b) in CONTRASTS.items():
        m=contrast(a,b,3);m['comparison']=[a,b]
        m['per_seed_values']=[float((single[f'{a}_{s}'][:,0]-single[f'{b}_{s}'][:,0]).sum()/den.sum()) for s in SEEDS];r['primary_contrasts'][key]=m
    for reference in reference_directories():r['vs_'+reference]={c:contrast(c,reference,len(NAMES)) for c in NAMES}
    config,seed=chosen['config'],chosen['seed'];v=single[f'{config}_{seed}'];m=summarize(v,sub[f'{config}_{seed}'])
    m.update(config=config,seed=seed,epoch=fits[f'{config}_{seed}']['best_epoch'],differences={})
    for ref in reference_directories():
        d=v[:,0]-single[ref][:,0];m['differences'][ref]=dict(value=float(d.sum()/den.sum()),ci95=np.percentile((w@d)/(w@den),[2.5,97.5]).tolist())
    r['selected_actual_model']=m;r['elapsed_seconds']=time.time()-START;save(OUT/'results.json',r);return r

def report(r):
    def fmt(m):return '-' if m['value'] is None else f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    lines=['同色牌連携CNN補正100・比較（2026-12-15）','',
        '基礎の履歴2000モデルを凍結し、前回と同じ学習100/開発100対局、各3200局面で補正のみ追加学習。GUI/engineと既存モデルは変更なし。',
        '全構成で入力140、全構造＋河の時期×手出し/ツモ切り、0〜4枚5クラス、CE＋KL0.05、AdamW0.0005、batch128、最大25周、同じseed別局面順序・配分。',
        'dense32は従来の32幅1層4677パラメータ。pointwise24とrank_cnn24は24幅2層と同じ4253パラメータ。',
        '両24モデルは同じ初期重み。5位置のdepthwise convolutionは初期に中心1/周辺0。対照では周辺の経路だけを無効化。CNNは同色の±1/±2へ情報を渡す。色境界と字牌間の隣接は作らず、相手席間でも混ぜない。',
        '総パラメータ数は24モデル間で同じだが、周辺経路の有効自由度は異なる。32幅対照との比較には層数と規模の違いも含む。',
        '画面向けの予測は伏せ牌枚数を超えない。本比較では全方式とも伏せ牌枚数と等しい整数仮手牌を出し、閾値で一部を隠さない。34牌種の保有可能性一覧を予測牌列として扱わない。',
        '予測分布に34牌種の可能性が残ることと、画面用仮手牌に34牌種全部を並べることは別。配分は同種牌4枚・公開残り枚数・3人間の共有制約も守る。',
        f"新規最終{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。全構成と固定参照が同じ局面。",
        '3seedの評価値平均であり、確率を平均したアンサンブルではない。固定参照は各1モデル。対局単位10000回ブートストラップ、観測seedに条件付けた区間。',
        '平均一致枚数は予測・実枚数の小さい方の合計。比率は一致枚数/実際の伏せ牌数で、0枚の正解を水増しに使わない。全手牌完全一致率は別に評価する。',
        f"学習合計{sum(v['training_seconds'] for v in r['fits'].values()):.2f}秒、実行開始から集計{r['elapsed_seconds']:.2f}秒（コード作成・追加検査を除く）。",'',
        '構成 | パラメータ数 | 平均一致枚数 [95%区間] | NLL [95%区間] | 一致割合 | 完全一致率 | 枚数超過件数 | seed別一致枚数']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {m['parameters']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {fmt(m['match_fraction'])} | {fmt(m['complete_hand_accuracy'])} | {m['over_size_count']} | {m['per_seed_matches']}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | - | {fmt(m['matches'])} | {fmt(m['nll'])} | {fmt(m['match_fraction'])} | {fmt(m['complete_hand_accuracy'])} | {m['over_size_count']}")
    lines+=['','base=履歴2000、previous_river=河タイミング全結合、previous_budget=前回の学習上限/一致枚数事前選択、previous_selected=以前の事前選択PRV、previous_full=以前の全構造。',
        '主対比は3つ。3比較同時95%区間で判断する。正なら左が一致枚数で有利。']
    for key,m in r['primary_contrasts'].items():lines.append(f"{key} {m['comparison']}: {fmt(m)}、同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}")
    lines+=['','巡目群は相手の公開打牌番号0、1〜5、6〜10、11以降。副露・立直も公開状態から層別。局面群が異なる集計であり、1局ごと必ず精度が上昇する証拠ではない。']
    for c,m in r['models'].items():
        for group,g in m['strata'].items():lines.append(f"{c} {group}: hands={g['hands']}, matches={fmt(g['matches'])}, fraction={fmt(g['match_fraction'])}, exact={fmt(g['complete_hand_accuracy'])}")
    for ref in reference_directories():
        lines+=['',ref+'との差（3方式同時区間）']
        for c,m in r['vs_'+ref].items():lines.append(f"{c}: {fmt(m)}、同時95%区間={m['simultaneous95']}")
    lines+=['','最終正解展開前に3seed平均開発NLLで構成、同構成の開発NLLでseedを選択。',str(r['selected_actual_model']),
        '入力は公開状態・自分の手牌・過去公開イベント・凍結予測のみ。相手の実手牌は教師・採点のみ。思考時間の特徴、候補の逐次更新、危険度/将来テンパイの新規学習は今回まだ行っていない。',
        '過去の別最終対局の絶対値と比較しない。既存固定参照も今回の同一局面で再評価している。']
    p=OUT/'比較結果.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)

def main():
    import fcntl
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        assert time.time()<DEADLINE-1800
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        source=sha(Path(__file__));dependencies={str(p):sha(p) for p in (OUT/'rank_models.py',PREVIOUS/'run.py',PREVIOUS/'history_features.py',PREVIOUS/'model_selection.json',
            parent.PREVIOUS/'run.py',parent.methods.PREVIOUS/'run.py',parent.PRIOR/'model_selection.json',parent.STRUCTURE/'model_selection.json',
            OUT.parent/'quick_training_budget100/model_selection.json')}
        status('load_common_data');train,train_index=quick.load_existing('calibration');dev,dev_index=quick.load_existing('threshold')
        status('select_unseen_games');selected_games=select_test()
        save(OUT/'protocol.json',dict(source_sha256=source,dependency_hashes=dependencies,configs=NAMES,seeds=SEEDS,train=train_index,development=dev_index,
            training_position_seed=quick.SEED,test_replay_seed=quick.legacy.SEED,test_selection_sha256=sha(OUT/'test_selection.json'),
            primary_contrasts=CONTRASTS,additional_training_games=100,frozen_backbone_games=2000,max_points_per_game=32,max_epochs=25,batch=128,
            parameters=dict(dense32=4677,pointwise24=4253,rank_cnn24=4253),strata=STRATA,
            display_constraint='at most public concealed size; exact size used for all comparisons; no threshold suppression',
            actual_model_selection='minimum mean development NLL config then minimum development NLL seed',
            prior_references={k:str(v) for k,v in reference_directories().items()},production_changes=False,
            task_start_utc=datetime.fromtimestamp(TASK_START,timezone.utc).isoformat(),deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat()))
        train_f=features(train);dev_f=features(dev)
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
        predictors={};fits={}
        for seed in SEEDS:
            for config in NAMES:
                key=f'{config}_{seed}';predictors[key],fits[key]=fit(config,seed,train_f,dev_f,train['y'],dev['y'])
            save(OUT/'training_sweeps.json',dict(executed_seeds=list(SEEDS[:list(SEEDS).index(seed)+1]),completed_models=list(fits)))
        config=min(NAMES,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]));seed=min(SEEDS,key=lambda s:fits[f'{config}_{s}']['development_nll'])
        chosen=dict(config=config,seed=seed)
        save(OUT/'model_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),executed_seeds=SEEDS,chosen=chosen,
            weights={k:i['weights_sha256'] for k,i in fits.items()},reference_weights={k:sha(v/'best.weights.h5') for k,v in reference_directories().items()},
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
        backbone=tf.saved_model.load(str(quick.OLD/'models/history_joint/saved_model'));chunks={k:[] for k in ('x','extra','events','y','base')};groups=[];temp=read(OUT/'model_selection.json')['base_temperature']
        for gi,g in enumerate(index):
            with np.load(OUT/'test_data'/(g['game_id']+'.npz')) as d:
                x=d['x'].astype(np.float32);extra=d['extra'];events=d['events']
                for k,v in dict(x=x,extra=extra,events=events,y=d['y']).items():chunks[k].append(v)
                chunks['base'].append(temperature(public_forward(backbone,'history_joint',x,extra,events)['p'],temp));groups.extend([gi]*len(x))
        data={k:np.concatenate(v) for k,v in chunks.items()};data['game']=np.array(groups);test_f=features(data)
        predictions={'base':data['base']}
        for key,directory in reference_directories().items():
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            predictions[key]=np.concatenate([fn(public_features=tf.constant(test_f['t'][i:i+256]),public_log_prior=tf.constant(test_f['prior'][i:i+256]),
                frozen_probabilities=tf.constant(test_f['base'][i:i+256]))['count_probabilities'].numpy() for i in range(0,len(data['x']),256)])
        for key,fn in predictors.items():predictions[key]=fn(test_f)
        (OUT/'predictions').mkdir(exist_ok=True);status('evaluate',models=len(predictions))
        r=analyze(predictions,data,index,fits,chosen);report(r)
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        assert source==sha(Path(__file__))
        for p,h in dependencies.items():assert sha(Path(p))==h
        done=dict(complete=True,within_one_hour=time.time()-TASK_START<3600,task_elapsed_seconds=time.time()-TASK_START,elapsed_seconds=time.time()-START,
            training_seconds=sum(i['training_seconds'] for i in fits.values()),trained_models=9,seeds=SEEDS,
            source_sha256=source,report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),production_unchanged=True,previous_studies_unchanged=True)
        save(OUT/'completion.json',done);status('complete',**done)

if __name__=='__main__':
    try:main()
    except Exception as error:status('failed',error=repr(error));raise
