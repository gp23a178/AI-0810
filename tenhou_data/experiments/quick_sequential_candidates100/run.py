"""CNN-based proposals with public-event sequential filtering and matched calibration."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util,hashlib,math,os,sys,time
import numpy as np
OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'quick_rank_cnn100'
spec=importlib.util.spec_from_file_location('cnn_parent',PREVIOUS/'run.py')
cnn=importlib.util.module_from_spec(spec);spec.loader.exec_module(cnn)
quick=cnn.quick
from common import read,save,sha,fsync,require_baseline
from evaluate import public_forward,temperature
sys.path.insert(0,str(OUT))
from particles import PARTICLES,game_candidates
SEED=2026121502
SEEDS=(2026121301,2026121302,2026121303)
TASK_START=datetime(2026,12,15,10,51,56,tzinfo=timezone.utc).timestamp()
DEADLINE=datetime(2026,12,15,11,46,tzinfo=timezone.utc).timestamp()
START=time.time()
TRAINED=('calibration','independent','sequential')
NAMES=dict(cnn='同色牌連携CNN・固定',calibration='CNN＋追加確率補正',independent='CNN＋毎回独立の128候補',sequential='CNN＋逐次更新128候補')
CONTRASTS=dict(sequential_vs_independent=('sequential','independent'),sequential_vs_calibration=('sequential','calibration'),sequential_vs_cnn=('sequential','cnn'))
STRATA=cnn.STRATA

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

def features(data):return cnn.features(data)
def evaluate_one(p,data,group_ids,ng):return cnn.evaluate_one(p,data,group_ids,ng)

def reference_directories():
    chosen=read(PREVIOUS/'model_selection.json')['chosen']
    return dict(previous_cnn=PREVIOUS/'models'/chosen['config']/str(chosen['seed']))

def public_context(data):
    e=data['events'];turn=np.stack([np.where((e[:,:,0]==j)&(e[:,:,1]==3),e[:,:,5],0).max(1) for j in (1,2,3)],1)
    x=data['x'];meld=np.stack([x[:,quick.FEATURES.index(f'seat{j}_meld_count')] for j in (1,2,3)],1)
    riichi=np.stack([x[:,quick.FEATURES.index(f'seat{j}_riichi')] for j in (1,2,3)],1)
    return np.stack([np.ones_like(turn),turn/24,meld/4,riichi],-1).astype(np.float32)

def cnn_predictions(data):
    import tensorflow as tf
    f=features(data);result=[]
    for seed in SEEDS:
        fn=tf.saved_model.load(str(PREVIOUS/'models/rank_cnn24'/str(seed)/'saved_model')).signatures['serving_default']
        result.append(np.concatenate([fn(public_features=tf.constant(f['t'][i:i+256]),public_log_prior=tf.constant(f['prior'][i:i+256]),
            frozen_probabilities=tf.constant(f['base'][i:i+256]))['count_probabilities'].numpy() for i in range(0,len(data['x']),256)]))
    return np.asarray(result)

def existing_specs(role,index):
    by_id={g['game_id']:g for g in read(quick.OLD/'datasets.json')[role]};specs=[]
    for g in index:
        with np.load(quick.OLD/'data'/role/(g['game_id']+'.npz')) as d:
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{quick.SEED}:{g["game_id"]}'.encode()).digest()[:8],'big'))
            ix=np.sort(rng.choice(len(d['x']),min(len(d['x']),32),replace=False));states=d['state_index'][ix]
            assert len(states)==g['positions']
        specs.append((by_id[g['game_id']],states))
    return specs

def candidate_worker(role,game,states,remaining,sizes,prob):
    start=time.monotonic();c,stats=game_candidates(game,states,remaining,sizes,prob,SEEDS)
    directory=OUT/'candidate_data'/role;directory.mkdir(parents=True,exist_ok=True)
    path=directory/(game['game_id']+'.npz')
    with path.open('wb') as f:np.savez_compressed(f,**c,states=states);f.flush();os.fsync(f.fileno())
    meta=dict(game_id=game['game_id'],positions=len(states),npz_sha256=sha(path),seconds=time.monotonic()-start,filter_stats=stats)
    save(path.with_suffix('.json'),meta);return meta

def prepare_candidates(role,data,index,specs,prob):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    import multiprocessing
    tick=time.monotonic();futures=[];offset=0;metadata=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for g,(game,states) in zip(index,specs):
            n=g['positions'];end=offset+n
            futures.append(pool.submit(candidate_worker,role,game,states,data['x'][offset:end,-35:-1].astype(int),
                data['extra'][offset:end,:3].astype(int),prob[:,offset:end]));offset=end
        for future in as_completed(futures):
            metadata.append(future.result())
            if len(metadata)%25==0:status('candidates',role=role,games=len(metadata),seconds=round(time.monotonic()-tick,2))
    assert offset==len(data['x']);by_id={g['game_id']:g for g in metadata};metadata=[by_id[g['game_id']] for g in index]
    save(OUT/f'{role}_candidate_index.json',dict(games=metadata,elapsed_seconds=time.monotonic()-tick,particles=PARTICLES,seeds=SEEDS))
    arrays={mode:[] for mode in ('independent','sequential')}
    for g in index:
        with np.load(OUT/'candidate_data'/role/(g['game_id']+'.npz')) as d:
            for mode in arrays:arrays[mode].append(d[mode])
    return {k:np.concatenate(v,axis=1) for k,v in arrays.items()}

def input_features(mode,seed_index,data,prob,candidates):
    base=prob[seed_index];context=public_context(data)
    if mode=='calibration':
        counts=np.zeros((len(base),PARTICLES,3,34),np.uint8);scores=np.zeros((len(base),PARTICLES),np.float32)
    else:
        counts=candidates[mode][seed_index];scores=[]
        for start in range(0,len(base),128):
            c=counts[start:start+128];logp=np.log(np.maximum(base[start:start+128],1e-30))
            selected=logp[np.arange(len(c))[:,None,None,None],np.arange(3)[None,None,:,None],np.arange(34)[None,None,None,:],c]
            scores.append(selected.sum((2,3))/3)
        scores=np.concatenate(scores).astype(np.float32)
    return dict(cnn=base.astype(np.float32),context=context,counts=counts,scores=scores)

def fit(mode,seed,train_f,dev_f,train_y,dev_y):
    import tensorflow as tf
    from fusion_model import Fusion
    tf.keras.utils.set_random_seed(seed);model=Fusion(mode);sample={k:tf.constant(v[:8]) for k,v in train_f.items()};model(sample)
    assert model.count_params()==9
    optimizer=tf.keras.optimizers.AdamW(.0005,weight_decay=1e-4);optimizer.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(f,y):
        with tf.GradientTape() as tape:
            logp=model(f);ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*logp,-1))
            kl=tf.reduce_mean(tf.reduce_sum(f['cnn']*(tf.math.log(tf.maximum(f['cnn'],1e-30))-logp),-1));loss=ce+.05*kl
        grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.)
        optimizer.apply_gradients(zip(grads,model.trainable_variables));return loss
    def predict(f):return np.concatenate([tf.exp(model({k:tf.constant(v[i:i+128]) for k,v in f.items()})).numpy() for i in range(0,len(f['cnn']),128)])
    directory=OUT/'models'/mode/str(seed);directory.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();best=math.inf;best_epoch=0;bad=0;history=[]
    for epoch in range(25):
        order=np.random.default_rng(seed+epoch).permutation(len(train_y));losses=[]
        for start_batch in range(0,len(order),128):
            ix=order[start_batch:start_batch+128];loss=float(step({k:tf.constant(v[ix]) for k,v in train_f.items()},tf.constant(train_y[ix])).numpy())
            assert math.isfinite(loss);losses.append(loss)
        p=predict(dev_f);nll=float(-np.log(np.maximum(np.take_along_axis(p,dev_y[...,None],-1)[...,0],1e-10)).mean())
        assert math.isfinite(nll);history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),development_nll=nll))
        if nll<best-1e-5:best=nll;best_epoch=epoch+1;bad=0;model.save_weights(directory/'best.weights.h5');fsync(directory/'best.weights.h5')
        else:bad+=1
        if bad==2:optimizer.learning_rate.assign(float(optimizer.learning_rate.numpy())*.5)
        if (epoch>=4 and bad>=4) or time.monotonic()-start>=180 or time.time()>DEADLINE-900:break
    seconds=time.monotonic()-start;model.load_weights(directory/'best.weights.h5')
    module=tf.Module();module.export_variables=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,3,34,5],tf.float32,name='cnn_probabilities'),tf.TensorSpec([None,3,4],tf.float32,name='public_context'),
        tf.TensorSpec([None,PARTICLES,3,34],tf.uint8,name='candidate_counts'),tf.TensorSpec([None,PARTICLES],tf.float32,name='candidate_scores')])
    def infer(cnn_probabilities,public_context,candidate_counts,candidate_scores):
        return dict(count_probabilities=tf.exp(model(dict(cnn=cnn_probabilities,context=public_context,counts=candidate_counts,scores=candidate_scores))))
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for p in (directory/'saved_model').rglob('*'):
        if p.is_file():fsync(p)
    fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
    actual=fn(cnn_probabilities=sample['cnn'],public_context=sample['context'],candidate_counts=sample['counts'],candidate_scores=sample['scores'])['count_probabilities'].numpy()
    assert np.allclose(actual,predict({k:v[:8] for k,v in train_f.items()}),atol=1e-6)
    info=dict(config=mode,seed=seed,parameters=4262,trainable_parameters=9,frozen_cnn_parameters=4253,training_games=100,training_positions=len(train_y),
        frozen_backbone_games=2000,frozen_cnn_training_games=100,epochs=len(history),best_epoch=best_epoch,development_nll=best,
        training_seconds=seconds,history=history,weights_sha256=sha(directory/'best.weights.h5'),export_parity=True,
        alpha=float(model.alpha.numpy()),gate=model.gate.numpy().tolist(),count_bias=model.bias.numpy().tolist())
    save(directory/'complete.json',info);status('trained',mode=mode,seed=seed,seconds=round(seconds,2),development_nll=best)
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
    den=values['cnn'][:,1]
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
    r['selected_actual_model']=m;r['candidate_diagnostics']={}
    from collections import Counter
    for role in ('training','development','final'):
        meta=read(OUT/f'{role}_candidate_index.json');totals=Counter()
        for g in meta['games']:
            for stats in g['filter_stats']:totals.update(stats)
        totals=dict(totals);totals['mean_ess']=totals.get('ess_sum',0)/max(totals.get('ess_events',0),1)
        r['candidate_diagnostics'][role]=dict(elapsed_seconds=meta['elapsed_seconds'],totals=totals)
    ctx=public_context(data)
    for mode in TRAINED:
        r['models'][mode]['mean_candidate_gate']=float(np.mean([np.clip(np.einsum('noc,c->no',ctx,fits[f'{mode}_{s}']['gate']),0,1).mean() for s in SEEDS]))
    r['elapsed_seconds']=time.time()-START;save(OUT/'results.json',r);return r

def report(r):
    def fmt(m):return '-' if m['value'] is None else f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    lines=['CNN＋候補手牌の逐次更新128・比較（2026-12-15）','',
        '学習済みCNN3seedと基礎履歴2000モデルは全方式で共通に固定。追加部分を前回と同じ学習100対局/開発100対局、各3200局面で学習。',
        '元CNNは既に同じ100対局・最大25周で学習済み。追加補正は各3方式とも9パラメータ・最大25周・AdamW0.0005・batch128・CE＋KL0.05で一致。固定CNN自体は追加学習なし。',
        '直接のCNN比較には追加補正の学習も含まれるため、追加確率補正のみと毎回独立候補の対照を置き、逐次履歴を引き継ぐ効果を切り分ける。',
        '全方式で同じCNN入力・対象局面・0〜4枚確率・共有残枚数/伏せ牌枚数制約・最大期待一致枚数配分。表示閾値で枚数を隠さず、伏せ牌枚数を超える予測は許さない。',
        '逐次候補は各seed128組、3人の仮手牌を同時に持つ。相手の非公開ツモ牌は積分または推定し、実際のツモ内容を入力しない。',
        'ツモ切りでは伏せ牌を保ち、手出しでは推定ツモを加えて既存牌を取り除く。チー/ポン/明槓は公開催牌を取り除き、暗槓/加槓は不足分を満たす推定ツモを条件付きで扱う。局切替でリセット。',
        '候補の実効数が64未満なら再標本化し16組を過去CNNに基づき再生成。予測時は32組を現在CNNに基づき再生成し96組の履歴を残す。支持候補が0なら全再生成。',
        '再生成は近似であり、全候補が過去の全行動に厳密に整合する事後分布とは主張しない。現在の公開物理制約は常に守り、全再生成等の回数を記録する。',
        '候補はCNN期待枚数を使って制約内で提案し、現在CNNによる適合度の温度と候補/元CNNの融合率、4クラス補正を計9パラメータで学習する。独立候補も同じ128組と同じ融合器。',
        f"未使用最終{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。最終正解は選択固定後に展開。",
        '新方式の数値は3seedの評価値平均、確率アンサンブルではない。独立な最終対局数は100であり、seed数で水増ししない。',
        '区間は同じ対局を全方式/seedで対応させた10000回ブートストラップで、観測seedに条件付けた区間。',
        f"追加学習合計{sum(v['training_seconds'] for v in r['fits'].values()):.2f}秒。実行開始から集計{r['elapsed_seconds']:.2f}秒（コード作成・追加検査を除く）。",'',
        '方式 | 合計パラメータ数（基礎2000除外） | 平均一致枚数 [95%区間] | NLL [95%区間] | 一致割合 | 完全一致率 | 枚数超過 | seed別一致枚数']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {m['parameters']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {fmt(m['match_fraction'])} | {fmt(m['complete_hand_accuracy'])} | {m['over_size_count']} | {m['per_seed_matches']}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | - | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','事前主対比は逐次−独立、逐次−追加補正のみ、逐次−固定CNNの3つ。3比較同時95%区間を使う。']
    for key,m in r['primary_contrasts'].items():lines.append(f"{key}: {fmt(m)}、同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}")
    lines+=['','再生成/実効候補数（3seed合計）']
    for role,m in r['candidate_diagnostics'].items():lines.append(role+': '+str(m))
    lines+=['','学習した候補融合率の最終局面平均']
    for mode in TRAINED:lines.append(mode+': '+str(r['models'][mode]['mean_candidate_gate']))
    lines+=['','巡目別・局面別（集団の比較であり1局面ごとの単調改善を意味しない）']
    for c,m in r['models'].items():
        for name,g in m['strata'].items():lines.append(f"{c} {name}: hands={g['hands']}, matches={fmt(g['matches'])}, fraction={fmt(g['match_fraction'])}, exact={fmt(g['complete_hand_accuracy'])}")
    lines+=['','逐次モデルのseedは最終正解を開く前に開発NLLだけで選択。最終結果で他のモデルに選び直さない。',str({k:v for k,v in r['selected_actual_model'].items() if k!='strata'}),
        '相手の実手牌は教師/採点だけ。候補生成は公開イベント、観測者の自分の初期手牌、公開サイズ/残枚数、過去から現在までのCNN予測だけを使う。',
        'GUI/engine・既存モデルは変更なし。思考時間・役意図・将来テンパイ/合法ロンの追加学習は今回未実装。完全一致は稀で、0件のbootstrap区間0幅は母集団0確定を意味しない。']
    p=OUT/'比較結果.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)


def main():
    import fcntl
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists():print('Already complete');return
        assert time.time()<DEADLINE-1800
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        source=sha(Path(__file__));deps={str(p):sha(p) for p in (OUT/'particles.py',OUT/'fusion_model.py',PREVIOUS/'run.py',PREVIOUS/'rank_models.py',PREVIOUS/'model_selection.json',
            cnn.PREVIOUS/'run.py',cnn.PREVIOUS/'history_features.py',cnn.parent.PREVIOUS/'run.py',cnn.parent.methods.PREVIOUS/'run.py')}
        cnn_hashes={str(seed):sha(PREVIOUS/'models/rank_cnn24'/str(seed)/'best.weights.h5') for seed in SEEDS}
        status('load_common_data');train,train_index=quick.load_existing('calibration');dev,dev_index=quick.load_existing('threshold')
        status('select_unseen_games');selected_games=select_test()
        save(OUT/'protocol.json',dict(source_sha256=source,dependency_hashes=deps,cnn_weight_hashes=cnn_hashes,train=train_index,development=dev_index,seeds=SEEDS,
            training_position_seed=quick.SEED,test_replay_seed=quick.legacy.SEED,test_selection_sha256=sha(OUT/'test_selection.json'),primary_contrasts=CONTRASTS,
            particles=PARTICLES,public_event_updates=['hidden_draw_integrated','tedashi','tsumogiri','chi','pon','ankan','daiminkan','kakan','own_known_draw','dora'],
            full_cnn_frozen=True,all_added_models_trainable_parameters=9,additional_training_games=100,max_epochs=25,batch=128,learning_rate=.0005,
            candidate_refresh=dict(on_resampling=16,on_query=32,full_reset_when_no_support=True),
            candidate_scoring='tempered current CNN compatibility at query, learned geometric fusion; approximate filter, not exact Bayesian posterior',
            actual_model_selection='sequential seed chosen by development NLL before final labels; controls not used to replace it after final',
            final_comparison='same physical maximum-expected-overlap allocation; no threshold suppression; count cannot exceed concealed size',
            production_changes=False,task_start_utc=datetime.fromtimestamp(TASK_START,timezone.utc).isoformat(),deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat()))
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
        status('cnn_common_predictions');train_prob=cnn_predictions(train);dev_prob=cnn_predictions(dev)
        status('prepare_training_candidates');train_c=prepare_candidates('training',train,train_index,existing_specs('calibration',train_index),train_prob)
        status('prepare_development_candidates');dev_c=prepare_candidates('development',dev,dev_index,existing_specs('threshold',dev_index),dev_prob)
        fits={};predictors={}
        for si,seed in enumerate(SEEDS):
            old=read(PREVIOUS/'models/rank_cnn24'/str(seed)/'complete.json');nll=float(-np.log(np.maximum(np.take_along_axis(dev_prob[si],dev['y'][...,None],-1)[...,0],1e-10)).mean())
            fits[f'cnn_{seed}']=dict(config='cnn',seed=seed,parameters=4253,trainable_parameters=0,best_epoch=old['best_epoch'],development_nll=nll,training_seconds=0.,weights_sha256=cnn_hashes[str(seed)])
            for mode in TRAINED:
                train_f=input_features(mode,si,train,train_prob,train_c);dev_f=input_features(mode,si,dev,dev_prob,dev_c)
                key=f'{mode}_{seed}';predictors[key],fits[key]=fit(mode,seed,train_f,dev_f,train['y'],dev['y']);del train_f,dev_f
            save(OUT/'training_sweeps.json',dict(executed_seeds=list(SEEDS[:si+1]),completed_models=list(predictors)))
        chosen=dict(config='sequential',seed=min(SEEDS,key=lambda s:fits[f'sequential_{s}']['development_nll']))
        save(OUT/'model_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),chosen=chosen,executed_seeds=SEEDS,
            weights={k:v['weights_sha256'] for k,v in fits.items()},cnn_weights=cnn_hashes,base_weights_sha256=read(quick.OLD/'models/history_joint/complete.json')['weights_sha256'],
            base_temperature=read(quick.OLD/'probability_calibration.json')['history_joint']['count_temperature'],final_labels_opened=False))
        assert source==sha(Path(__file__))
        del train,dev,train_prob,dev_prob,train_c,dev_c
        import gc;gc.collect()
        status('prepare_unseen_test',chosen=chosen)
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
            index=[f.result() for f in as_completed([pool.submit(prepare_one,g) for g in selected_games])]
        by_id={g['game_id']:g for g in index};index=[by_id[g['game_id']] for g in selected_games];save(OUT/'test_index.json',dict(games=index))
        backbone=tf.saved_model.load(str(quick.OLD/'models/history_joint/saved_model'));chunks={k:[] for k in ('x','extra','events','y','base')};groups=[];specs=[]
        temp=read(OUT/'model_selection.json')['base_temperature']
        for gi,(g,game) in enumerate(zip(index,selected_games)):
            with np.load(OUT/'test_data'/(g['game_id']+'.npz')) as d:
                x=d['x'].astype(np.float32);extra=d['extra'];events=d['events']
                for k,v in dict(x=x,extra=extra,events=events,y=d['y']).items():chunks[k].append(v)
                chunks['base'].append(temperature(public_forward(backbone,'history_joint',x,extra,events)['p'],temp));groups.extend([gi]*len(x));specs.append((game,d['state_index'].copy()))
        data={k:np.concatenate(v) for k,v in chunks.items()};data['game']=np.array(groups)
        test_prob=cnn_predictions(data);test_c=prepare_candidates('final',data,index,specs,test_prob)
        predictions={'base':data['base'],'previous_cnn':test_prob[list(SEEDS).index(read(PREVIOUS/'model_selection.json')['chosen']['seed'])]}
        for si,seed in enumerate(SEEDS):
            predictions[f'cnn_{seed}']=test_prob[si]
            for mode in TRAINED:predictions[f'{mode}_{seed}']=predictors[f'{mode}_{seed}'](input_features(mode,si,data,test_prob,test_c))
        (OUT/'predictions').mkdir(exist_ok=True);status('evaluate',models=len(predictions));r=analyze(predictions,data,index,fits,chosen);report(r)
        require_baseline();assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
        assert source==sha(Path(__file__))
        for p,h in deps.items():assert sha(Path(p))==h
        for seed,h in cnn_hashes.items():assert sha(PREVIOUS/'models/rank_cnn24'/seed/'best.weights.h5')==h
        done=dict(complete=True,within_one_hour=time.time()-TASK_START<3600,task_elapsed_seconds=time.time()-TASK_START,elapsed_seconds=time.time()-START,
            training_seconds=sum(v['training_seconds'] for v in fits.values()),new_models=9,frozen_cnn_models=3,source_sha256=source,
            report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),production_unchanged=True,previous_studies_unchanged=True)
        save(OUT/'completion.json',done);status('complete',**done)

if __name__=='__main__':
    try:main()
    except Exception as error:status('failed',error=repr(error));raise
