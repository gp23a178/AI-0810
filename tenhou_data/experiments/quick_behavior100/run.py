"""Time-bounded public-feature experiments; production and previous research are read-only."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
import numpy as np

OUT = Path(__file__).resolve().parent
OLD = OUT.parent/'history_joint2000'
sys.path.insert(0, str(OLD))
import common as legacy
from common import ROOT, read, save, sha, fsync, require_baseline
from evaluate import temperature
from pifw_tehai_yosoku import feature_names

SEED = 2026121203
POINTS = 32
DEADLINE = datetime(2026,12,12,10,55,tzinfo=timezone.utc).timestamp()
NAMES = dict(reference='既存履歴モデル2000・固定参照', small_static='小型100・基本特徴',
    small_behavior='小型100・手出し起点特徴', residual_static='履歴固定＋局面補正100',
    residual_behavior='履歴固定＋手出し起点補正100')
VARIANTS = tuple(n for n in NAMES if n != 'reference')
FEATURES = feature_names('counts')
START = time.time()


def status(stage, **kw):
    value=dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.time()-START, pid=os.getpid())
    value.update(kw)
    save(OUT/'status.json', value)
    print(stage, kw, flush=True)


def behavior(events):
    """Fourteen public timing statistics and the last tedashi kind, per opponent."""
    result = np.zeros((len(events),3,48), np.float32)
    for i, padded in enumerate(events):
        e = padded[padded[:,1] != 0]
        for j in range(3):
            seat = e[:,0] == j+1
            disc = np.flatnonzero(seat & (e[:,1] == 3))
            ted = disc[(e[disc,3] & 1) == 0]
            calls = np.flatnonzero(seat & (e[:,1] >= 5) & (e[:,1] <= 9))
            reach = np.flatnonzero(seat & (e[:,1] == 10))
            lt, lc = int(ted[-1]) if len(ted) else -1, int(calls[-1]) if len(calls) else -1
            run = 0
            for k in disc[::-1]:
                if k < lc or not (e[k,3] & 1): break
                run += 1
            tile = int(e[lt,2]) if lt >= 0 else 0
            recent = (e[disc[-4:],3] & 1) if len(disc) else np.zeros(0)
            result[i,j,:14] = [len(disc)/24, len(ted)/24, lt >= 0,
                np.sum(disc > lt)/24 if lt >= 0 else len(disc)/24, run/24,
                recent.mean() if len(recent) else 0, (1-recent).mean() if len(recent) else 0,
                (len(e)-1-lt)/256 if lt >= 0 else 1, lc >= 0,
                (len(e)-1-lc)/256 if lc >= 0 else 1, lt >= 0 and lt > lc,
                ((tile-1)%9+1)/9 if 1 <= tile <= 27 else 0, tile >= 28, len(reach)>0]
            if tile: result[i,j,14+tile-1] = 1
    return result


def prior(x, extra):
    r = x[:,-35:-1].astype(int)[:,None,:,None]
    total = r.sum(2,keepdims=True)
    need = extra[:,:3].astype(int)[:,:,None,None]
    k = np.arange(5)[None,None,None,:]
    lf = np.r_[0., np.cumsum(np.log(np.arange(1,137)))]
    def choose(a,b):
        a,b = np.broadcast_arrays(a,b)
        a = np.clip(a,0,136).astype(int); b = np.minimum(np.maximum(b,0),a).astype(int)
        return lf[a]-lf[b]-lf[a-b]
    valid = (k<=r)&(k<=need)&(need-k<=total-r)&(need>=0)
    return np.where(valid,choose(r,k)+choose(total-r,need-k)-choose(total,need),-1e9).astype(np.float32)


def features(x, extra, events, base):
    b = behavior(events)
    g = np.concatenate([x.astype(np.float32),extra,b.reshape(len(x),-1)],1)
    n = len(x); shape=(n,3,34,1)
    def field(v): return np.broadcast_to(np.asarray(v,np.float32),shape)
    riichi = np.stack([x[:,FEATURES.index(f'seat{j}_riichi')] for j in (1,2,3)],1)
    meld = np.stack([x[:,FEATURES.index(f'seat{j}_meld_count')] for j in (1,2,3)],1)
    tile = np.arange(34)[None,None,:,None]
    seat = np.broadcast_to(np.eye(3)[None,:,None,:],(n,3,34,3))
    t = np.concatenate([base,np.log(np.maximum(base,1e-8))/12,
        field(x[:,-35:-1][:,None,:,None]/4), field(extra[:,:3,None,None]/13),
        field(riichi[:,:,None,None]),field(meld[:,:,None,None]/4),field(b[:,:,0,None,None]),
        field(extra[:,3,None,None,None]/70),field((tile%9+1)/9*(tile<27)),
        field(tile>=27),field(((tile%9==0)|(tile%9==8))&(tile<27)),seat],-1).astype(np.float32)
    assert t.shape[-1] == 22
    last = np.argmax(b[:,:,14:],-1)[:,:,None,None]
    known = b[:,:,2,None,None]>0
    same_suit = (last<27)&(tile<27)&(last//9==tile//9)&known
    relation = np.concatenate([field((last==tile)&known),field(same_suit),
        field(same_suit&(np.abs(last-tile)==1)),field(same_suit&(np.abs(last-tile)==2))],-1)
    stats = np.broadcast_to(b[:,:,:14][:,:,None,:],(n,3,34,14))
    t = np.concatenate([t,stats,relation],-1).astype(np.float32)
    return dict(g=g,t=t,prior=prior(x,extra),base=base.astype(np.float32))


def load_existing(role):
    marker = read(OLD/'data'/role/'complete.json')
    arrays = {k:[] for k in ('x','extra','events','y','base')}; ids=[]
    temp = read(OLD/'probability_calibration.json')['history_joint']['count_temperature']
    games=[]
    for gi, game in enumerate(marker['games']):
        name=game['game_id']+'.npz'
        p = OLD/'data'/role/name; q = OLD/'predictions'/role/'history_joint'/name
        meta=read(q.with_suffix('.json'))
        assert sha(p)==game['npz_sha256'] and sha(q)==meta['sha256']
        assert meta['fingerprint']['model']==read(OLD/'models/history_joint/complete.json')['weights_sha256']
        with np.load(p) as d, np.load(q) as predictions:
            n=len(d['x']); rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{SEED}:{game["game_id"]}'.encode()).digest()[:8],'big'))
            ix=np.sort(rng.choice(n,min(n,POINTS),replace=False))
            for key in ('x','extra','events','y'): arrays[key].append(d[key][ix])
            arrays['base'].append(temperature(predictions['p'][ix],temp))
        ids.extend([gi]*len(ix)); games.append(dict(game_id=game['game_id'],positions=len(ix),source_npz_sha256=game['npz_sha256']))
    data={k:np.concatenate(v) for k,v in arrays.items()}; data['game']=np.array(ids)
    return data,games


def select_test():
    import pifw_ron_arrow_audit as audit
    import pifw_moderu_seisei as training
    import re
    old=read(OLD/'datasets.json'); excluded=set(old['excluded_ids']); hashes=set()
    for role in ('train','development','calibration','threshold','final'):
        for g in old[role]: excluded.add(g['game_id']); hashes.add(g['xml_sha256'])
    for p in (ROOT/'tenhou_data/experiments').rglob('*.json'):
        if OUT in p.parents: continue
        excluded.update(audit.ID_RE.findall(str(p)))
        if any(word in p.name for word in ('dataset','split','selection','manifest','complete','summary')):
            s=p.read_text(encoding='utf-8',errors='replace'); excluded.update(audit.ID_RE.findall(s))
            hashes.update(re.findall(r'"xml_sha256"\s*:\s*"([0-9a-f]{64})"',s))
    directory=ROOT/'tenhou_data/converted/after'
    with (directory/'selected_players.csv').open(encoding='utf-8-sig',newline='') as f: players=list(csv.DictReader(f))
    by_name={p['player']:p for p in players}
    # Hash all archived historical IDs accessible through the manifest as well.
    historical_checked=set()
    with (directory/'logs_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['game_id'] not in excluded or row['game_id'] in historical_checked or row['source_player'] not in by_name: continue
            game={**row,'source_zip':str(ROOT/'tenhou_data/archives'/Path(by_name[row['source_player']]['zip_filename']).name)}
            try: hashes.add(audit.digest(audit.xml_bytes(game))); historical_checked.add(row['game_id'])
            except (KeyError,ValueError): continue
    candidates=training.high_dan_games(directory,players,excluded,200,SEED,per_player_limit=100)
    bins={18:[],19:[]}
    import xml.etree.ElementTree as ET
    for g in candidates:
        xml=audit.xml_bytes(g); h=audit.digest(xml)
        go=int(next(ET.fromstring(xml).iter('GO')).get('type'))
        if h in hashes or go&(16|4): continue
        hashes.add(h); bins[g['starting_rank_code']].append({**g,'xml_sha256':h,'go_type':go})
    selected=[]
    for rank, games in bins.items():
        random.Random(SEED+rank).shuffle(games); assert len(games)>=50
        selected.extend(games[:50])
    random.Random(SEED).shuffle(selected)
    save(OUT/'test_selection.json',dict(games=selected,excluded_ids=sorted(excluded),historical_payloads_checked=len(historical_checked),
        known_payloads=len(hashes),rank_counts={'18':50,'19':50},labels_opened=False))
    if hasattr(training.cached_zip,'cache_clear'): training.cached_zip.cache_clear()
    return selected


def prepare_one(game):
    assert (OUT/'model_selection.json').exists()
    from data import extract
    arrays,meta=extract(game,POINTS,False)
    path=OUT/'test_data'/(game['game_id']+'.npz'); path.parent.mkdir(exist_ok=True)
    with path.open('wb') as f: np.savez_compressed(f,**arrays); f.flush(); os.fsync(f.fileno())
    meta['npz_sha256']=sha(path); save(path.with_suffix('.json'),meta)
    return dict(game_id=game['game_id'],positions=len(arrays['x']),npz_sha256=sha(path))


def unit_checks(train):
    e=np.zeros((1,16,6),np.uint8)
    e[0,:4]=[[4,12,0,0,4,0],[1,3,11,0,4,1],[1,3,12,1,4,2],[1,3,13,1,4,3]]
    b=behavior(e); assert b[0,0,3]==np.float32(2/24) and b[0,0,4]==np.float32(2/24)
    assert b[0,0,14+10]==1 and b[0,1,2]==0
    hidden=e.copy(); hidden[0,4]=[2,2,27,2,4,0]
    assert np.array_equal(behavior(e)[:,:,:7],behavior(hidden)[:,:,:7])
    f=features(train['x'][:8],train['extra'][:8],train['events'][:8],train['base'][:8])
    assert f['g'].shape==(8,758) and f['t'].shape==(8,3,34,40)
    assert np.isfinite(f['g']).all() and np.isfinite(f['t']).all()
    y=train['y'][:8]
    assert np.all(np.take_along_axis(f['prior'],y[...,None],-1)>-1e8)
    save(OUT/'feature_checks.json',dict(passed=True,public_tedashi_and_tsumogiri=True,hidden_draw_content_ignored=True,
        global_dimensions=758,tile_dimensions=40))


def fit(name, train_f, dev_f, train_y, dev_y, normalization):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    residual=name.startswith('residual'); use_behavior=name.endswith('behavior')
    mean,scale=normalization
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name=name)
            if residual:
                self.hidden=tf.keras.layers.Dense(32,activation='gelu')
                self.output_layer=tf.keras.layers.Dense(5,kernel_initializer='zeros',bias_initializer='zeros')
            else:
                self.hidden=tf.keras.layers.Dense(96,activation='gelu')
                self.drop=tf.keras.layers.Dropout(.1)
                self.hidden2=tf.keras.layers.Dense(64,activation='gelu')
                self.output_layer=tf.keras.layers.Dense(510,kernel_initializer='zeros',bias_initializer='zeros')
        def call(self, f, training=False):
            if residual:
                t=f['t'] if use_behavior else tf.concat([f['t'][...,:22],tf.zeros_like(f['t'][...,22:])],-1)
                delta=2*tf.tanh(self.output_layer(self.hidden(t)))
                logits=tf.math.log(tf.maximum(f['base'],1e-30))+delta
            else:
                g=(f['g']-mean)*scale
                if not use_behavior: g=tf.concat([g[:,:614],tf.zeros_like(g[:,614:])],-1)
                h=self.hidden2(self.drop(self.hidden(g),training=training))
                logits=tf.reshape(self.output_layer(h),[-1,3,34,5])+f['prior']
            return tf.where(f['prior']>-1e8,logits,tf.constant(-1e9))
    model=Model(); model({k:tf.constant(v[:2]) for k,v in train_f.items()})
    if residual:
        p=tf.nn.softmax(model({k:tf.constant(v[:8]) for k,v in train_f.items()}),-1).numpy()
        assert np.allclose(p,train_f['base'][:8],atol=2e-6)
    optimizer=tf.keras.optimizers.AdamW(learning_rate=.001,weight_decay=1e-4)
    optimizer.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(f,y):
        with tf.GradientTape() as tape:
            logits=model(f,training=True)
            loss=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.cast(y,tf.int32),logits=logits))
            if residual:
                logq=tf.nn.log_softmax(logits,-1)
                loss+=.05*tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-logq),-1))
        grads=tape.gradient(loss,model.trainable_variables)
        grads,_=tf.clip_by_global_norm(grads,1.)
        optimizer.apply_gradients(zip(grads,model.trainable_variables))
        return loss
    directory=OUT/'models'/name; directory.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); history=[]; best=math.inf; bad=0; best_epoch=0
    for epoch in range(15):
        order=np.random.default_rng(SEED+epoch).permutation(len(train_y))
        losses=[]
        for offset in range(0,len(order),128):
            ix=order[offset:offset+128]
            value=float(step({k:tf.constant(v[ix]) for k,v in train_f.items()},tf.constant(train_y[ix])).numpy())
            assert math.isfinite(value); losses.append(value)
        vals=[]
        for offset in range(0,len(dev_y),256):
            ix=slice(offset,offset+256)
            logits=model({k:tf.constant(v[ix]) for k,v in dev_f.items()})
            v=tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.cast(dev_y[ix],tf.int32),logits=logits).numpy()
            vals.append(v.reshape(-1))
        score=float(np.concatenate(vals).mean()); assert math.isfinite(score)
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),development_nll=score))
        if score < best-1e-5:
            best=score; best_epoch=epoch+1; bad=0; model.save_weights(directory/'best.weights.h5'); fsync(directory/'best.weights.h5')
        else: bad+=1
        if bad==2: optimizer.learning_rate.assign(float(optimizer.learning_rate.numpy())*.5)
        if (epoch>=3 and bad>=3) or time.monotonic()-start>=90 or time.time()>DEADLINE-600: break
    seconds=time.monotonic()-start
    model.load_weights(directory/'best.weights.h5')
    module=tf.Module(); module.variables_for_export=[v.value if hasattr(v,'value') else v for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,758],tf.float32,name='public_global_features'),
        tf.TensorSpec([None,3,34,40],tf.float32,name='public_tile_features'),
        tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),
        tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_base_probabilities')])
    def infer(g,t,prior,base):
        return {'count_probabilities':tf.nn.softmax(model(dict(g=g,t=t,prior=prior,base=base),training=False),-1)}
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for p in (directory/'saved_model').rglob('*'):
        if p.is_file(): fsync(p)
    # Check actual export parity without any true-hand argument.
    check={k:tf.constant(v[:3]) for k,v in dev_f.items()}
    exported=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default'](
        public_global_features=check['g'],public_tile_features=check['t'],public_log_prior=check['prior'],frozen_base_probabilities=check['base'])['count_probabilities'].numpy()
    assert np.allclose(exported,tf.nn.softmax(model(check),-1).numpy(),atol=1e-6)
    info=dict(name=NAMES[name],variant=name,parameters=model.count_params(),training_games=100,
        training_positions=len(train_y),pretrained_backbone_games=2000 if residual else 0,
        epochs=len(history),best_epoch=best_epoch,development_nll=best,training_seconds=seconds,
        weights_sha256=sha(directory/'best.weights.h5'),history=history,export_parity=True,
        inference_uses_true_hands=False,normalization_train_only=True)
    save(directory/'complete.json',info); status('trained',model=name,seconds=round(seconds,2),best_epoch=best_epoch)
    return model


def analyze(predictions, test, index, fit_info, elapsed_before_report):
    from pifw_overlap_allocation import allocate_max_expected_overlap
    n_games=len(index); weights=np.random.default_rng(SEED+1).multinomial(n_games,[1/n_games]*n_games,size=10000).astype(float)
    result=dict(test_games=n_games,positions=len(test['x']),opponent_hands=len(test['x'])*3,models={},
        fits=fit_info,elapsed_before_report_seconds=elapsed_before_report,production_unchanged=True)
    values={}
    def metric(a,b):
        a=np.asarray(a,float); b=np.asarray(b,float); boot=(weights@a)/(weights@b)
        return dict(value=float(a.sum()/b.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist())
    for name,p in predictions.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(-1),1,atol=1e-6)
        points=[]; start=time.monotonic()
        for i in range(len(p)):
            points.append(allocate_max_expected_overlap(p[i],test['x'][i,-35:-1].astype(int),test['extra'][i,:3].astype(int))[0])
        points=np.asarray(points,np.uint8); overlap=np.minimum(points,test['y']).sum((1,2))
        nll=-np.log(np.maximum(np.take_along_axis(p,test['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
        mae=np.abs((p*np.arange(5)).sum(-1)-test['y']).sum((1,2))
        rows=[]
        for gi in range(n_games):
            use=test['game']==gi
            rows.append([overlap[use].sum(),use.sum()*3,test['y'][use].sum(),nll[use].sum(),use.sum()*102,mae[use].sum()])
        a=np.array(rows,float); values[name]=a
        result['models'][name]=dict(name=NAMES[name],matches=metric(a[:,0],a[:,1]),fraction=metric(a[:,0],a[:,2]),
            count_nll=metric(a[:,3],a[:,4]),count_mae=metric(a[:,5],a[:,4]),allocation_seconds=time.monotonic()-start)
        with (OUT/(name+'_test_predictions.npz')).open('wb') as f:
            np.savez_compressed(f,p=p,points=points); f.flush(); os.fsync(f.fileno())
        status('analyzed',model=name,matches=result['models'][name]['matches'])
    result['paired_differences']={}
    for a,b in [('small_behavior','small_static'),('residual_behavior','residual_static'),
                ('residual_static','reference'),('residual_behavior','reference')]:
        av,bv=values[a],values[b]
        delta=(weights@av[:,0])/(weights@av[:,1])-(weights@bv[:,0])/(weights@bv[:,1])
        result['paired_differences'][a+'__'+b]=dict(value=float(av[:,0].sum()/av[:,1].sum()-bv[:,0].sum()/bv[:,1].sum()),
            ci95=np.percentile(delta,[2.5,97.5]).tolist())
    save(OUT/'results.json',result)
    return result


def report(result):
    def fmt(v,d=4): return f"{v['value']:.{d}f} [{v['ci95'][0]:.{d}f},{v['ci95'][1]:.{d}f}]"
    lines=['1時間以内の小規模・行動特徴比較実験','',
        'GUI/engine・既存の研究モデルは変更していない。学習時間を短くする実験として、全新候補の今回の学習量を100対局に固定。',
        '小型2モデルはゼロから学習。補正2モデルは既存2000対局履歴モデルを固定し、100対局で追加部分のみ学習。両者を同じ学習履歴とは扱わない。',
        '追加学習100対局（旧実験のcalibration）、開発100対局（旧threshold）。いずれも1対局最大32局面。',
        '最終評価はarchiveから新規選択した未使用100対局。重み・学習回数の選択を固定してから正解を展開。対局IDとXMLハッシュで過去使用対局との重複を除外。',
        '同一対局の局面を分割しない。全モデルで同じ入力局面・0〜4枚・期待一致枚数を最大化する配分・評価方法を使用。',
        '相手の実手牌は学習ラベルと答え合わせのみ。予測は公開情報・自分の手牌と、それから得た固定モデルの予測だけを使う。',
        '行動特徴は、最後の手出し、手出しからの経過、連続ツモ切り、副露前後、直近の手出し牌。基本版と追加版は同じ幅・乱数seed・学習上限を使用。',
        '新候補は各最大15周、開発NLLによる早期終了、1候補の学習90秒上限。1時間以内の探索として計算量を制限。',
        f"実測の学習合計: {sum(v['training_seconds'] for v in result['fits'].values()):.2f}秒。実行開始から集計まで: {result['elapsed_before_report_seconds']:.2f}秒。",
        f"最終評価: {result['test_games']}対局、{result['positions']}局面、{result['opponent_hands']}相手手牌。",
        '95%区間は対局単位10000回ブートストラップ。各モデル1seedの短時間試験であり、長時間学習時の上限性能ではない。','',
        'モデル | 平均一致枚数 [95%区間] | 0〜4枚NLL [95%区間] | 学習秒 | 採用周回']
    for name,m in result['models'].items():
        f=result['fits'].get(name)
        lines.append(f"{m['name']} | {fmt(m['matches'])} | {fmt(m['count_nll'],5)} | {f['training_seconds'] if f else '今回の再学習なし'} | {f['best_epoch'] if f else '-'}")
    lines+=['','一致枚数は相手1人の伏せ牌と重なる枚数の平均。副露後は13枚未満。NLLは確率分布の誤差で小さいほど良い。',
        '以下は同じ対局の対応を保った差。95%区間が0を含む場合は今回の評価では改善を確認できない。']
    for pair,d in result['paired_differences'].items(): lines.append(pair+': '+fmt(d))
    lines+=['','今回の新しい評価対局なので、過去の5.864枚などと直接引き算しない。基準は本表の固定参照モデル。',
        '本実験は手牌の枚数確率・一致枚数を対象とし、放銃警告・役意図推定は検証していない。',
        '補正モデルは表示用枚数確率を調整する。元の自己回帰手牌生成器は固定であり、生成分布自体の改善とは区別する。',
        '公開特徴の作成はrun.pyのfeatures/behavior、学習済み重みと公開由来入力の推論署名はmodels/<ID>/saved_model。',
        '次の探索では、短時間条件での特徴効果を開発対局で検討し、有望な案を別の未使用対局で再確認する。']
    target=OUT/'比較結果.txt'; target.write_text('\n'.join(lines)+'\n',encoding='utf-8'); fsync(target)


def main():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completion.json').exists(): print('Already complete'); return
        assert time.time()<DEADLINE-600,'This bounded pilot deadline has passed; do not automatically rerun.'
        require_baseline(); assert read(OLD/'protocol.json')['sources']==legacy.code_hashes()
        original_code=legacy.code_hashes(); source_hash=sha(Path(__file__))
        status('loading_training_and_development')
        train,train_index=load_existing('calibration'); dev,dev_index=load_existing('threshold')
        assert not {g['game_id'] for g in train_index}&{g['game_id'] for g in dev_index}
        unit_checks(train)
        status('selecting_unseen_test_metadata')
        selected=select_test()
        save(OUT/'protocol.json',dict(seed=SEED,source_sha256=source_hash,points_per_game=POINTS,
            new_training_games=100,development_games=100,final_games=100,variants=NAMES,
            prior_backbone_training_games=2000,source_roles=dict(train='history_joint2000/calibration',development='history_joint2000/threshold'),
            train_games=train_index,development_game_index=dev_index,final_selection_sha256=sha(OUT/'test_selection.json'),
            max_epochs=15,batch_size=128,model_training_seconds_cap=90,selection='minimum development count NLL',
            absolute_deadline_utc=datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat(),
            final_labels_locked_until_model_selection=True,production_changes=False))
        train_f=features(train['x'],train['extra'],train['events'],train['base'])
        dev_f=features(dev['x'],dev['extra'],dev['events'],dev['base'])
        mean=train_f['g'].mean(0); scale=1/np.maximum(train_f['g'].std(0),.05)
        save(OUT/'normalization.json',dict(mean=mean.tolist(),scale=scale.tolist(),source='new training100 public features only'))
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(4); tf.config.threading.set_inter_op_parallelism_threads(2)
        models={}; fit_info={}
        for name in VARIANTS:
            models[name]=fit(name,train_f,dev_f,train['y'],dev['y'],(tf.constant(mean),tf.constant(scale)))
            fit_info[name]=read(OUT/'models'/name/'complete.json')
        save(OUT/'model_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),
            weights={n:i['weights_sha256'] for n,i in fit_info.items()},
            base_weights_sha256=read(OLD/'models/history_joint/complete.json')['weights_sha256'],
            base_temperature=read(OLD/'probability_calibration.json')['history_joint']['count_temperature'],final_labels_opened=False))
        assert sha(Path(__file__))==source_hash
        status('preparing_unseen_test')
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing
        test_index=[]
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures={pool.submit(prepare_one,g):g for g in selected}
            for future in as_completed(futures):
                test_index.append(future.result())
                if len(test_index)%25==0: status('test_prepared',games=len(test_index))
        by_id={g['game_id']:g for g in test_index}; test_index=[by_id[g['game_id']] for g in selected]
        save(OUT/'test_index.json',dict(games=test_index))
        # Inference receives public arrays only. Private arrays are retained only for scoring.
        from evaluate import public_forward
        base_model=tf.saved_model.load(str(OLD/'models/history_joint/saved_model'))
        chunks={k:[] for k in ('x','extra','events','y','base')}; group=[]
        temp=read(OUT/'model_selection.json')['base_temperature']
        for gi,g in enumerate(test_index):
            with np.load(OUT/'test_data'/(g['game_id']+'.npz')) as d:
                x=d['x'].astype(np.float32); extra=d['extra']; events=d['events']
                q=temperature(public_forward(base_model,'history_joint',x,extra,events)['p'],temp)
                chunks['x'].append(x);chunks['extra'].append(extra);chunks['events'].append(events);chunks['base'].append(q);chunks['y'].append(d['y'])
                group.extend([gi]*len(x))
        test={k:np.concatenate(v) for k,v in chunks.items()};test['game']=np.array(group)
        test_f=features(test['x'],test['extra'],test['events'],test['base'])
        predictions={'reference':test['base']}
        for name,model in models.items():
            out=[]
            for offset in range(0,len(test['x']),256):
                out.append(tf.nn.softmax(model({k:tf.constant(v[offset:offset+256]) for k,v in test_f.items()}),-1).numpy())
            predictions[name]=np.concatenate(out)
        status('comparing_models')
        result=analyze(predictions,test,test_index,fit_info,time.time()-START)
        result['elapsed_before_report_seconds']=time.time()-START;save(OUT/'results.json',result);report(result)
        require_baseline();assert legacy.code_hashes()==original_code;assert sha(Path(__file__))==source_hash
        complete=dict(complete=True,elapsed_seconds=time.time()-START,within_one_hour=time.time()-START<3600,
            report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),
            prior_research_unchanged=True,production_unchanged=True,source_sha256=source_hash,
            training_seconds=sum(i['training_seconds'] for i in fit_info.values()))
        save(OUT/'completion.json',complete);status('complete',**complete)


if __name__=='__main__':
    try: main()
    except Exception as error:
        status('failed',error=repr(error));raise
