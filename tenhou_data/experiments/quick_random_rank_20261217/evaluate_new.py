"""Unlock a fresh test only after fixed-epoch A/C fits; paired game statistics."""
from pathlib import Path
import concurrent.futures
import multiprocessing
import os
import importlib.util
import sys
import time
import numpy as np

# Spawned workers inherit paths used by the frozen history implementation,
# which also contains run.py. Resolve this experiment's runner explicitly.
_spec=importlib.util.spec_from_file_location('random_rank_runner_20261217',Path(__file__).with_name('run.py'))
r=importlib.util.module_from_spec(_spec)
sys.modules[_spec.name]=r
_spec.loader.exec_module(r)

OUT, ROOT = r.OUT, r.ROOT


def predict_model(directory, f):
    import tensorflow as tf
    tick = time.perf_counter()
    fn = tf.saved_model.load(str(directory / 'saved_model')).signatures['serving_default']
    p = []
    for start in range(0, len(f['base']), 256):
        s = slice(start, start+256)
        p.append(fn(public_features=tf.constant(f['t'][s]), public_log_prior=tf.constant(f['prior'][s]), frozen_probabilities=tf.constant(f['base'][s]))['count_probabilities'].numpy())
    return np.concatenate(p), time.perf_counter()-tick


def score_one(key):
    from moderu_jikko import allocate_hands
    from pifw_overlap_allocation import allocate_max_expected_overlap, validated_probabilities, model_expected_overlap
    with np.load(OUT / 'test_scoring.npz') as z:
        x, extra, y, game, turn, opened, reached = [z[k] for k in ('x', 'extra', 'y', 'game', 'turn', 'opened', 'reached')]
    with np.load(OUT / 'predictions' / (key + '.npz')) as z:
        p = z['p']
    sizes = extra[:, :3].astype(int)
    expected = (p*np.arange(5)).sum(-1)
    nll = -np.log(np.maximum(np.take_along_axis(p, y[..., None], -1)[..., 0], 1e-10)).sum((1,2))
    mae = np.abs(expected-y).sum((1,2))
    hands = {'overlap': [], 'squared': []}
    timings = {'overlap': [], 'squared': []}
    advantages = []
    for i in range(len(p)):
        remaining = x[i, -35:-1].astype(int)
        validated_probabilities(p[i], remaining, sizes[i])
        for decoder in hands:
            tick = time.perf_counter()
            h = allocate_max_expected_overlap(p[i], remaining, sizes[i])[0] if decoder == 'overlap' else allocate_hands(expected[i], remaining, sizes[i])
            timings[decoder].append(time.perf_counter()-tick)
            hands[decoder].append(h)
        advantages.append(model_expected_overlap(hands['overlap'][-1], p[i])-model_expected_overlap(hands['squared'][-1], p[i]))
    assert min(advantages) > -1e-6
    masks = dict(no_discards=turn==0, early1_5=(turn>=1)&(turn<=5), middle6_10=(turn>=6)&(turn<=10), late11_plus=turn>=11, closed=~opened, open=opened, riichi=reached, not_riichi=~reached)
    arrays = {}
    for decoder, hs in hands.items():
        h = np.asarray(hs, np.uint8)
        assert np.array_equal(h.sum(-1), sizes)
        assert np.all(h <= 4) and np.all(h.sum(1) <= x[:, -35:-1])
        match = np.minimum(h, y).sum(-1)
        exact = (h == y).all(-1)
        metrics = np.zeros((100, 8), float)
        strata = np.zeros((100, len(masks), 4), float)
        confusion = np.zeros((100, 5, 5), np.int64)
        for gi in range(100):
            use = game == gi
            metrics[gi] = [match[use].sum(), use.sum()*3, nll[use].sum(), use.sum()*102, mae[use].sum(), sizes[use].sum(), exact[use].sum(), 0]
            confusion[gi] = np.bincount((y[use].astype(int)*5+h[use]).ravel(), minlength=25).reshape(5,5)
            for si, mask in enumerate(masks.values()):
                selected = mask & use[:, None]
                strata[gi, si] = [match[selected].sum(), selected.sum(), sizes[selected].sum(), exact[selected].sum()]
        arrays.update({f'hands_{decoder}': h, f'metrics_{decoder}': metrics, f'strata_{decoder}': strata, f'confusion_{decoder}': confusion, f'seconds_{decoder}': np.asarray(timings[decoder])})
    with (OUT / 'predictions' / (key + '_scored.npz')).open('wb') as f:
        np.savez_compressed(f, **arrays)
        f.flush(); os.fsync(f.fileno())
    return dict(key=key, minimum_expected_overlap_advantage=float(min(advantages)), seconds={k:float(np.mean(v)) for k,v in timings.items()})


def analyze(keys, inference, scores, base_seconds):
    w = np.random.default_rng(r.SEED+20).multinomial(100, [0.01]*100, size=10000).astype(float)
    raw = {}
    for key in keys:
        with np.load(OUT / 'predictions' / (key + '_scored.npz')) as z:
            for decoder in ('overlap', 'squared'):
                raw[f'{key}_{decoder}'] = dict(metrics=z[f'metrics_{decoder}'], strata=z[f'strata_{decoder}'], confusion=z[f'confusion_{decoder}'], seconds=z[f'seconds_{decoder}'])

    def ratio(a, b):
        if b.sum() == 0:
            return dict(value=None, ci95=[None, None])
        den = w @ b
        boot = np.divide(w @ a, den, out=np.full(len(w), np.nan), where=den>0)
        return dict(value=float(a.sum()/b.sum()), ci95=np.nanpercentile(boot,[2.5,97.5]).tolist())

    def summarize(value):
        a = value['metrics']
        out = dict(matches=ratio(a[:,0],a[:,1]), nll=ratio(a[:,2],a[:,3]), mae=ratio(a[:,4],a[:,3]), match_fraction=ratio(a[:,0],a[:,5]), complete_hand_accuracy=ratio(a[:,6],a[:,1]), complete_hand_count_mean=float(a[:,6].sum()), over_size_count=int(a[:,7].sum()), strata={}, classes={})
        for i,name in enumerate(('no_discards','early1_5','middle6_10','late11_plus','closed','open','riichi','not_riichi')):
            s=value['strata'][:,i]
            out['strata'][name]=dict(hands=int(s[:,1].sum()),matches=ratio(s[:,0],s[:,1]),match_fraction=ratio(s[:,0],s[:,2]),complete_hand_accuracy=ratio(s[:,3],s[:,1]))
        for c in range(5):
            cm=value['confusion']
            out['classes'][str(c)] = dict(true_count=float(cm[:,c,:].sum()),predicted_count=float(cm[:,:,c].sum()),recall=ratio(cm[:,c,c],cm[:,c,:].sum(-1)),precision=ratio(cm[:,c,c],cm[:,:,c].sum(-1)))
        out['decoder_seconds_mean']=float(np.mean(value['seconds']))
        return out

    values, models = {}, {}
    for config in ('A','C'):
        for decoder in ('overlap','squared'):
            per_seed = [raw[f'{config}_{seed}_{decoder}'] for seed in r.SEEDS]
            avg = {k: np.mean([v[k] for v in per_seed], axis=0) for k in per_seed[0]}
            key=f'{config}_{decoder}'
            values[key]=avg
            models[key]=summarize(avg)
            models[key]['per_seed_matches']=[float(v['metrics'][:,0].sum()/v['metrics'][:,1].sum()) for v in per_seed]
    refs={}
    for name in ('base','old_A','old_C','old_CNN'):
        v=raw[name+'_overlap']
        values[name]=v
        refs[name]=summarize(v)
    contrasts={}
    for name,(left,right) in r.read(OUT/'protocol.json')['primary_contrasts'].items():
        a,b=values[left]['metrics'],values[right]['metrics']
        den=a[:,1]
        delta=a[:,0]-b[:,0]
        boot=(w@delta)/(w@den)
        lc,ld=left.split('_');rc,rd=right.split('_')
        contrasts[name]=dict(comparison=[left,right],value=float(delta.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),simultaneous95=np.percentile(boot,[100*.025/3,100*(1-.025/3)]).tolist(),per_seed_values=[float((raw[f'{lc}_{seed}_{ld}']['metrics'][:,0]-raw[f'{rc}_{seed}_{rd}']['metrics'][:,0]).sum()/den.sum()) for seed in r.SEEDS])
    ref_differences={}
    for name in refs:
        a,b=values['C_overlap']['metrics'],values[name]['metrics']
        delta=a[:,0]-b[:,0]
        boot=(w@delta)/(w@a[:,1])
        ref_differences[name]=dict(value=float(delta.sum()/a[:,1].sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),interpretation='secondary reference; training data/seed/checkpoint conditions differ')
    ycount=int(values['C_overlap']['metrics'][:,1].sum())
    result=dict(test_games=100,positions=ycount//3,opponent_hands=ycount,train_games=400,seeds=list(r.SEEDS),models=models,references=refs,primary_contrasts=contrasts,reference_differences=ref_differences,inference_seconds=inference,base_inference_seconds=base_seconds,scoring=scores,uncertainty='paired whole-game bootstrap10000; three-seed score mean, not probability ensemble; not independent3200 positions',over_size_violations=0,production_changed=False)
    r.save(OUT/'results.json',result)
    return result


def report(result):
    def fmt(m):
        return '-' if m['value'] is None else f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    fits=r.read(OUT/'frozen_models.json')['fits']
    elapsed=time.time()-r.read(OUT/'execution.json')['start_timestamp']
    prep=r.read(OUT/'preparation.json')
    lines=['# 九段・十段期ランダム400対局：標準対照と河局所補正の比較','',
        '学習・評価を実行。GUI／engine・現行モデル・凍結済み研究は変更していない。', '',
        '## 構成と公平性','',
        '- 新規2種類：A＝研究の局所河追加なしの標準対照、C＝対象牌と同色±1・±2の河枚数を追加した研究主軸。',
        '- 両者とも既存の2,000対局履歴Transformerを固定して共用し、今回400対局で補正部分を学び直した。Aも履歴を使うため、ゼロから学習した特徴のないMLPではない。',
        '- 基礎確率の既存温度補正は別の過去100対局由来で、今回のテストでは調整していない。過去の基礎・温度調整対局も抽出時に除外した。',
        '- 同じ入力枠140、補正MLP幅32、名目4,677パラメータ。Aは40特徴、Cは45特徴が有効で、有効自由度の差がある。',
        '- 両者とも同じ400学習対局・各最大32局面、同じ3seed・初期重み・局面順・AdamW0.0005・weight decay0.0001・batch128・5クラスCE＋KL0.05。固定25周。',
        '- ユーザー指定の80%／20%を守り、今回は開発用データによる選択をしない。最終25周目を事前固定し、テストで早期終了・構成選択・重み選択をしていない。',
        '- 標準パッケージはA＋期待枚数への二乗誤差最小配分、提案パッケージはC＋期待一致枚数最大化配分。確率推定と配分を分けた対照も同じ保存確率で評価した。',
        '- 全方式が0〜4枚・公開伏せ牌枚数・3人共有の公開残枚数を守り、省略せず伏せ牌枚数と等しい予測牌列を出す。相手の実手牌は教師・採点だけ。', '',
        '## 対局の抽出とデータ検査','',
        f"九段・十段51,384独立対局から、過去記録と重なる{prep['excluded_prior_independent_games']:,}対局を除外。残る{prep['fresh_independent_games']:,}からseed2026121701で500対局を一様無作為抽出し、400学習・100テストに分割。代表者以外の段位条件は付けていない。",
        '学習は九段284／十段116対局、テストは九段81／十段19対局。無作為抽出による構成差をそのまま残し、精度を見て引き直していない。',
        'ZIPハッシュ、空データ、XML、完了記録、配牌・牌ID重複、対局ID・XML内容の重複を検査した。対象候補の構造検査エラー0、空6,711ファイルと重複344コピーを除外済み。採用対局は既存の検証済み逐次リプレイと公開入力生成処理で局面化した。',
        '500対局内のID・XMLハッシュ重複0、学習／テスト間0、過去ID重複0。過去記録に残らない使用まで保証するものではない。',
        f"今回の評価は{result['positions']:,}局面・{result['opponent_hands']:,}相手手牌。3seedで同じテストを使い、300独立対局とは数えない。", '',
        '## 今回の同一テスト比較','',
        '| モデル・配分 | 平均一致枚数 [95%区間] | 一致割合 | NLL | 全手牌完全一致率 |',
        '|---|---|---:|---:|---:|']
    names={'A_squared':'標準：局所河追加なし＋二乗誤差配分','A_overlap':'標準の確率＋期待一致配分（対照）','C_squared':'河局所補正＋二乗誤差配分（対照）','C_overlap':'提案：河局所補正＋期待一致配分'}
    for key in ('A_squared','A_overlap','C_squared','C_overlap'):
        m=result['models'][key]
        lines.append(f"| {names[key]} | {fmt(m['matches'])} | {m['match_fraction']['value']*100:.3f}% | {m['nll']['value']:.6f} | {m['complete_hand_accuracy']['value']*100:.4f}% |")
    lines += ['', '平均一致枚数＝34牌種についてmin(予測枚数,実枚数)を合計した相手1人あたりの値。一致割合＝一致枚数／実伏せ牌枚数。NLLは0〜4枚確率の負の対数尤度で小さいほど良い。全手牌完全一致は34牌種の枚数がすべて一致した割合。',
        '区間は対局単位の対応付きbootstrap10,000回。下表の主要3比較は同時95%区間（Bonferroni）も示す。学習3seedに条件付けた区間で、全ての学習乱数の不確実性を完全に測るものではない。', '',
        '| 主要比較 | 差（一致枚数） | 95%区間 | 3比較同時95%区間 | seed別の差 |','|---|---:|---|---|---|']
    for name,c in result['primary_contrasts'].items():
        lines.append(f"| {name}: {' − '.join(c['comparison'])} | {c['value']:+.5f} | {c['ci95']} | {c['simultaneous95']} | {c['per_seed_values']} |")
    lines += ['', '局所特徴の追加と配分目的を一緒に変えた差を、局所特徴だけの改善とは呼ばない。区間に0を含む場合は今回の条件で改善を確認できなかったと解釈する。', '',
        '## 過去モデル：今回の同一100テスト対局で再評価','',
        '| 固定参照 | 過去の基礎学習 | 補正学習／開発 | 平均一致枚数 [95%区間] | NLL |','|---|---:|---|---|---:|']
    for name,title in [('base','共通の履歴モデルのみ'),('old_A','過去A：局所河追加なし'),('old_C','過去C：河局所補正'),('old_CNN','過去：同色牌連携CNN')]:
        m=result['references'][name]
        condition='なし／基礎モデル開発200' if name=='base' else '100対局／100対局'
        lines.append(f"| {title} | 2,000対局 | {condition} | {fmt(m['matches'])} | {m['nll']['value']:.6f} |")
    lines += ['', '過去A/Cはseed2026121301、過去CNNはseed2026121302の開発評価で選ばれた単体重み。今回の新規2種類は3seedのスコア平均。過去モデルの学習対局・学習量・乱数・重み選択条件は今回と異なる。単純な学習量増加だけの効果を示す比較ではない。全参照は期待一致配分で、同じ100対局・同じ局面を評価した。',
        '以前の別200対局で報告したA=5.91863、C=5.94200、CNN=5.97387は別テスト・3seed平均の保存値であり、今回の数値との直接差を改善量としない。', '',
        '## 時間と制約','',
        f"補正の学習・保存合計：{sum(v['training_seconds'] for v in fits.values()):.2f}秒（2種類×3seed）。今回の実行承認後から報告生成まで：{elapsed:.2f}秒。前ターンの牌譜調査・分割準備は別途{prep['elapsed_seconds']:.2f}秒。過去2,000対局の学習時間はこの時間に含めない。",
        f"テストの共通履歴推論：{result['base_inference_seconds']:.2f}秒。各補正と配分の計算時間はresults.jsonに記録。最適化方式ごとの平均は並列CPU評価時の測定値であり、GUIの実際の応答時間を保証するものではない。",
        f"表示枚数超過・同種牌4枚超過・共有残枚数違反：全方式0件。今回のテスト内での観測値。", '',
        '## 限界','',
        '- 基礎モデルの2,000対局を含め、完全にゼロから400対局だけで得た精度ではない。標準Aにも既存の履歴・行動特徴がある。',
        '- 代表者が九段・十段の対局で、予測対象全員が九段・十段とは限らない。短時間の追加補正研究の結果であり、初心者などへの一般化は未確認。',
        '- 100テスト対局・3seedの範囲の結果。終盤の完全復元、役推定、合法ロンや放銃警告の性能はこの実験では検証していない。',
        '- 今回のテストを今後の手法選択に利用した場合、新しい最終確認用対局を別途確保する。', '',
        '根拠：protocol.json、datasets.json、frozen_models.json、results.json、predictions/、completion.json。']
    p=OUT/'比較結果.md'
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    r.fsync(p)


def main():
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    assert r.remaining()>300
    dependencies=r.read(OUT/'dependency_hashes.json')
    assert all(r.sha(ROOT/name)==digest for name,digest in dependencies.items()), 'Frozen dependency changed'
    fits=r.read(OUT/'frozen_models.json')['fits']
    for key,fit in fits.items():
        config,seed=key.split('_')
        assert fit['epochs']==25 and r.sha(OUT/'models'/config/seed/'final.weights.h5')==fit['weights_sha256']
    assert r.baseline_hashes()==r.read(OUT/'execution.json')['baseline_hashes']
    assert all(r.sha(ROOT/name)==digest for name,digest in dependencies.items()), 'Frozen dependency changed'
    split=r.read(OUT/'datasets.json')
    r.prepare_role('test',split['test'])
    data=r.load_role('test',split['test'])
    base_seconds=r.probabilities(data)
    public={k:data[k] for k in ('x','extra','events','base')}
    f=r.features(public)
    assert np.all(np.take_along_axis(f['prior'],data['y'][...,None],-1)>-1e8)
    e=data['events']
    enemy_draw=(e[:,:,0]>0)&(e[:,:,0]<4)&(e[:,:,1]==2)
    assert np.all(e[:,:,2][enemy_draw]==0) and np.all(e[:,:,3][enemy_draw]==0)
    turn=np.stack([np.where((e[:,:,0]==j)&(e[:,:,1]==3),e[:,:,5],0).max(1) for j in (1,2,3)],1)
    from pifw_tehai_yosoku import feature_names
    names=feature_names('counts')
    opened=np.stack([data['x'][:,names.index(f'seat{j}_meld_count')]>0 for j in (1,2,3)],1)
    reached=np.stack([data['x'][:,names.index(f'seat{j}_riichi')]>0 for j in (1,2,3)],1)
    with (OUT/'test_scoring.npz').open('wb') as out:
        np.savez_compressed(out,**{k:data[k] for k in ('x','extra','y','game')},turn=turn,opened=opened,reached=reached)
        out.flush();os.fsync(out.fileno())
    (OUT/'predictions').mkdir(exist_ok=True)
    keys=[];inference={}
    def store(key,p,seconds):
        assert np.isfinite(p).all() and np.allclose(p.sum(-1),1,atol=2e-6)
        with (OUT/'predictions'/(key+'.npz')).open('wb') as out:
            np.savez_compressed(out,p=p);out.flush();os.fsync(out.fileno())
        keys.append(key);inference[key]=seconds
        r.status('predicted',key=key,seconds=round(seconds,2))
    store('base',data['base'],0.)
    for config in ('A','C'):
        for seed in r.SEEDS:
            p,seconds=predict_model(OUT/'models'/config/str(seed),f)
            store(f'{config}_{seed}',p,seconds)
    for config in ('A','C'):
        path=OUT.parent/'quick_river_neighborhood100/models'/config/'2026121301'
        p,seconds=predict_model(path,f)
        store('old_'+config,p,seconds)
    cnn=r.load_module('random_rank_old_cnn',OUT.parent/'quick_rank_cnn100/run.py')
    cf=cnn.features(public)
    card=r.read(OUT.parent/'quick_rank_cnn100/model_card.json')
    p,seconds=predict_model(Path(card['saved_model']).parent,cf)
    store('old_CNN',p,seconds)
    r.save(OUT/'public_input_checks.json',dict(labels_not_passed_to_feature_builders=True,opponents_draw_tiles_unknown=True,opponents_draw_red_flags_unknown=True,physical_label_bounds_valid=True,weights_frozen_before_test=True))
    scores=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs={pool.submit(score_one,k):k for k in keys}
        for future in concurrent.futures.as_completed(jobs):
            scores.append(future.result());r.status('scored',key=jobs[future],remaining_seconds=round(r.remaining()))
    result=analyze(keys,inference,scores,base_seconds)
    assert r.baseline_hashes()==r.read(OUT/'execution.json')['baseline_hashes']
    report(result)
    elapsed=time.time()-r.read(OUT/'execution.json')['start_timestamp']
    r.save(OUT/'completion.json',dict(complete=True,within_one_hour=elapsed<=3600,execution_seconds=elapsed,previous_preparation_seconds=r.read(OUT/'preparation.json')['elapsed_seconds'],training_seconds=sum(f['training_seconds'] for f in fits.values()),model_types=2,trained_weight_sets=len(fits),train_games=400,test_games=100,test_positions=result['positions'],tensorflow_version=tf.__version__,sources_unchanged=True,production_unchanged=True,results_sha256=r.sha(OUT/'results.json'),report_sha256=r.sha(OUT/'比較結果.md'),protocol_sha256=r.sha(OUT/'protocol.json'),runner_sha256=r.sha(OUT/'run.py'),evaluation_sha256=r.sha(Path(__file__))))
    r.status('complete',elapsed_seconds=elapsed,contrasts=result['primary_contrasts'])


if __name__=='__main__':
    main()
