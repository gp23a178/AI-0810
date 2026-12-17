"""Game-paired uncertainty for the three predeclared feature/decoder contrasts."""
from pathlib import Path
import os,time
import numpy as np
from common import save,fsync
OUT=Path(__file__).resolve().parent
SEED=2026121601
SEEDS=(2026121301,2026121302,2026121303)
STRATA=('no_discards','early1_5','middle6_10','late11_plus','closed','open','riichi','not_riichi')
NAMES=dict(A='局所河の追加なし',B='対象牌の河枚数のみ',C='対象牌＋同色周辺4牌の河枚数')
CONTRASTS=dict(neighbors=('C_overlap','B_overlap'),center=('B_overlap','A_overlap'),decoder=('C_overlap','C_squared'))

def analyze(scored,data,index,fits,chosen,inference_seconds):
    ng=len(index);w=np.random.default_rng(SEED+100).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
    by_key={v['key']:v for v in scored};values={};strata={};matrices={}
    for c in (*NAMES,'cnn'):
        for d in ('overlap','squared'):
            key=c+'_'+d;values[key]=np.mean([by_key[f'{c}_{s}']['metrics'][d] for s in SEEDS],0)
            strata[key]=np.mean([by_key[f'{c}_{s}']['strata'][d] for s in SEEDS],0)
            matrices[key]=np.mean([by_key[f'{c}_{s}']['confusion'][d] for s in SEEDS],0)
    for d in ('overlap','squared'):
        values['base_'+d]=by_key['base']['metrics'][d];strata['base_'+d]=by_key['base']['strata'][d];matrices['base_'+d]=by_key['base']['confusion'][d]
    def metric(a,b):
        if b.sum()==0:return dict(value=None,ci95=[None,None])
        den=w@b;v=np.divide(w@a,den,out=np.full(len(w),np.nan),where=den>0)
        return dict(value=float(a.sum()/b.sum()),ci95=np.nanpercentile(v,[2.5,97.5]).tolist())
    def summarize(v,s,cm):
        m=dict(matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),mae=metric(v[:,4],v[:,3]),match_fraction=metric(v[:,0],v[:,5]),
            complete_hand_accuracy=metric(v[:,6],v[:,1]),complete_hand_count_mean=float(v[:,6].sum()),over_size_count=int(v[:,7].sum()),strata={},count_classes={})
        for si,name in enumerate(STRATA):
            a=s[:,si];m['strata'][name]=dict(hands=int(a[:,1].sum()),matches=metric(a[:,0],a[:,1]),match_fraction=metric(a[:,0],a[:,2]),complete_hand_accuracy=metric(a[:,3],a[:,1]))
        for k in range(5):
            tp=cm[:,k,k];actual=cm[:,k,:].sum(-1);predicted=cm[:,:,k].sum(-1)
            m['count_classes'][str(k)]=dict(actual=float(actual.sum()),predicted=float(predicted.sum()),true_positive=float(tp.sum()),precision=metric(tp,predicted),recall=metric(tp,actual))
        return m
    r=dict(test_games=ng,positions=len(data['x']),opponent_hands=len(data['x'])*3,training_games=100,training_positions=3200,development_games=100,
        development_positions=3200,seeds=list(SEEDS),fits=fits,selected_on_development=chosen,models={},references={},primary_contrasts={},
        uncertainty='10000 paired whole-game bootstrap samples, conditional on the three executed seeds; seed mean, not probability ensemble',
        decoder_definitions=dict(overlap='maximize expected min(predicted,actual) matches under shared limits',squared='minimize squared error to expected counts under identical shared limits'),
        probability_sets=len(scored),decoded_prediction_sets=len(scored)*2,production_changed=False)
    for key in values:
        c,d=key.rsplit('_',1);m=summarize(values[key],strata[key],matrices[key])
        seeds=SEEDS if c!='base' else (None,)
        rep=[by_key[f'{c}_{s}' if s is not None else 'base']['metrics'][d] for s in seeds]
        m['per_seed_matches']=[float(v[:,0].sum()/v[:,1].sum()) for v in rep]
        secs=np.concatenate([by_key[f'{c}_{s}' if s is not None else 'base']['decoder_seconds'][d] for s in seeds])
        m['decoder_seconds']=dict(mean=float(secs.mean()),median=float(np.median(secs)),p95=float(np.percentile(secs,95)),
            measurement='3 CPU workers, per-decision allocation of all 3 opponents; excludes neural inference')
        if c in NAMES:
            m.update(name=NAMES[c],parameters=4677,selected_epochs=[fits[f'{c}_{s}']['best_epoch'] for s in SEEDS],
                correction_inference_seconds_per_position=float(np.mean([inference_seconds[f'{c}_{s}'] for s in SEEDS])),
                inference_measurement='batch256 amortized correction time; excludes frozen backbone, preprocessing and decoder')
            r['models'][key]=m
        else:r['references'][key]=m
    den=values['A_overlap'][:,1]
    def contrast(a,b,family):
        delta=values[a][:,0]-values[b][:,0];boot=(w@delta)/(w@den)
        out=dict(value=float(delta.sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
            simultaneous95=np.percentile(boot,[100*.025/family,100*(1-.025/family)]).tolist(),comparison=[a,b])
        ac,ad=a.rsplit('_',1);bc,bd=b.rsplit('_',1)
        out['per_seed_values']=[float((by_key[f'{ac}_{s}']['metrics'][ad][:,0]-by_key[f'{bc}_{s}']['metrics'][bd][:,0]).sum()/den.sum()) for s in SEEDS]
        return out
    for k,(a,b) in CONTRASTS.items():r['primary_contrasts'][k]=contrast(a,b,3)
    r['secondary_vs_cnn']={c:contrast(c+'_overlap','cnn_overlap',3) for c in NAMES}
    r['exploratory_total_D']=contrast('C_overlap','A_overlap',1)
    s=chosen['seed'];c=chosen['config'];v=by_key[f'{c}_{s}'];m=summarize(v['metrics']['overlap'],v['strata']['overlap'],v['confusion']['overlap'])
    m.update(config=c,seed=s,decoder='overlap',epoch=fits[f'{c}_{s}']['best_epoch']);r['selected_actual_model']=m
    r['minimum_model_expected_overlap_advantage']=min(v['minimum_expected_overlap_advantage'] for v in scored)
    r['prediction_hashes']={v['key']:v['npz_sha256'] for v in scored};save(OUT/'results.json',r);return r

def report(r):
    def fmt(m):return '-' if m['value'] is None else f"{m['value']:.6f} [{m['ci95'][0]:.6f}, {m['ci95'][1]:.6f}]"
    lines=['河の対象牌・周辺牌を分離したA/B/C・9モデル比較（2026-12-16）','',
        'A=局所河追加なし、B=対象牌そのものの河枚数1個、C=B＋同色±1/±2の河枚数4個。色境界や字牌の間をつながない。',
        '基礎履歴Transformer2000対局を全方式で凍結。追加学習と開発はそれぞれ同じ100対局・3200局面。',
        '3構成×3seedの9モデル。140入力幅・32隠れ幅・4677パラメータ・初期重み・局面順序・CE＋KL0.05・AdamW0.0005・batch128・最大25周を共通化。',
        'A/B/Cは追加特徴マスクだけを変更。名目パラメータ数は同じだが、無効化した入力重みの実効自由度は異なる。基本特徴/凍結モデルには既に河情報があり、河を全く見ない比較ではない。',
        'CNN・別の時系列集約・他の構造特徴を同時に追加せず、局所河特徴の寄与を切り分ける。直近CNN3seedは別の固定参照。',
        f"最終評価は事前に固定した新規{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。学習/開発/過去評価とのIDとXML内容の重複を除外。",
        'モデル重みとCの開発NLLによるseed選択を固定してから最終正解を展開。相手実手牌は教師/採点だけ。相手の非公開ツモ/未来情報を入力しない。',
        '同じ確率を期待一致最大化overlapと期待枚数への二乗誤差最小化squaredで配分。どちらも正確な公開伏せ牌枚数、0〜4枚、3人共有残枚数制約、表示閾値なし。',
        '各構成の数値は3seedのスコア平均であり、確率アンサンブルではない。独立評価数は200対局で600対局ではない。',
        '区間は対応付き対局bootstrap10000回。観測seedに条件付き。3事前主比較の同時95%区間を判断に使う。','',
        '構成_配分 | 平均一致枚数 [95%区間] | 一致割合 [95%区間] | NLL [95%区間] | 完全一致率 [95%区間] | 枚数超過 | seed別一致枚数']
    for key,m in {**r['models'],**r['references']}.items():lines.append(f"{key} | {fmt(m['matches'])} | {fmt(m['match_fraction'])} | {fmt(m['nll'])} | {fmt(m['complete_hand_accuracy'])} | {m['over_size_count']} | {m['per_seed_matches']}")
    lines+=['','事前主比較（通常95%区間と3比較同時95%区間）']
    for key,m in r['primary_contrasts'].items():lines.append(f"{key}: {fmt(m)}、同時95%={m['simultaneous95']}、seed別={m['per_seed_values']}")
    lines+=['','直近CNNとの差（副次比較3方式同時区間、主比較とは別）']
    for key,m in r['secondary_vs_cnn'].items():lines.append(f"{key}: {fmt(m)}、同時95%={m['simultaneous95']}")
    lines+=['','参考C−A: '+str(r['exploratory_total_D']),'','巡目/公開状況別']
    for key,m in r['models'].items():
        for name,v in m['strata'].items():lines.append(f"{key} {name}: hands={v['hands']}, matches={fmt(v['matches'])}, fraction={fmt(v['match_fraction'])}, exact={fmt(v['complete_hand_accuracy'])}")
    lines+=['','0〜4枚クラス別（牌種ごとの整数予測、actual/predicted/tpは3seed平均件数）']
    for key,m in r['models'].items():
        for k,v in m['count_classes'].items():lines.append(f"{key} count{k}: actual={v['actual']}, predicted={v['predicted']}, tp={v['true_positive']}, precision={fmt(v['precision'])}, recall={fmt(v['recall'])}")
    lines+=['','計算時間（神経推論はbatch256の補正部分のみ、配分は3worker競合下。GUIの実応答時間ではない）']
    for key,m in r['models'].items():lines.append(key+': '+str(dict(correction_seconds_per_position=m['correction_inference_seconds_per_position'],decoder=m['decoder_seconds'])))
    lines+=['','事前選択単一Cモデル: '+str({k:v for k,v in r['selected_actual_model'].items() if k not in ('strata','count_classes')}),
        '一致枚数はmin(予測枚数,実枚数)の和/相手人数。一致割合はその合計/実伏せ牌総数。NLLは牌種ごとの0〜4枚分布の誤差で小さいほど良い。配分が違っても同じ重みのNLLは同じ。',
        '完全一致の観測0件でbootstrap区間が[0,0]でも母集団確率0を確定しない。層別成績の上昇は、同一局面が進むたび単調に正解へ収束する証拠ではない。',
        '本比較は手牌予測。合法ロン警告や勝敗改善の有効性は別途検証が必要。GUI/engine・現行モデル・過去研究は変更しない。']
    p=OUT/'比較結果.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)
