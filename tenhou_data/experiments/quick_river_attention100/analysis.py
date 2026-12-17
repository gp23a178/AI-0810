"""Game-paired uncertainty for the three predeclared feature/decoder contrasts."""
from pathlib import Path
import os,time
import numpy as np
from common import save,fsync
OUT=Path(__file__).resolve().parent
SEED=2026121602
SEEDS=(2026121301,2026121302,2026121303)
STRATA=('no_discards','early1_5','middle6_10','late11_plus','closed','open','riichi','not_riichi')
NAMES=dict(A='局所河追加なし・固定',B='対象牌の河枚数・固定',C='対象牌＋周辺牌・固定',D='牌種共通の履歴重み',E='対象牌に応じた履歴重み')
CONTRASTS=dict(shared_history=('D_overlap','C_overlap'),query_conditioning=('E_overlap','D_overlap'),query_vs_C=('E_overlap','C_overlap'))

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
            m.update(name=NAMES[c],parameters=fits[f'{c}_{SEEDS[0]}']['parameters'],selected_epochs=[fits[f'{c}_{s}']['best_epoch'] for s in SEEDS],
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
    r['secondary_vs_cnn']={c:contrast(c+'_overlap','cnn_overlap',len(NAMES)) for c in NAMES}
    r['replication_abc']={k:contrast(a,b,2) for k,(a,b) in dict(neighbors=('C_overlap','B_overlap'),center=('B_overlap','A_overlap')).items()}
    r['exploratory_decoders']={c:contrast(c+'_overlap',c+'_squared',len(NAMES)) for c in NAMES}
    s=chosen['seed'];c=chosen['config'];v=by_key[f'{c}_{s}'];m=summarize(v['metrics']['overlap'],v['strata']['overlap'],v['confusion']['overlap'])
    m.update(config=c,seed=s,decoder='overlap',epoch=fits[f'{c}_{s}']['best_epoch']);r['selected_actual_model']=m
    r['minimum_model_expected_overlap_advantage']=min(v['minimum_expected_overlap_advantage'] for v in scored)
    r['prediction_hashes']={v['key']:v['npz_sha256'] for v in scored};save(OUT/'results.json',r);return r

def report(r):
    def fmt(m):return '-' if m['value'] is None else f"{m['value']:.6f} [{m['ci95'][0]:.6f}, {m['ci95'][1]:.6f}]"
    lines=['D/Eの履歴重み学習とA〜E全体比較（2026-12-16）','',
        'A=局所河追加なし、B=対象牌の河枚数、C=B＋同色±1/±2の河枚数。A/B/Cは前回の9重みを凍結して再評価。',
        'D=Cの5河特徴を牌種共通の学習重みで変換。E=同じ変換の重みを予測対象牌と公開局面に応じて変更。D/Eを各3seedで計6本だけ新規学習。',
        '基礎履歴Transformer2000対局モデルを共通に凍結し、追加学習/開発は前回と同じ各100対局・3200局面。D/Eはゼロから同じ補正ヘッドを学び直し、学習済みCの上に追加最適化したモデルではない。',
        'D/EのヘッドはCと同じ140入力・32隠れ幅・45有効入力、4677パラメータに8×6=48個の履歴重みを追加し計4725。名目数はD/E同じだが、Dは定数行のみ有効で、対象牌条件の有効自由度はEに増える。',
        '履歴カテゴリは相手ごとに最後の3打牌/その前3打牌/それ以前×手出し/ツモ切りの6個。直近256公開イベントに残る各牌種のカテゴリ割合を使う。',
        'カテゴリ重みは6*softmax(2*tanh(qW))。Dのqは定数1だけ、Eのqは定数・基礎予測期待枚数/4・保有確率・数牌番号/9・字牌・端牌・立直・副露数/4の8個。実手牌/非公開ツモ/未来情報は使わない。',
        '各牌種についてカテゴリ割合と学習重みの積和で現在の河枚数を重み付け。重み一様ならCの5特徴を正確に復元し、別の枚数チャネルを足さない。',
        '履歴が256イベントに見つからない牌種は一様割合として元の河枚数を保持。カテゴリ割合は公開された全捨て牌に基づくため、鳴かれた捨て牌も履歴側には含み得る。現在河の枚数そのものは変えず、その重みだけ変える近似。',
        'A/B/C/固定CNNと同じCE＋KL0.05・AdamW0.0005・batch128・上限25周・seed別局面順序。D/Eは同じ初期重みで、重み一様なら同じCヘッドの出力になることを検査。',
        f"最終は過去使用対局とID/XML内容が重複しない新規{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。前回200対局を再利用しない。",
        '追加モデル選択はD/Eの平均開発NLL、その構成内の開発NLLでseedを決め、最終正解を開く前に重み/選択を凍結。最終結果で選び直さない。',
        '同じ確率を期待一致最大化overlapと期待枚数への二乗誤差最小化squaredで配分。どちらも同じ公開伏せ牌枚数・牌種0〜4枚・3人共有残枚数制約を守り、表示閾値で省略しない。',
        '以下は3seedの評価値平均で、確率アンサンブルではない。200対局を600対局に水増ししない。区間は対応対局bootstrap10000回、観測seedに条件付き。','',
        '方式_配分 | 平均一致枚数 [95%区間] | 一致割合 [95%区間] | NLL [95%区間] | 完全一致率 [95%区間] | 枚数超過 | seed別一致枚数']
    for key,m in {**r['models'],**r['references']}.items():lines.append(f"{key} | {fmt(m['matches'])} | {fmt(m['match_fraction'])} | {fmt(m['nll'])} | {fmt(m['complete_hand_accuracy'])} | {m['over_size_count']} | {m['per_seed_matches']}")
    lines+=['','事前主比較3つ：D−C、E−D、E−C。3比較同時95%区間で判断。']
    for key,m in r['primary_contrasts'].items():lines.append(f"{key}: {fmt(m)}、同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}")
    lines+=['','A/B/Cの再確認（副次2比較同時区間）']
    for key,m in r['replication_abc'].items():lines.append(f"{key}: {fmt(m)}、同時95%区間={m['simultaneous95']}")
    lines+=['','固定CNNとの差（副次5比較同時区間）']
    for key,m in r['secondary_vs_cnn'].items():lines.append(f"{key}: {fmt(m)}、同時95%区間={m['simultaneous95']}")
    lines+=['','配分差（補助比較、5構成同時区間）']
    for key,m in r['exploratory_decoders'].items():lines.append(f"{key}: {fmt(m)}、同時95%区間={m['simultaneous95']}")
    lines+=['','巡目/副露/立直別']
    for key,m in r['models'].items():
        for name,v in m['strata'].items():lines.append(f"{key} {name}: hands={v['hands']}, matches={fmt(v['matches'])}, fraction={fmt(v['match_fraction'])}, exact={fmt(v['complete_hand_accuracy'])}")
    lines+=['','0〜4枚別の整数予測（actual/predicted/tpは3seed平均件数）']
    for key,m in r['models'].items():
        for k,v in m['count_classes'].items():lines.append(f"{key} count{k}: actual={v['actual']}, predicted={v['predicted']}, tp={v['true_positive']}, precision={fmt(v['precision'])}, recall={fmt(v['recall'])}")
    lines+=['','学習された履歴重み（8行×6カテゴリ。Dは定数行だけ有効）']
    for key,v in r['fits'].items():
        if key.startswith(('D_','E_')):lines.append(key+': '+str(v['history_kernel']))
    lines+=['','計算時間：バッチ補正の償却時間と3worker競合下の配分時間。GUI実応答時間ではない。']
    for key,m in r['models'].items():lines.append(key+': '+str(dict(correction_seconds_per_position=m['correction_inference_seconds_per_position'],decoder=m['decoder_seconds'])))
    lines+=['','事前選択単一モデル: '+str({k:v for k,v in r['selected_actual_model'].items() if k not in ('strata','count_classes')}),
        '一致枚数はmin(予測枚数,実枚数)の和/相手人数。NLLは0〜4枚の確率誤差で小さいほど良い。同じ重みは配分を変えてもNLLが同じ。',
        '時期重みは粗いカテゴリに対する重みであり、全履歴を理解したTransformerや因果的な説明を意味しない。完全一致0件のbootstrap区間[0,0]も母集団確率0の証明ではない。',
        'GUI/engine・現行モデル・既存研究は変更なし。合法ロン・役意図・将来テンパイ・実際の勝敗改善の有効性は今回評価していない。']
    p=OUT/'比較結果.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)
