"""Compare categorical and regression heads, with identical decoding and held-out cases."""
import json
import random
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from aite_tehai_gakushu import select_csvs
from pifw_moderu_seisei import load_dataset,evaluate
from pifw_tehai_yosoku import HandPredictor,assign_hands,model_path
NAMES=['pifw_mse_high_dan_200','pifw_count_distribution_0to4_200']
manifests=[json.loads((model_path(n)/'model.json').read_text()) for n in NAMES]
for key in ['train_game_ids','test_game_ids','feature_names','seed','epochs','width','learning_rate','batch_size']:
    assert manifests[0][key]==manifests[1][key],key
assert not set(manifests[0]['train_game_ids']) & set(manifests[0]['test_game_ids'])
state=json.loads((OUT/'checkpoints/state.json').read_text())
assert state['completed_epochs']==12 and state['optimizer_steps']==241452
command=[sys.executable,str(ROOT/'pifw_moderu_seisei.py'),'compare','--names',*NAMES]
with (OUT/'comparison.json').open('w') as stdout,(OUT/'comparison.log').open('w') as stderr:
    subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,check=True)
corrected=json.loads((OUT/'comparison.json').read_text())
files,_,_=select_csvs(ROOT/'tenhou_data/converted/after','L',42)
x,y,events=load_dataset(files,set(manifests[0]['test_game_ids']),'counts')
game_lengths=[(i['game_id'],int(i['training_rows'])*4) for _,_,i in files if i['game_id'] in manifests[0]['test_game_ids']]
flat=x.reshape(-1,390); truth=y.reshape(-1,34)
indices=random.Random(42).sample(range(len(x)),256)
raw={};diagnostics={}
for name in NAMES:
    predictor=HandPredictor(model_path(name))
    def predict_raw(rows):
        return predictor.serving(features=np.asarray(rows,dtype=np.float32))['expected_counts'].numpy()
    raw[name]=evaluate(predict_raw,x,y,42,events,detailed=True,game_lengths=game_lengths)
    if name==NAMES[-1]:
        probabilities=[]
        for start in range(0,len(flat),512):
            features=flat[start:start+512].astype(np.float32)
            outputs=predictor.serving(features=features)
            p=outputs['count_probabilities'].numpy()
            assert np.isfinite(p).all() and (p>=0).all()
            np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
            k=np.arange(5)[None,None,:]
            assert np.all(p[k>features[:,-35:-1,None]]==0)
            np.testing.assert_allclose(p@np.arange(5,dtype=np.float32),outputs['expected_counts'].numpy(),atol=1e-6)
            probabilities.append(p)
        p=np.concatenate(probabilities)
        chosen=np.take_along_axis(p,truth[:,:,None].astype(int),axis=-1)[:,:,0]
        mode=p.argmax(-1)
        nll=float(-np.log(np.maximum(chosen,1e-30)).mean())
        brier=float(np.mean(np.sum(p*p,axis=-1)-2*chosen+1))
        diagnostics[name]={'native_distribution_nll':nll,'native_distribution_brier':brier,
                           'native_mode_tile_count_accuracy':float((mode==truth).mean()),
                           'native_mode_2plus_recall':float(((mode>=2)&(truth>=2)).sum()/max(1,(truth>=2).sum()))}
        positive=(1-p[:,:,0])>=.5; present=truth>0
        tp=int((positive & present).sum()); fp=int((positive & ~present).sum()); fn=int((~positive & present).sum())
        diagnostics[name]['native_presence_probability_half']={'f1':2*tp/max(1,2*tp+fp+fn),
            'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn)}
        case=indices[0]
        offset=0
        for game_id,length in game_lengths:
            if case<offset+length: break
            offset+=length
        sample=p.reshape(len(x),3,34,5)[case]
        means=predictor.predict_features(x[case])
        assigned,_=assign_hands(means,x[case,0,-35:-1].tolist(),x[case,:,-1].tolist(),'joint')
        example={'evaluation_only':True,'game_id':game_id,'state_index':(case-offset)//4,
                 'observer':(case-offset)%4,'count_values':[0,1,2,3,4],
                 'raw_count_probabilities':sample.tolist(),
                 'raw_expected_counts':(sample@np.arange(5)).tolist(),
                 'corrected_expected_counts':means.tolist(),
                 'assigned_counts':assigned.tolist(),'actual_counts_offline_only':y[case].tolist()}
        (OUT/'offline_probability_example.json').write_text(json.dumps(example,ensure_ascii=False,indent=2)+'\n')
        del p,probabilities
    else:
        estimates=np.concatenate([predict_raw(flat[i:i+512]) for i in range(0,len(flat),512)])
        rounded=np.rint(estimates).astype(int).clip(0,4)
        diagnostics[name]={'rounded_expected_tile_count_accuracy':float((rounded==truth).mean()),
                           'rounded_expected_2plus_recall':float(((rounded>=2)&(truth>=2)).sum()/max(1,(truth>=2).sum()))}
    # Same constrained decoder used for the primary comparison, including the same correction.
    expected=predictor.predict_features(x[indices].reshape(-1,390)).reshape(256,3,34)
    pair_truth=pair_predictions=pair_hits=0
    for j,index in enumerate(indices):
        hands,_=assign_hands(expected[j],x[index,0,-35:-1].tolist(),x[index,:,-1].tolist(),'joint')
        actual=y[index]>=2; predicted=hands>=2
        pair_truth+=int(actual.sum());pair_predictions+=int(predicted.sum());pair_hits+=int((actual&predicted).sum())
    diagnostics[name]['joint_2plus']={'actual':pair_truth,'predicted':pair_predictions,'hits':pair_hits,
        'recall':pair_hits/max(1,pair_truth),'precision':pair_hits/max(1,pair_predictions)}
(OUT/'raw_comparison.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2)+'\n')
(OUT/'distribution_diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2)+'\n')
models=[corrected['models'][n] for n in NAMES]
for filename,value in [('metrics.json',models[-1]),('raw_metrics.json',raw[NAMES[-1]]),
                       ('distribution_metrics.json',diagnostics[NAMES[-1]])]:
    (model_path(NAMES[-1])/filename).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
conclusion=(f"結論: 補正後の平均一致枚数は従来{models[0]['mean_matched_tiles_per_opponent']['joint']:.3f}枚、新モデル{models[1]['mean_matched_tiles_per_opponent']['joint']:.3f}枚。"
            f" MAEは{models[0]['model_mae']:.6f}から{models[1]['model_mae']:.6f}。主指標と誤差指標を分けて判断する。")
lines=['牌ごとの0〜4枚の確率分布を直接学習するモデルの比較', '',conclusion,'',
       '従来モデル: '+NAMES[0], '新モデル: '+NAMES[1],
       '同じ学習200対局・214620局面・2575440対象行。評価8対局・9308局面を固定。対局IDの重複なし。',
       '入力390特徴量と正規化統計、隠れ層64/32、ReLU、Dropout0.15、L2=0.001を一致。',
       '全学習行を使用し、クラス重み・正負例の再サンプリングは追加していない。',
       '12epoch、batch128、Adam学習率0.001、seed42。新モデルの隠れ層・出力層は独立に初期化し、既存モデルの学習済み重みは流用していない。',
       '変更点: 34期待枚数のMSE回帰から、34牌種×5枚数のSoftmaxと疎カテゴリ交差エントロピーへ変更。',
       '初期分布は公開残り牌プールからの超幾何分布。初期期待枚数は従来の残り牌比例予測と一致。',
       '公開残り枚数や対象者の伏せ牌枚数を超えるクラスは確率0。牌ごとの周辺分布であり、手牌全体の同時分布ではない。',
       'パラメータ数は従来28226、新モデル32714で、出力ヘッド分が増加する。出力形式・損失・分布の表現に必要な制約以外はできるだけ一致させた。',
       '主比較はP(0)..P(4)から期待枚数=sum(k*P(k))を計算し、従来と同じ最小費用流で整数配分。分布に基づく別の配分器は導入していない。',
       '両モデルに同じ6信号・正則化500の打牌傾向補正を適用。係数はそれぞれ学習対局のみで推定。',
       'SavedModelのcount_probabilitiesは補正前の学習済み確率。HandPredictorの期待枚数には追加の線形補正が入るため、その平均とは区別する。',
       '保有判定は期待枚数0.5以上、表示は整数配分かつ期待枚数0.35以上。従来と同じ。',
       'MAE/MSE/F1は評価全体、一致枚数・表示的中率は共通seed42の256観測（相手768人分）。',
       '', '主比較（補正後）: 指標 / 従来MSE200 / 新0〜4枚分布200']
getters=[('MAE',lambda m:m['model_mae']),('MSE',lambda m:m['model_mse']),
         ('保有判定F1',lambda m:m['presence']['f1']),
         ('平均一致枚数',lambda m:m['mean_matched_tiles_per_opponent']['joint']),
         ('表示牌的中率',lambda m:m['display']['precision'])]
for title,get in getters: lines.append(title+' / '+' / '.join(f'{get(m):.9f}' for m in models))
lines+=['','補正前同士: 指標 / 従来MSE200 / 新0〜4枚分布200']
for title,get in getters: lines.append(title+' / '+' / '.join(f'{get(raw[n]):.9f}' for n in NAMES))
lines+=['','対局別MAE（補正後） / 従来 / 新モデル']
for g in models[0]['by_game_mae']:
    lines.append(g+' / '+' / '.join(f"{m['by_game_mae'][g]:.9f}" for m in models))
wins=sum(models[1]['by_game_mae'][g]<models[0]['by_game_mae'][g] for g in models[0]['by_game_mae'])
lines += [f'対局別MAE改善: 8対局中{wins}件。', '', '追加の分布診断（主指標とは別）:',json.dumps(diagnostics,ensure_ascii=False,indent=2),
          '牌単位の枚数正答率は0枚の多さに影響される。丸め値と分布最頻値の比較であり、主比較の制約付き手牌とは異なる。',
          'NLL/Brierは新モデルの生の分布に対する値。従来MSEモデルには直接学習した確率分布がないため同じ列の値は作らない。',
          'offline_probability_example.jsonに固定評価サンプル1件の0〜4枚分布を保存。実手牌はオフライン評価用として明示。',
          '', '条件上の限界:',
          '既存200対局版は途中保存から再開しており、学習中のshuffle乱数列までの完全一致は保証しない。',
          '既存の評価8対局を繰り返し使用。1seedであり、最終判断には新しい独立評価対局での確認が必要。',
          'GUI/engineや既定モデルは変更していない。',
          '', '再実行:', 'python tenhou_data/experiments/count_distribution_200/train.py',
          'python tenhou_data/experiments/count_distribution_200/compare.py']
(OUT/'comparison_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines),flush=True)
