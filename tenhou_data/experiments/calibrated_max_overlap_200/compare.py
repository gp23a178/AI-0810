"""Paired frozen-distribution allocation comparison; no fitting or label-dependent selection."""
import json
import random
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from aite_tehai_gakushu import select_csvs
from pifw_moderu_seisei import load_dataset,count_metrics
from pifw_tehai_yosoku import HandPredictor,assign_hands,model_path,DISPLAY_THRESHOLD
from pifw_overlap_allocation import allocate_max_expected_overlap,validated_probabilities,model_expected_overlap
SOURCE='pifw_count_distribution_0to4_200';NEW='pifw_count_distribution_calibrated_max_overlap_200'
MSE='pifw_mse_high_dan_200'
source=HandPredictor(model_path(SOURCE));mse=HandPredictor(model_path(MSE));new=HandPredictor(model_path(NEW))
assert new.manifest.get('discard_pattern') is None
for key in ('train_game_ids','test_game_ids','feature_names','seed','epochs','batch_size','width','learning_rate'):
    assert source.manifest[key]==new.manifest[key]==mse.manifest[key],key
assert not set(source.manifest['train_game_ids']) & set(source.manifest['test_game_ids'])
files,_,_=select_csvs(ROOT/'tenhou_data/converted/after','L',42)
x,y,events=load_dataset(files,set(source.manifest['test_game_ids']),'counts')
flat=x.reshape(-1,390)
raw=[];corrected=[];mse_corrected=[];probabilities=[];calibrated=[];cal_probabilities=[]
for start in range(0,len(flat),512):
    batch=flat[start:start+512].astype(np.float32)
    outputs=source.serving(features=batch)
    raw.append(outputs['expected_counts'].numpy());probabilities.append(outputs['count_probabilities'].numpy())
    calibrated_outputs=new.serving(features=batch)
    calibrated.append(calibrated_outputs['expected_counts'].numpy());cal_probabilities.append(calibrated_outputs['count_probabilities'].numpy())
    corrected.append(source.predict_features(batch));mse_corrected.append(mse.predict_features(batch))
raw=np.concatenate(raw).reshape(y.shape);corrected=np.concatenate(corrected).reshape(y.shape)
mse_corrected=np.concatenate(mse_corrected).reshape(y.shape)
p=np.concatenate(probabilities).reshape((*y.shape,5))
calibrated=np.concatenate(calibrated).reshape(y.shape)
cal_p=np.concatenate(cal_probabilities).reshape((*y.shape,5))
np.testing.assert_allclose(cal_p.sum(-1),1,atol=1e-6)
assert np.all(cal_p[p==0]==0)
np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
# Default inference and exported probabilities refer to the same calibrated forecast.
np.testing.assert_allclose(new.predict_features(flat[:128]),calibrated.reshape(-1,34)[:128],rtol=1e-6,atol=1e-6)
forecasts={'ce_raw_squared_error':raw,'ce_raw_max_overlap':raw,
           'ce_calibrated_max_overlap':calibrated,'ce_calibrated_squared_error':calibrated,
           'ce_corrected_squared_error':corrected,'mse_corrected_squared_error':mse_corrected}
point_metrics={name:{'model_mae':float(np.abs(values-y).mean()),
                    **count_metrics(values,y,x[:,0,-35:-1])} for name,values in forecasts.items()}
panels=json.loads((ROOT/'tenhou_data/experiments/max_overlap_200/evaluation_cases.json').read_text())
assert panels['test_game_ids']==source.manifest['test_game_ids']
primary=panels['legacy_cases'];extended=panels['stratified_cases']
games=[];case_game=np.empty(len(x),dtype=object);offset=0
for _,_,info in files:
    if info['game_id'] not in source.manifest['test_game_ids']:continue
    length=int(info['training_rows'])*4
    games.append((info['game_id'],offset,length));case_game[offset:offset+length]=info['game_id'];offset+=length
assert offset==len(x) and len(primary)==256 and len(extended)==1024
(OUT/'evaluation_cases.json').write_text(json.dumps({'legacy_seed':42,'legacy_cases':primary,
    'stratified_seed':4242,'stratified_cases':extended,'stratified_cases_per_game':128,
    'test_game_ids':source.manifest['test_game_ids']},indent=2)+'\n')


def confusion_metrics(matrix):
    matrix=np.asarray(matrix,dtype=np.int64)
    rows=matrix.sum(1);cols=matrix.sum(0);diagonal=np.diag(matrix)
    per_count=[]
    for k in range(5):
        precision=float(diagonal[k]/max(1,cols[k]));recall=float(diagonal[k]/max(1,rows[k]))
        per_count.append({'count':k,'actual':int(rows[k]),'predicted':int(cols[k]),'correct':int(diagonal[k]),
            'precision':precision,'recall':recall,'f1':2*precision*recall/max(1e-30,precision+recall)})
    return {'confusion_matrix':matrix.tolist(),'accuracy':float(diagonal.sum()/matrix.sum()),'macro_f1':float(np.mean([v['f1'] for v in per_count])),'per_count':per_count}

native_metrics={}
for label,distribution in [('uncalibrated',p),('calibrated',cal_p)]:
    truth=y.reshape(-1,34);dist=distribution.reshape(-1,34,5)
    mode=dist.argmax(-1)
    matrix=np.bincount((truth.astype(int)*5+mode).ravel(),minlength=25).reshape(5,5)
    chosen=np.take_along_axis(dist,truth[:,:,None].astype(int),axis=-1)[:,:,0]
    native_metrics[label]={**confusion_metrics(matrix),'nll':float(-np.log(np.maximum(chosen,1e-30)).mean()),
        'brier':float(np.mean(np.sum(dist*dist,axis=-1)-2*chosen+1))}


def evaluate_cases(indices,label):
    rows={name:[] for name in forecasts};utility_checks=0;sample_example=None
    matrices={name:np.zeros((5,5),dtype=np.int64) for name in forecasts}
    for j,index in enumerate(indices):
        remaining=x[index,0,-35:-1].astype(int).tolist();sizes=x[index,:,-1].astype(int).tolist()
        probability,_,_=validated_probabilities(p[index],remaining,sizes)
        cal_probability,_,_=validated_probabilities(cal_p[index],remaining,sizes)
        hands={}
        for name in forecasts:
            if name=='ce_raw_max_overlap':
                hands[name],_=allocate_max_expected_overlap(probability,remaining,sizes)
            elif name=='ce_calibrated_max_overlap':
                hands[name],_=allocate_max_expected_overlap(cal_probability,remaining,sizes)
            else:
                hands[name],_=assign_hands(forecasts[name][index],remaining,sizes,'joint')
        old_u=model_expected_overlap(hands['ce_raw_squared_error'],probability)
        new_u=model_expected_overlap(hands['ce_raw_max_overlap'],probability)
        if new_u+1e-7<old_u:raise AssertionError('New allocation reduced model-expected utility')
        cal_old=model_expected_overlap(hands['ce_calibrated_squared_error'],cal_probability)
        cal_new=model_expected_overlap(hands['ce_calibrated_max_overlap'],cal_probability)
        if cal_new+1e-7<cal_old:raise AssertionError('Calibrated overlap allocation objective decreased')
        utility_checks+=1
        for name,hand in hands.items():
            shown=np.where(forecasts[name][index]>=DISPLAY_THRESHOLD,hand,0)
            truth=y[index]
            matrices[name]+=np.bincount((truth.astype(int)*5+hand).ravel(),minlength=25).reshape(5,5)
            rows[name].append({'index':int(index),'game_id':str(case_game[index]),
                'matched':int(np.minimum(hand,truth).sum()),
                'display_hits':int(np.minimum(shown,truth).sum()),'display_shown':int(shown.sum()),
                'pair_actual':int((truth>=2).sum()),'pair_predicted':int((hand>=2).sum()),
                'pair_hits':int(((truth>=2)&(hand>=2)).sum()),
                'assigned_tp':int(((truth>0)&(hand>0)).sum()),
                'assigned_fp':int(((truth==0)&(hand>0)).sum()),
                'assigned_fn':int(((truth>0)&(hand==0)).sum()),
                'predicted_overlap':model_expected_overlap(hand,probability) if name.startswith('ce_raw') else None})
        if j==0:
            sample_example={'evaluation_only':True,'case_index':int(index),'game_id':str(case_game[index]),
                'raw_expected_counts':raw[index].tolist(),'count_probabilities':probability.tolist(),
                'old_assigned_counts':hands['ce_raw_squared_error'].tolist(),
                'new_assigned_counts':hands['ce_calibrated_max_overlap'].tolist(),
                'calibrated_count_probabilities':cal_probability.tolist(),
                'actual_counts_offline_only':y[index].tolist()}
            np.testing.assert_array_equal(new.allocate_features(x[index])[0],hands['ce_calibrated_max_overlap'])
        if (j+1)%128==0:print(f'{label}: {j+1}/{len(indices)} cases',flush=True)
    summaries={}
    for name,records in rows.items():
        def total(key):return sum(r[key] for r in records)
        shown=total('display_shown'); pair_pred=total('pair_predicted');pair_truth=total('pair_actual')
        tp,fp,fn=[total(k) for k in ('assigned_tp','assigned_fp','assigned_fn')]
        summaries[name]={'cases':len(records),'mean_matched_tiles_per_opponent':total('matched')/(3*len(records)),
            'display_precision':total('display_hits')/max(1,shown),
            'display_mean_tiles_per_opponent':shown/(3*len(records)),
            'display_hits':total('display_hits'),'display_shown':shown,
            'pair_actual':pair_truth,'pair_predicted':pair_pred,'pair_hits':total('pair_hits'),
            'pair_precision':total('pair_hits')/max(1,pair_pred),'pair_recall':total('pair_hits')/max(1,pair_truth),
            'assigned_presence_f1':2*tp/max(1,2*tp+fp+fn),
            'by_game_matched':{g:sum(r['matched'] for r in records if r['game_id']==g)/(3*sum(r['game_id']==g for r in records))
                               for g,_,_ in games if any(r['game_id']==g for r in records)}}
        summaries[name]['exact_count_metrics']=confusion_metrics(matrices[name])
        if name.startswith('ce_raw'):
            summaries[name]['model_expected_matched_per_opponent']=total('predicted_overlap')/(3*len(records))
    (OUT/(label+'_case_results.json')).write_text(json.dumps(rows,indent=2)+'\n')
    return {'models':summaries,'model_utility_nondecrease_checks':utility_checks},sample_example

primary_result,example=evaluate_cases(primary,'legacy_256')
extended_result,_=evaluate_cases(extended,'stratified_1024')
(OUT/'offline_allocation_example.json').write_text(json.dumps(example,ensure_ascii=False,indent=2)+'\n')
deltas=np.array([extended_result['models']['ce_calibrated_max_overlap']['by_game_matched'][g]
                 -extended_result['models']['ce_raw_max_overlap']['by_game_matched'][g] for g,_,_ in games])
bootstrap=np.random.default_rng(42).choice(deltas,(10000,len(deltas)),replace=True).mean(1)
interval=np.quantile(bootstrap,[.025,.975]).tolist()
result={'source_model':SOURCE,'new_model':NEW,'test_games':8,'test_positions':len(x)//4,
        'training_games':200,'retrained_base_network':False,'calibration_trainable_parameters':28,
        'point_metrics':point_metrics,'native_probability_metrics':native_metrics,
        'legacy_256':primary_result,'stratified_1024':extended_result,
        'stratified_game_bootstrap_delta_95pct':interval,
        'stratified_games_improved':int((deltas>0).sum()),'stratified_games_tied':int((deltas==0).sum())}
# Previous fixed-panel results are a regression guard for the unchanged decoders.
previous=json.loads((ROOT/'tenhou_data/experiments/count_distribution_200/raw_comparison.json').read_text())
assert abs(primary_result['models']['ce_raw_squared_error']['mean_matched_tiles_per_opponent']-
           previous[SOURCE]['mean_matched_tiles_per_opponent']['joint'])<1e-8
(OUT/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
new_panel=primary_result['models']['ce_calibrated_max_overlap']
canonical={**point_metrics['ce_calibrated_max_overlap'],'allocation_strategy':'max_expected_overlap',
           'allocation_cases':256,'mean_matched_tiles_per_opponent':{'joint':new_panel['mean_matched_tiles_per_opponent']},
           'display':{'threshold':DISPLAY_THRESHOLD,'precision':new_panel['display_precision'],
                      'hits':new_panel['display_hits'],'shown':new_panel['display_shown']},
           'test_games':8,'test_positions':len(x)//4,'stratified_1024':extended_result['models']['ce_calibrated_max_overlap']}
(model_path(NEW)/'metrics.json').write_text(json.dumps(canonical,ensure_ascii=False,indent=2)+'\n')
(model_path(NEW)/'allocation_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
labels={'ce_raw_squared_error':'分布モデル・補正なし・旧配分',
        'ce_raw_max_overlap':'分布モデル・補正なし・一致枚数最大化（主比較の対照）',
        'ce_calibrated_max_overlap':'全5クラス補正・一致枚数最大化（新）',
        'ce_calibrated_squared_error':'全5クラス補正・旧配分（配分効果の確認）',
        'ce_corrected_squared_error':'従来の平均値補正・分布モデル・旧配分',
        'mse_corrected_squared_error':'従来の平均値補正・MSEモデル・旧配分'}
lines=['全5クラスの確率補正＋一致枚数最大化配分の比較','',
       '新モデル: '+NEW,
       f"主比較（1024観測）の平均一致枚数: 補正前 {extended_result['models']['ce_raw_max_overlap']['mean_matched_tiles_per_opponent']:.9f} → 全5クラス補正後 {extended_result['models']['ce_calibrated_max_overlap']['mean_matched_tiles_per_opponent']:.9f}。",
       f"従来MSE参考モデル（同じ1024観測）: {extended_result['models']['mse_corrected_squared_error']['mean_matched_tiles_per_opponent']:.9f}。",
       f"分布のNLL（小さいほど良い）: {native_metrics['uncalibrated']['nll']:.9f} → {native_metrics['calibrated']['nll']:.9f}。",
       f"最終配分の予想回数（1024観測）: 3枚 {extended_result['models']['ce_calibrated_max_overlap']['exact_count_metrics']['per_count'][3]['predicted']}件、4枚 {extended_result['models']['ce_calibrated_max_overlap']['exact_count_metrics']['per_count'][4]['predicted']}件。0〜4枚の確率を出力するが、少数クラスを当てる課題は残る。",
       f"期待枚数のMAE: 新モデル {point_metrics['ce_calibrated_max_overlap']['model_mae']:.9f}、従来の平均値補正分布モデル {point_metrics['ce_corrected_squared_error']['model_mae']:.9f}。MAEは小さいほど良く、全指標での改善ではない。",
       '全5クラスを出力できる設計と、各枚数を十分な精度で予測できることは別である。3・4枚についても下記の実測成績を確認する。','',
       '元の0〜4枚分布ネットワークを固定し、公開情報6信号から全5クラスの確率を調整する28パラメータのみを学習。',
       '学習対象は元と同じ200対局・214620局面・2575440行。評価8対局・9308局面は学習に使用しない。',
       '補正用信号は同種牌の河、近い数牌の河、河と副露の色の偏り、進行度との組み合わせ。時系列の打牌順序や手出し区別は今回追加していない。',
       '補正は各枚数のlog確率に加算して再正規化。0枚を基準logitとし、1〜4枚の4クラス×(6特徴+バイアス)=28パラメータ。',
       '確率の総和1と不可能枚数の確率0を保持。期待枚数は補正後のP(0)..P(4)から算出し、同じ補正後分布で配分。平均値への旧線形補正は重ねていない。',
       '補正器の学習は固定12epoch、batch128、Adam学習率0.001、L2=0.00001、seed42。クラス重み・サンプリング変更なし。',
       '今回は学習用200対局すべてで補正を学習し、評価を見た設定選択や早期終了は行っていない。元ネットワークの重み不変を各epochで検証。',
       '従来の6信号を使うが、平均値への回帰補正から、全5クラスへの交差エントロピー補正に変更している。',
       '256観測と各対局128件の1024観測は前回保存した同じケース一覧を再利用。表示閾値は期待枚数0.35のまま。',
       '全評価局面で期待枚数のMAE/MSE/F1と生の分布の枚数別混同行列を評価。配分後の混同行列は上記固定パネルで評価。',
       '', '全評価局面の期待枚数MAE / MSE / F1（期待枚数0.5閾値）']
for key in ['ce_raw_max_overlap','ce_calibrated_max_overlap','ce_corrected_squared_error','mse_corrected_squared_error']:
    m=point_metrics[key];lines.append(f"{labels[key]} / {m['model_mae']:.9f} / {m['model_mse']:.9f} / {m['presence']['f1']:.9f}")
for title,panel in [('従来と同じ256観測',primary_result),('前回と同じ1024観測',extended_result)]:
    lines+=['',title,'方式 / 平均一致枚数 / 表示的中率 / 平均表示枚数 / 配分後の枚数完全一致率']
    for key,m in panel['models'].items():
        lines.append(f"{labels[key]} / {m['mean_matched_tiles_per_opponent']:.9f} / {m['display_precision']:.9f} / {m['display_mean_tiles_per_opponent']:.6f} / {m['exact_count_metrics']['accuracy']:.9f}")
lines+=['','生の分布の0〜4枚別成績（全評価、最頻値による枚数判定）',json.dumps(native_metrics,ensure_ascii=False,indent=2)]
for key in ['ce_raw_max_overlap','ce_calibrated_max_overlap']:
    lines+=['',labels[key]+' の配分後0〜4枚別成績（1024観測）',json.dumps(extended_result['models'][key]['exact_count_metrics'],ensure_ascii=False,indent=2)]
lines += [f'1024観測の対局別一致枚数改善: {int((deltas>0).sum())}/8、同点{int((deltas==0).sum())}/8。',
          f'対局単位bootstrap参考95%区間（新補正−補正なし、同じ最大化配分）: {interval}',
          '混同行列は行が正解0〜4枚、列が予想0〜4枚。完全一致率は0枚の多さに左右されるため枚数別precision/recallも併記。',
          '評価8対局は繰り返し使用している。同じ対局内の1024観測は独立した新規対局ではない。最終確認には別の未使用対局が必要。',
          '新補正は少数パラメータだが、元NNが学習した200対局で補正も学習している。独立の補正用検証対局や交差検証による追加確認は未実施。',
          '補正器の途中保存から再開しているため、shuffleの乱数列まで一括実行と完全一致するわけではない。固定出力キャッシュと全体モデル計算の学習更新一致はテスト済み。',
          'GUI/engineの変更・既定モデルの切り替えは行っていない。',
          '導入先の入力対応についてはdeployment_input_audit.txtを参照。河の枚数等は使用しているが、countsモデルは打牌順序や手出し/ツモ切りを入力していない。',
          '', '再実行:', 'python tenhou_data/experiments/calibrated_max_overlap_200/train.py',
          'python tenhou_data/experiments/calibrated_max_overlap_200/compare.py']
(OUT/'comparison_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines),flush=True)
