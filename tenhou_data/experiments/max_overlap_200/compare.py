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
SOURCE='pifw_count_distribution_0to4_200';NEW='pifw_count_distribution_max_overlap_200'
MSE='pifw_mse_high_dan_200'
source=HandPredictor(model_path(SOURCE));mse=HandPredictor(model_path(MSE));new=HandPredictor(model_path(NEW))
assert new.manifest.get('discard_pattern') is None
for key in ('train_game_ids','test_game_ids','feature_names','seed','epochs','batch_size','width','learning_rate'):
    assert source.manifest[key]==new.manifest[key]==mse.manifest[key],key
assert not set(source.manifest['train_game_ids']) & set(source.manifest['test_game_ids'])
files,_,_=select_csvs(ROOT/'tenhou_data/converted/after','L',42)
x,y,events=load_dataset(files,set(source.manifest['test_game_ids']),'counts')
flat=x.reshape(-1,390)
raw=[];corrected=[];mse_corrected=[];probabilities=[]
for start in range(0,len(flat),512):
    batch=flat[start:start+512].astype(np.float32)
    outputs=source.serving(features=batch)
    raw.append(outputs['expected_counts'].numpy());probabilities.append(outputs['count_probabilities'].numpy())
    corrected.append(source.predict_features(batch));mse_corrected.append(mse.predict_features(batch))
raw=np.concatenate(raw).reshape(y.shape);corrected=np.concatenate(corrected).reshape(y.shape)
mse_corrected=np.concatenate(mse_corrected).reshape(y.shape)
p=np.concatenate(probabilities).reshape((*y.shape,5))
np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
# New default inference uses the same raw forecast and frozen probability head.
np.testing.assert_allclose(new.predict_features(flat[:128]),raw.reshape(-1,34)[:128],rtol=1e-6,atol=1e-6)
forecasts={'ce_raw_squared_error':raw,'ce_raw_max_overlap':raw,
           'ce_corrected_squared_error':corrected,'mse_corrected_squared_error':mse_corrected}
point_metrics={name:{'model_mae':float(np.abs(values-y).mean()),
                    **count_metrics(values,y,x[:,0,-35:-1])} for name,values in forecasts.items()}
primary=random.Random(42).sample(range(len(x)),256)
games=[];case_game=np.empty(len(x),dtype=object);offset=0
rng=random.Random(4242);extended=[]
for _,_,info in files:
    if info['game_id'] not in source.manifest['test_game_ids']:continue
    length=int(info['training_rows'])*4
    games.append((info['game_id'],offset,length))
    case_game[offset:offset+length]=info['game_id']
    extended.extend(rng.sample(range(offset,offset+length),min(128,length)))
    offset+=length
assert offset==len(x) and len(extended)==1024
(OUT/'evaluation_cases.json').write_text(json.dumps({'legacy_seed':42,'legacy_cases':primary,
    'stratified_seed':4242,'stratified_cases':extended,'stratified_cases_per_game':128,
    'test_game_ids':source.manifest['test_game_ids']},indent=2)+'\n')


def evaluate_cases(indices,label):
    rows={name:[] for name in forecasts};utility_checks=0;sample_example=None
    for j,index in enumerate(indices):
        remaining=x[index,0,-35:-1].astype(int).tolist();sizes=x[index,:,-1].astype(int).tolist()
        probability,_,_=validated_probabilities(p[index],remaining,sizes)
        hands={}
        for name in forecasts:
            if name=='ce_raw_max_overlap':
                hands[name],_=allocate_max_expected_overlap(probability,remaining,sizes)
            else:
                hands[name],_=assign_hands(forecasts[name][index],remaining,sizes,'joint')
        old_u=model_expected_overlap(hands['ce_raw_squared_error'],probability)
        new_u=model_expected_overlap(hands['ce_raw_max_overlap'],probability)
        if new_u+1e-7<old_u:raise AssertionError('New allocation reduced model-expected utility')
        utility_checks+=1
        for name,hand in hands.items():
            shown=np.where(forecasts[name][index]>=DISPLAY_THRESHOLD,hand,0)
            truth=y[index]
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
                'new_assigned_counts':hands['ce_raw_max_overlap'].tolist(),
                'actual_counts_offline_only':y[index].tolist()}
            np.testing.assert_array_equal(new.allocate_features(x[index])[0],hands['ce_raw_max_overlap'])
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
        if name.startswith('ce_raw'):
            summaries[name]['model_expected_matched_per_opponent']=total('predicted_overlap')/(3*len(records))
    (OUT/(label+'_case_results.json')).write_text(json.dumps(rows,indent=2)+'\n')
    return {'models':summaries,'model_utility_nondecrease_checks':utility_checks},sample_example

primary_result,example=evaluate_cases(primary,'legacy_256')
extended_result,_=evaluate_cases(extended,'stratified_1024')
(OUT/'offline_allocation_example.json').write_text(json.dumps(example,ensure_ascii=False,indent=2)+'\n')
deltas=np.array([extended_result['models']['ce_raw_max_overlap']['by_game_matched'][g]
                 -extended_result['models']['ce_raw_squared_error']['by_game_matched'][g] for g,_,_ in games])
bootstrap=np.random.default_rng(42).choice(deltas,(10000,len(deltas)),replace=True).mean(1)
interval=np.quantile(bootstrap,[.025,.975]).tolist()
result={'source_model':SOURCE,'new_model':NEW,'test_games':8,'test_positions':len(x)//4,
        'training_games':200,'retrained':False,'point_metrics':point_metrics,
        'legacy_256':primary_result,'stratified_1024':extended_result,
        'stratified_game_bootstrap_delta_95pct':interval,
        'stratified_games_improved':int((deltas>0).sum()),'stratified_games_tied':int((deltas==0).sum())}
# Previous fixed-panel results are a regression guard for the unchanged decoders.
previous=json.loads((ROOT/'tenhou_data/experiments/count_distribution_200/raw_comparison.json').read_text())
assert abs(primary_result['models']['ce_raw_squared_error']['mean_matched_tiles_per_opponent']-
           previous[SOURCE]['mean_matched_tiles_per_opponent']['joint'])<1e-8
(OUT/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
new_panel=primary_result['models']['ce_raw_max_overlap']
canonical={**point_metrics['ce_raw_max_overlap'],'allocation_strategy':'max_expected_overlap',
           'allocation_cases':256,'mean_matched_tiles_per_opponent':{'joint':new_panel['mean_matched_tiles_per_opponent']},
           'display':{'threshold':DISPLAY_THRESHOLD,'precision':new_panel['display_precision'],
                      'hits':new_panel['display_hits'],'shown':new_panel['display_shown']},
           'test_games':8,'test_positions':len(x)//4,'stratified_1024':extended_result['models']['ce_raw_max_overlap']}
(model_path(NEW)/'metrics.json').write_text(json.dumps(canonical,ensure_ascii=False,indent=2)+'\n')
(model_path(NEW)/'allocation_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
labels={'ce_raw_squared_error':'分布モデル・補正前・旧配分（主比較の対照）',
        'ce_raw_max_overlap':'分布モデル・補正前・一致枚数最大化（新）',
        'ce_corrected_squared_error':'分布モデル・補正あり・旧配分（参考）',
        'mse_corrected_squared_error':'MSEモデル・補正あり・旧配分（参考）'}
conclusion=f"主比較の平均一致枚数: 旧{primary_result['models']['ce_raw_squared_error']['mean_matched_tiles_per_opponent']:.3f}枚、新{new_panel['mean_matched_tiles_per_opponent']:.3f}枚。補正ありの参考モデルとは条件を区別して判断する。"
lines=['学習済み分布モデル＋一致枚数の期待値を最大化する配分の比較','',conclusion,'',
       '新モデル: '+NEW,'親モデル: '+SOURCE,
       '学習済みKerasとSavedModelの全ファイルが親モデルとSHA-256一致。再学習・確率校正・閾値調整は行っていない。',
       '主比較は同じ補正前のP(0)..P(4)と期待枚数を固定し、配分の目的関数のみを変更。',
       '旧配分は期待枚数との二乗誤差を最小化。新配分は各k枚目の価値P(T>=k)の合計を最大化。',
       '人数ごとの伏せ牌枚数・同種牌の全員合計残り枚数の制約を保持。費用は確率×10億で整数化。',
       '新しい保存モデルの既定推論は補正前の分布を使用。既存の平均値への線形補正を分布へ流用していない。',
       '補正ありモデルは参考値であり、これらとの比較差には補正の有無も含まれる。',
       '入力390特徴量、学習200対局・214620局面・2575440行・12epoch・seed42は親モデルのまま。',
       '評価は共通の未学習8対局・9308局面。表示閾値は期待枚数0.35を維持。',
       'MAE/MSE/期待枚数0.5による保有F1は予測分布が固定なので主比較では不変。配分結果の精度を比較する。',
       '', '全評価局面の期待枚数指標（主比較の旧・新で共通）:',json.dumps(point_metrics['ce_raw_max_overlap'],ensure_ascii=False,indent=2)]
for title,panel in [('従来と同一の256観測（seed42）',primary_result),('追加の1024観測（各対局128観測、seed4242）',extended_result)]:
    lines+=['',title,'方式 / 平均一致枚数 / 表示的中率 / 平均表示枚数 / 2枚以上の予想件数 / 2枚以上の的中件数']
    for name,values in panel['models'].items():
        lines.append(f"{labels[name]} / {values['mean_matched_tiles_per_opponent']:.9f} / {values['display_precision']:.9f} / {values['display_mean_tiles_per_opponent']:.6f} / {values['pair_predicted']} / {values['pair_hits']}")
lines+=['','1024観測の対局別平均一致枚数: 対局ID / 旧配分 / 新配分']
for g,_,_ in games:
    lines.append(g+' / '+str(extended_result['models']['ce_raw_squared_error']['by_game_matched'][g])+' / '+str(extended_result['models']['ce_raw_max_overlap']['by_game_matched'][g]))
lines += [f'対局別改善: {int((deltas>0).sum())}/8、同点{int((deltas==0).sum())}/8。',
          f'1024観測の対局単位bootstrap参考95%区間（新−旧）: {interval}',
          'モデル内の期待一致枚数が減らないことを全1280比較ケースで確認。これは真の的中枚数の保証とは異なる。',
          '追加1024観測も同じ8対局由来であり、新しい独立テスト対局ではない。旧256観測との重複もあり得る。',
          '評価8対局を繰り返し使っているため、安定性や汎化の最終確認には新規対局が必要。',
          'GUI/engineの変更・既定モデルの切り替えは行っていない。',
          '', '再実行:', 'python tenhou_data/experiments/max_overlap_200/make_model.py',
          'python tenhou_data/experiments/max_overlap_200/compare.py',
          '標準評価CLIでも新保存モデルのallocation_strategyを使用するよう対応。']
(OUT/'comparison_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines),flush=True)
