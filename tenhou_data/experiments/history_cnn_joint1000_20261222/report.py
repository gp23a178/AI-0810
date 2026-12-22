from joint_common import *
import csv
from collections import Counter
def main():
 frozen=read(OUT/'models_frozen.json');protocol=read(OUT/'protocol.json');split=read(OUT/'datasets.json')
 for k,h in frozen['sources'].items():assert sha(OUT/k)==h,('Frozen source changed',k)
 for k,h in frozen['exports'].items():assert sha(OUT/k)==h,k
 for k,h in protocol['previous_sources_and_weights'].items():assert sha(ROOT/k)==h,k
 assert baseline_hashes()==protocol['baseline_hashes']==split['baseline_hashes']
 origin=read(PREV/'datasets.json');history=read(OUT/'history_evidence.json');finals=split['final']
 assert len({g['game_id'] for g in finals})==len({g['xml_sha256'] for g in finals})==200
 assert not {g['game_id'] for g in finals}&set(history['excluded_ids'])
 assert not {g['xml_sha256'] for g in finals}&set(history['possible_xml_hashes'])
 for role in ('train','development'):
  assert split[role]==origin[role]
  assert not {g['game_id'] for g in finals}&{g['game_id'] for g in split[role]}
  assert not {g['xml_sha256'] for g in finals}&{g['xml_sha256'] for g in split[role]}
  for k,info in protocol['data'][role]['files'].items():assert sha(PREV/'cache'/role/(k+'.npy'))==info['sha256']
 for k,info in read(OUT/'final_prepared.json')['files'].items():assert sha(OUT/'cache/final'/(k+'.npy'))==info['sha256']
 keys=[f'{c}_{s}' for c in (*CONFIGS,'initial') for s in SEEDS];rows={};ss={};cm={};timings={}
 for key in keys:
  p=OUT/'scores'/(key+'.npz');meta=read(p.with_suffix('.json'));assert sha(p)==meta['sha256'];timings[key]=meta
  with np.load(p) as z:rows[key]=z['game_metrics'];ss[key]=z['stratum_metrics'];cm[key]=z['confusion']
 names=legacy().STRATA;w=np.random.default_rng(SEED+100).multinomial(200,[1/200]*200,size=10000).astype(float)
 def metric(a,b,family=None):
  if np.sum(b)==0:return dict(value=None,ci95=[None,None])
  den=w@b;valid=den>0;boot=(w@a)[valid]/den[valid]
  out=dict(value=float(np.sum(a)/np.sum(b)),ci95=np.percentile(boot,[2.5,97.5]).tolist())
  if family:out['simultaneous95']=np.percentile(boot,[100*.025/family,100*(1-.025/family)]).tolist()
  return out
 def summary(v,s):
  m=dict(matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),expected_count_mae=metric(v[:,4],v[:,3]),
   match_fraction=metric(v[:,0],v[:,5]),complete_hand_accuracy=metric(v[:,6],v[:,1]),
   opponent_hands=int(round(v[:,1].sum())),true_tiles=int(round(v[:,5].sum())),size_violations=int(v[:,7].sum()),strata={})
  for i,name in enumerate(names):
   a=s[:,i];m['strata'][name]=dict(hands=int(round(a[:,1].sum())),matches=metric(a[:,0],a[:,1]),match_fraction=metric(a[:,0],a[:,2]),complete_hand_accuracy=metric(a[:,3],a[:,1]))
  return m
 values={};sub={};models={}
 for c in (*CONFIGS,'initial'):
  values[c]=np.mean([rows[f'{c}_{s}'] for s in SEEDS],0);sub[c]=np.mean([ss[f'{c}_{s}'] for s in SEEDS],0)
  m=summary(values[c],sub[c]);m['name']=NAMES.get(c,'追加学習前の標準CNN1000')
  m['per_seed_matches']=[float(rows[f'{c}_{s}'][:,0].sum()/rows[f'{c}_{s}'][:,1].sum()) for s in SEEDS]
  m['confusion_actual_by_displayed_count']=np.mean([cm[f'{c}_{s}'].sum(0) for s in SEEDS],0).tolist();models[c]=m
 ri=names.index('riichi')
 r=dict(test_games=200,positions=timings[keys[0]]['positions'],opponent_hands=timings[keys[0]]['opponent_hands'],
  training_games=1000,development_games=200,training_positions=read(PREV/'train_index.json')['positions'],
  development_positions=read(PREV/'development_index.json')['positions'],seeds=list(SEEDS),models=models,
  primary_difference=metric(values['joint'][:,0]-values['frozen'][:,0],values['frozen'][:,1],2),
  riichi_difference=metric(sub['joint'][:,ri,0]-sub['frozen'][:,ri,0],sub['frozen'][:,ri,1],2),
  vs_initial={c:metric(values[c][:,0]-values['initial'][:,0],values[c][:,1],2) for c in CONFIGS},
  per_seed_differences=[float((rows[f'joint_{s}'][:,0]-rows[f'frozen_{s}'][:,0]).sum()/rows[f'frozen_{s}'][:,1].sum()) for s in SEEDS],
  fits=frozen['fits'],preselected=frozen['selected'],selected_actual_models={},timings=timings,
  uncertainty='10000 paired whole-game bootstrap conditional on3 training seeds; not600 games or probability ensembling',
  production_unchanged=True,previous_studies_unchanged=True,final_independent=True,
  elapsed_seconds=time.time()-START,training_seconds_sum=sum(f['training_seconds'] for f in frozen['fits'].values()))
 for c in CONFIGS:
  seed=frozen['selected_per_config'][c];key=f'{c}_{seed}'
  r['selected_actual_models'][c]=dict(seed=seed,**summary(rows[key],ss[key]))
 r['dataset_summary']={role:dict(games=len(split[role]),rank_counts=dict(Counter(str(g['starting_rank_code']) for g in split[role])),representatives=dict(Counter(g['source_player'] for g in split[role]))) for role in ('train','development','final')}
 save(OUT/'results.json',r)
 def fmt(m):
  if m['value'] is None:return '対象なし'
  return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
 lines=['# 履歴固定と履歴・CNN一体学習の比較','',
 '同じ学習1,000対局・調整200対局で、履歴モデルを固定する構成と本体も更新する構成を比較。GUI／engine・現行モデルは変更なし。','',
 '各初期値とも、前回の標準CNN1000の最良重みと履歴2000本体を共通の出発点とした。前回CNNの80周学習に、同じ1,000対局で20周追加した。独立した学習対局をさらに1,000増やした意味ではない。立直前後の追加15特徴は両方式で無効。','',
 f"学習{r['training_positions']:,}局面・調整{r['development_positions']:,}局面、各対局最大32局面。両方式で同じ3初期値・局面・順序・正解・128局面ごとの更新・採用条件。",
 '16局面ずつの勾配を128局面分まとめてから更新。履歴長で並べ替え、保存済みの最大256イベントの範囲から余分なパディングだけを削った。両方式の履歴範囲は同じ。本体のドロップアウトは両方式とも無効にして、重み更新の差を切り分けた。',
 '損失は0～4枚の分類誤差＋元モデルの確率から離れすぎることを抑える項0.05。役・テンパイ・ロンの補助学習や私有手牌の入力は加えていない。',
 'CNNはAdamW初期学習率0.0001。本体を更新する方式だけ本体学習率0.00001。20周で各初期値の0.1へ滑らかに下げた。重み減衰0.0001、勾配上限は各部分1。',
 '本体の予測が変わると、CNNへ渡す確率と周辺牌の期待枚数も計算し直す。本体265,656パラメータのうち表示予測に関係する217,662を一体学習側で更新。CNNは両方4,613。未使用の教師用生成部分やロン等の出力は更新しない。',
 '採用は調整用の確率予測誤差が最小の時点。追加前の0周目も候補に含め、最終評価では選び直していない。固定側の学習は同じ本体の出力キャッシュで高速化した。保存したモデルは両方式とも公開入力から本体の予測を再計算し、キャッシュ利用時と一致することを確認した。条件の詳細はprotocol.json。','',
 f"最終評価：未使用200対局・{r['positions']:,}局面・{r['opponent_hands']:,}相手手牌。過去の使用記録とのID/XML重複を除外し、重み・選択・評価コードを固定後に最終正解を展開。前回の最終評価200対局は使っていない。",
 '九段・十段期の代表者の対局群で、全参加者の段位を限定したものではない。学習・調整の対局はユーザー指定どおり前回と同じ。',
 '表は3回の評価値平均。確率を混ぜたアンサンブルではない。区間は対局をまとめて引き直す10,000回の95%ブートストラップで、同じ対局内の依存を考慮。3初期値を600対局と数えず、観測した初期値に条件を付ける。','',
 '|方式|平均一致枚数 [95%区間]|一致割合|完全一致率|確率予測誤差・小さいほどよい|',
 '|---|---:|---:|---:|---:|']
 for c in ('initial',*CONFIGS):
  m=models[c];lines.append(f"|{m['name']}|{fmt(m['matches'])}|{fmt(m['match_fraction'])}|{fmt(m['complete_hand_accuracy'])}|{fmt(m['nll'])}|")
 lines+=['','平均一致枚数は、相手1人につき34牌種ごとの予測・実枚数の小さい方を合計し、相手手牌数で平均。一致割合は一致牌数合計／実際の伏せ牌数合計。完全一致は全34牌種の枚数が一致した手牌の割合。赤5は通常5にまとめた。',
 '全方式で伏せ牌枚数と等しい一組を同じ配分方法で出す。同種牌4枚上限・公開残り枚数・3人間の共有制約も共通。完全一致0件の再抽出区間0～0は真の確率0の証明ではない。','',
 '## 一体学習－履歴固定','']
 for key,title in [('primary_difference','全体・主評価'),('riichi_difference','立直中・事前指定した副評価')]:
  m=r[key];lines.append(f"- {title}：{fmt(m)}枚。2比較をまとめた同時95%区間：{m['simultaneous95']}枚。")
 lines.append(f"- 初期値別の全体差：{r['per_seed_differences']}枚。")
 for key,title in [('primary_difference','全体'),('riichi_difference','立直中')]:
  ci=r[key]['simultaneous95'];lines.append(title+'：'+('一体学習による改善を確認。' if ci[0]>0 else '一体学習で悪化。' if ci[1]<0 else '差を確定できなかった。'))
 lines+=['','手牌の一致の結果であり、放銃減少や役・待ち牌の改善を示すものではない。','',
 '|状態|手牌数|履歴固定の一致枚数 [95%区間]|一体学習の一致枚数 [95%区間]|',
 '|---|---:|---:|---:|']
 titles=dict(no_discards='捨て牌なし',early1_5='1～5巡',middle6_10='6～10巡',late11_plus='11巡以降',closed='公開面子なし',open='公開面子あり',riichi='立直中',not_riichi='立直していない')
 for k,title in titles.items():
  a=models['frozen']['strata'][k];b=models['joint']['strata'][k]
  lines.append(f"|{title}|{a['hands']:,}|{fmt(a['matches'])}|{fmt(b['matches'])}|")
 lines+=['','上の巡目群は別の局面群であり、同じ局で必ず順番に精度が上がることの証明ではない。公開面子には暗槓も含む。','',
 '|方式|初期値別の採用追加周回|選択済み初期値|その単一モデルの一致枚数 [95%区間]|',
 '|---|---|---:|---:|']
 for c in CONFIGS:
  m=r['selected_actual_models'][c];epochs=[frozen['fits'][f'{c}_{s}']['best_epoch'] for s in SEEDS]
  lines.append(f"|{NAMES[c]}|{epochs}|{m['seed']}|{fmt(m['matches'])}|")
 lines+=[f"\n調整用データだけで選択した構成：{NAMES[frozen['selected']['config']]}、初期値{frozen['selected']['seed']}。",
 f"\n追加学習のモデル別合計{r['training_seconds_sum']/60:.1f}分。並列処理のため経過時間とは異なる。独立初期値3試行は途中から並列化し、完了周回のチェックポイントから再開した。時間合計は完了周回の経過時間であり、再計算した途中周回の時間は全体の経過時間に含む。今回の作業開始から集計まで{r['elapsed_seconds']/60:.1f}分。過去の本体2000対局・CNN1000対局80周の時間は別。",
 '\n今回は20周までの追加学習。精度の理論限界や全条件での完全収束は保証しない。各初期値の学習曲線、0～4枚の混同行列、予測、対局別採点はmodels/、scores/、results.jsonに保存。',
 '\n開始時の予測再現・確率に依存する特徴の更新・本体への勾配伝達・固定側の重み不変・保存前後の予測一致・枚数制約を確認済み。教師手牌や未来情報は予測入力にせず、旧研究とGUI／engineのソース・重みは変更なし。']
 if (OUT/'resume_after_limit.json').exists():
  resume=read(OUT/'resume_after_limit.json')
  lines+=['\n利用制限後の再開記録はresume_after_limit.json。作業開始からの総経過時間には中断中の時間を含む。学習時間合計は保存できた完了周回の経過時間で、中断後に破棄して再計算した途中周回や中断中の時間は含めていない。']
 report=OUT/'比較結果.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(report)
 with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
  wcsv=csv.writer(f);wcsv.writerow(['model','matches','ci95_low','ci95_high','match_fraction','nll','mae','full_hand_accuracy'])
  for c,m in models.items():wcsv.writerow([c,m['matches']['value'],*m['matches']['ci95'],m['match_fraction']['value'],m['nll']['value'],m['expected_count_mae']['value'],m['complete_hand_accuracy']['value']])
  f.flush();os.fsync(f.fileno())
 done=dict(complete=True,timestamp=time.time(),elapsed_seconds=time.time()-START,trained_models=6,additional_epochs=20,seeds=SEEDS,
  training_games=1000,development_games=200,final_games=200,selected=frozen['selected'],training_seconds_sum=r['training_seconds_sum'],
  report_sha256=sha(report),results_sha256=sha(OUT/'results.json'),protocol_sha256=sha(OUT/'protocol.json'),
  production_unchanged=True,previous_studies_unchanged=True,final_independent=True)
 save(OUT/'completion.json',done);status('complete',**done)
if __name__=='__main__':main()
