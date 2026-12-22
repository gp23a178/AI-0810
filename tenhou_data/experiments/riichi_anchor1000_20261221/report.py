from study_common import *
from collections import Counter
import csv,io
def main():
 frozen=read(OUT/'models_frozen.json');protocol=read(OUT/'protocol.json');split=read(OUT/'datasets.json')
 assert baseline_hashes()==protocol['baseline_hashes']==split['baseline_hashes'],'Production modified'
 for path,h in protocol['frozen_previous_sources_and_weights'].items():
  p=Path(path);p=p if p.is_absolute() else ROOT/p
  assert sha(p)==h,('Historical source or weights modified',str(p))
 for name,h in frozen['sources'].items():assert sha(OUT/name)==h,('Frozen source modified',name)
 for path,h in frozen['exports'].items():assert sha(OUT/path)==h,path
 for role in ('train','development','final'):
  prepared=read(OUT/f'{role}_prepared.json')
  for key,info in prepared['files'].items():assert sha(OUT/'cache'/role/(key+'.npy'))==info['sha256'],('Cached data changed',role,key)
 chosen_games=sum([split[r] for r in ('train','development','final')],[])
 assert len({g['game_id'] for g in chosen_games})==len({g['xml_sha256'] for g in chosen_games})==1400
 history=read(OUT/'history_evidence.json')
 assert not {g['game_id'] for g in chosen_games}&set(history['excluded_ids'])
 assert not {g['xml_sha256'] for g in chosen_games}&set(history['possible_xml_hashes'])
 rows={};strata={};known={};scoremeta={};conf={}
 keys=[f'{c}_{s}' for c in CONFIGS for s in SEEDS]+['reference_oldcnn','base']
 for key in keys:
  path=OUT/'scores'/(key+'.npz');info=read(path.with_suffix('.json'));assert info['sha256']==sha(path)
  with np.load(path) as z:
   rows[key]=z['game_metrics'];strata[key]=z['stratum_metrics'];known[key]=z['known_anchor_metrics'];conf[key]=z['confusion']
  scoremeta[key]=info
 ng=len(split['final']);weights=np.random.default_rng(SEED+100).multinomial(ng,[1/ng]*ng,size=10000).astype(float)
 def ratio(a,b):
  a=np.asarray(a,float);b=np.asarray(b,float)
  if b.sum()==0:return dict(value=None,ci95=[None,None])
  den=weights@b;valid=den>0;boot=(weights@a)[valid]/den[valid]
  return dict(value=float(a.sum()/b.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist())
 def summary(v,ss,k):
  m=dict(matches=ratio(v[:,0],v[:,1]),nll=ratio(v[:,2],v[:,3]),mae=ratio(v[:,4],v[:,3]),
   match_fraction=ratio(v[:,0],v[:,5]),complete_hand_accuracy=ratio(v[:,6],v[:,1]),
   hands=int(round(v[:,1].sum())),true_tiles=int(round(v[:,5].sum())),size_violations=int(v[:,7].sum()),strata={})
  names=legacy().STRATA
  for i,name in enumerate(names):
   a=ss[:,i];m['strata'][name]=dict(hands=int(round(a[:,1].sum())),matches=ratio(a[:,0],a[:,1]),
    match_fraction=ratio(a[:,0],a[:,2]),complete_hand_accuracy=ratio(a[:,3],a[:,1]))
  m['strata']['known_anchor']=dict(hands=int(round(k[:,1].sum())),matches=ratio(k[:,0],k[:,1]),
   match_fraction=ratio(k[:,0],k[:,2]),complete_hand_accuracy=ratio(k[:,3],k[:,1]))
  return m
 result=dict(start_timestamp=START,elapsed_seconds=time.time()-START,test_games=ng,
  positions=scoremeta['base']['positions'],opponent_hands=scoremeta['base']['opponent_hands'],additional_training_games=1000,
  development_games=200,frozen_body_games=2000,seeds=list(SEEDS),models={},references={},selected_actual_models={},score_timings=scoremeta,
  uncertainty='paired whole-game bootstrap, 10000 repetitions conditional on the 3 fitted seeds; seeds are not additional games',
  evaluation_unit='up to32 observer decision states/game, three opponent hands/state; public concealed count can be below13',
  fits=frozen['fits'],selection=frozen['selected'],dataset_roles={})
 values={};subs={};ks={}
 for c in CONFIGS:
  values[c]=np.mean([rows[f'{c}_{s}'] for s in SEEDS],0)
  subs[c]=np.mean([strata[f'{c}_{s}'] for s in SEEDS],0);ks[c]=np.mean([known[f'{c}_{s}'] for s in SEEDS],0)
  m=summary(values[c],subs[c],ks[c]);m['name']=NAMES[c];m['parameters']=4613
  m['per_seed_matches']=[float(rows[f'{c}_{s}'][:,0].sum()/rows[f'{c}_{s}'][:,1].sum()) for s in SEEDS]
  m['best_epochs']=[frozen['fits'][f'{c}_{s}']['best_epoch'] for s in SEEDS]
  m['executed_epochs']=[frozen['fits'][f'{c}_{s}']['epochs'] for s in SEEDS];result['models'][c]=m
  s=frozen['selected_per_config'][c];key=f'{c}_{s}'
  result['selected_actual_models'][c]=dict(seed=s,**summary(rows[key],strata[key],known[key]))
 for key in ('reference_oldcnn','base'):
  result['references'][key]=summary(rows[key],strata[key],known[key]);values[key]=rows[key]
 def diff(a,b,den,family=1):
  bootden=weights@den;use=bootden>0;boot=(weights@(a-b))[use]/bootden[use]
  return dict(value=float((a-b).sum()/den.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
   simultaneous95=np.percentile(boot,[100*.025/family,100*(1-.025/family)]).tolist())
 ri=legacy().STRATA.index('riichi')
 result['primary_overall_difference']=diff(values['anchor'][:,0],values['control'][:,0],values['control'][:,1],2)
 result['secondary_riichi_difference']=diff(subs['anchor'][:,ri,0],subs['control'][:,ri,0],subs['control'][:,ri,1],2)
 result['known_anchor_difference']=diff(ks['anchor'][:,0],ks['control'][:,0],ks['control'][:,1])
 result['per_seed_differences']=[float((rows[f'anchor_{s}'][:,0]-rows[f'control_{s}'][:,0]).sum()/rows[f'control_{s}'][:,1].sum()) for s in SEEDS]
 result['vs_old_reference']={c:diff(values[c][:,0],values['reference_oldcnn'][:,0],values[c][:,1],2) for c in CONFIGS}
 for role in ('train','development','final'):
  result['dataset_roles'][role]=dict(games=len(split[role]),positions=read(OUT/f'{role}_index.json')['positions'],known_anchor_hands=int(np.load(OUT/'cache'/role/'known.npy',mmap_mode='r').sum()),
   rank_codes=dict(Counter(str(g['starting_rank_code']) for g in split[role])),
   representatives=dict(Counter(g['source_player'] for g in split[role])))
 for c in CONFIGS:
  cm=np.mean([conf[f'{c}_{s}'] for s in SEEDS],0)
  result['models'][c]['integer_count_confusion_actual_by_prediction']=cm.tolist()
  result['models'][c]['exact_count_rate_by_actual_count']=[float(cm[i,i]/cm[i].sum()) if cm[i].sum()>0 else None for i in range(5)]
 result['training_seconds_sum']=sum(f['training_seconds'] for f in frozen['fits'].values())
 result['production_unchanged']=True;result['previous_studies_unchanged']=True
 save(OUT/'results.json',result)
 def fmt(m,d=4):
  if m['value'] is None:return '対象なし'
  return f"{m['value']:.{d}f} [{m['ci95'][0]:.{d}f}, {m['ci95'][1]:.{d}f}]"
 lines=['# 立直前後の区別を追加する手牌予測・1,000対局比較','',
 '今回は1時間制限を外し、標準CNNと、立直宣言牌・宣言前の手出し・宣言後のツモ切りを区別する単一CNNを比較した。GUI／engineと現行モデルは変更していない。','',
 '## 同じ条件で比べたもの','',
 '- 共通の履歴Transformerは過去2,000対局で学習した重みを固定。確率補正も既存の別100対局で固定済み。今回は上に載せるCNN部分だけを学習した。ゼロから3,000対局をまとめて学習した実験ではない。',
 '- 過去の使用記録の対局IDとXML内容の重複を除き、新しく1,000学習／200調整／200最終評価に分割。代表者が九段・十段期の対局であり、全参加者が九段・十段という意味ではない。',
 '- 牌は34種類として数え、赤5も同じ5の枚数に含める。\n- 各対局から最大32の自分の打牌判断局面を固定抽出。両方式で対局・局面・順序・教師・配分・学習条件は共通。',
 '- 初期値を変えて各3回、計6モデル。表の3回平均は評価値の平均であり、3モデルの予測を混ぜた方式ではない。',
 '- AdamW、初期学習率0.0005、重み減衰0.0001、128局面／バッチ、0～4枚の5分類誤差＋共通土台からの過度な変化を抑える項0.05、勾配上限1。',
 '- 最低25周・最大80周。調整用の確率予測誤差で最良の重みを保存し、改善停滞時に学習率を半減、12周停滞後（最低25周以降）に停止。両方式に同じ規則を適用。',
 '- 今回追加学習するCNN部分の名目の構造とパラメータ数4,613は共通。固定した履歴モデル本体の重みは別。標準側は追加15入力を無効化。実際に使う特徴の数は標準136、新方式151で、この差が検証対象。',
 '- 標準モデルも従来から捨て牌の順序・手出し／ツモ切りなどを入力している。新方式で初めて履歴を与えたわけではない。','',
 '## 今回加えた区別','',
 '立直の宣言牌、宣言前3巡以内に手から捨てた牌、宣言後に見えた直近3枚のツモ切りを別の欄で伝える。各牌そのものと同色の上下2つまでを対応付ける。字牌は同種のみ。4枚を1とした回数で表す。',
 '宣言牌をまだ観測していない局面は追加欄を0にする。未来の宣言や非公開の相手ツモ牌は使わない。256イベントの履歴から宣言が消えた場合も、宣言の位置を推測して補わない。相手の実手牌は教師と採点専用。','',
 '## 最終評価','',
 f"未使用{ng}対局・{result['positions']:,}局面・{result['opponent_hands']:,}相手手牌。モデル・選択規則・評価コードを固定後に最終正解を展開。",
 '区間は対局をまとめて引き直す10,000回の比較から求めた95%信頼区間。同じ対局内の局面を独立データとして数えず、3回の学習を600対局とも数えない。観測した3初期値に条件を付けた区間で、全ての学習のばらつきを尽くしたものではない。今回の学習上限は80周であり、予測精度の限界や完全な収束を保証する比較ではない。完全一致0件の集計では区間が0～0でも、真の完全一致確率が0という証明にはならない。','',
 '|方式|平均一致枚数 [95%区間]|一致した枚数の割合|全手牌完全一致率|確率予測誤差・小さいほどよい|',
 '|---|---:|---:|---:|---:|']
 for c,m in result['models'].items():lines.append(f"|{NAMES[c]}・3回平均|{fmt(m['matches'])}|{fmt(m['match_fraction'])}|{fmt(m['complete_hand_accuracy'])}|{fmt(m['nll'])}|")
 for key,title in [('reference_oldcnn','従来の固定CNN・追加学習100対局'),('base','共通の履歴モデル・CNN追加なし')]:
  m=result['references'][key];lines.append(f"|参考：{title}|{fmt(m['matches'])}|{fmt(m['match_fraction'])}|{fmt(m['complete_hand_accuracy'])}|{fmt(m['nll'])}|")
 lines+=['','参考モデルも今回と同じ最終局面で採点した。ただし学習対局数・学習履歴・対局の顔ぶれが異なるため、従来100対局版との差を対局数増だけの効果とは断定できない。立直前後を区別した効果は、新しく同条件で作った標準1,000対局版との差で判断する。','',
 '平均一致枚数＝相手1人について34牌種それぞれの「予測枚数と実枚数の小さい方」を足し、相手手牌数で平均。一致割合＝一致枚数の合計／実際の伏せ牌枚数の合計。完全一致率＝予測の全牌種の枚数が全て一致した手牌の割合。',
 '確率予測誤差は正解の枚数クラスに付けた確率の負の対数の平均。0～4枚の分布を評価する指標で、画面に並べた一組の一致枚数とは別。予測分布の平均枚数と実枚数の平均絶対誤差もresults.jsonに記録。',
 'すべて同じ配分で、相手の公開された伏せ牌枚数と等しい一組を出力。同種4枚上限、公開情報からの残り枚数、3人間の共有制約を守った。','',
 '## 新方式－標準方式の差','']
 for k,title in [('primary_overall_difference','全体（主評価）'),('secondary_riichi_difference','立直中の相手（事前に指定した副評価）')]:
  m=result[k];lines.append(f"- {title}：{fmt(m)}枚。2比較をまとめて判断する同時95%区間：[{m['simultaneous95'][0]:.4f}, {m['simultaneous95'][1]:.4f}]枚。")
 lines.append(f"- 初期値ごとの全体差：{result['per_seed_differences']}枚。")
 lines.append(f"- 宣言牌を履歴内で確認できた相手に限定した探索集計：{fmt(result['known_anchor_difference'])}枚。")
 overall=result['primary_overall_difference']['simultaneous95'];riichi=result['secondary_riichi_difference']['simultaneous95']
 verdict='全体の一致枚数について改善を確認した。' if overall[0]>0 else ('全体の一致枚数が悪化した。' if overall[1]<0 else '全体の一致枚数は、今回のデータでは改善・悪化を確定できなかった。')
 verdict2='立直中の相手では改善を確認した。' if riichi[0]>0 else ('立直中の相手では悪化を確認した。' if riichi[1]<0 else '立直中の相手に限っても差を確定できなかった。')
 lines+=['',verdict+verdict2,
 'この評価は手牌の一致に関する結果であり、放銃減少・待ち牌の的中・役の推定の改善を示すものではない。','',
 '## 巡目・状態ごとの参考集計','',
 '|状態|相手手牌数|標準の一致枚数 [95%区間]|新方式の一致枚数 [95%区間]|',
 '|---|---:|---:|---:|']
 titles=dict(no_discards='捨て牌なし',early1_5='1～5巡',middle6_10='6～10巡',late11_plus='11巡以降',closed='公開面子なし',open='公開面子あり',riichi='立直中',not_riichi='立直していない',known_anchor='宣言牌を履歴内で確認')
 for k,title in titles.items():
  a=result['models']['control']['strata'][k];b=result['models']['anchor']['strata'][k]
  lines.append(f"|{title}|{a['hands']:,}|{fmt(a['matches'])}|{fmt(b['matches'])}|")
 lines+=['','巡目群は公開された相手の捨て牌番号で分けた別局面群。同じ局を追って必ず精度が上昇することを証明する表ではない。「公開面子あり」には暗槓も含む。','',
 '## 保存する単一モデルと学習量','',
 '|方式|調整用データで選んだ初期値|その1モデルの一致枚数 [95%区間]|3回の採用学習周回|実行した周回|',
 '|---|---:|---:|---|---|']
 for c in CONFIGS:
  m=result['selected_actual_models'][c];avg=result['models'][c]
  lines.append(f"|{NAMES[c]}|{m['seed']}|{fmt(m['matches'])}|{avg['best_epochs']}|{avg['executed_epochs']}|")
 lines+=[f"\n調整用データだけで事前に選んだ構成：{NAMES[frozen['selected']['config']]}、初期値{frozen['selected']['seed']}。最終結果を見てモデルや初期値を選び直していない。",
  f"\n6モデルの学習時間の合計：{result['training_seconds_sum']/60:.1f}分（2方式を並列実行したため、経過時間とは異なる）。作業開始から集計まで：{result['elapsed_seconds']/60:.1f}分。コード準備・牌譜準備・採点を含む。",
  '\n学習／調整／最終評価の件数・代表者別内訳・段位コード内訳、各初期値の学習曲線、予測枚数別の混同行列、予測の保存ファイルはresults.jsonと各フォルダに残した。',
  '\n入力への正解混入、非公開ツモ牌、未来の立直、枚数制約、SavedModel書き出し前後の一致、旧プログラムと旧重みの不変性を確認済み。']
 report=OUT/'比較結果.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(report)
 with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['model','scope','matches','ci95_low','ci95_high','match_fraction','nll','expected_count_mae','full_hand_accuracy'])
  for c,m in list(result['models'].items())+list(result['references'].items()):
   w.writerow([c,'three_seed_score_mean' if c in CONFIGS else 'fixed_single',m['matches']['value'],*m['matches']['ci95'],m['match_fraction']['value'],m['nll']['value'],m['mae']['value'],m['complete_hand_accuracy']['value']])
  f.flush();os.fsync(f.fileno())
 done=dict(complete=True,timestamp=time.time(),task_elapsed_seconds=time.time()-START,trained_models=6,
  training_seconds_sum=result['training_seconds_sum'],seeds=SEEDS,training_games=1000,development_games=200,final_games=200,
  selected=frozen['selected'],report_sha256=sha(report),results_sha256=sha(OUT/'results.json'),
  production_unchanged=True,previous_studies_unchanged=True,final_independent=True,
  metrics='three seed score mean and development-selected single models; not ensemble',
  protocol_sha256=sha(OUT/'protocol.json'))
 save(OUT/'completion.json',done);status('complete',**done)
if __name__=='__main__':main()
