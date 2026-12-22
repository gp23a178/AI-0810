from study import *
import csv
ds=read(OUT/'datasets.json');f=read(OUT/'models_frozen.json');pr=read(OUT/'protocol.json')
assert baseline_hashes()==pr['baseline_hashes']
for k,h in f['sources'].items():assert sha(OUT/k)==h,k
for k,h in f['weights'].items():assert sha(OUT/k)==h,k
for role,files in pr['raw_data_hashes'].items():
 for k,h in files.items():assert sha(PREV/'cache'/role/(k+'.npy'))==h
hist=read(OUT/'history_evidence.json')
assert not {g['game_id'] for g in ds['final']}&set(hist['excluded_ids'])
assert not {g['xml_sha256'] for g in ds['final']}&set(hist['possible_xml_hashes'])
for role in ('train','development'):
 assert not {g['game_id'] for g in ds[role]}&{g['game_id'] for g in ds['final']}
 assert not {g['xml_sha256'] for g in ds[role]}&{g['xml_sha256'] for g in ds['final']}
rows={};strata={};cm={}
for c in CONFIGS:
 for s in SEEDS:
  key=f'{c}_{s}';p=OUT/'scores'/(key+'.npz');assert sha(p)==read(p.with_suffix('.json'))['sha256']
  with np.load(p) as z:rows[key]=z['game_metrics'];strata[key]=z['stratum_metrics'];cm[key]=z['confusion']
w=np.random.default_rng(SEED+100).multinomial(200,[1/200]*200,size=10000).astype(float)
def metric(a,b,family=None):
 if b.sum()==0:return dict(value=None,ci95=[None,None])
 den=w@b;use=den>0;boot=(w@a)[use]/den[use]
 out=dict(value=float(a.sum()/b.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist())
 if family:out['simultaneous95']=np.percentile(boot,[100*.025/family,100*(1-.025/family)]).tolist()
 return out
names=legacy().STRATA
def summary(v,t):
 out=dict(matches=metric(v[:,0],v[:,1]),nll=metric(v[:,2],v[:,3]),mae=metric(v[:,4],v[:,3]),match_fraction=metric(v[:,0],v[:,5]),complete_hand_accuracy=metric(v[:,6],v[:,1]),size_violations=int(v[:,7].sum()),strata={})
 for i,n in enumerate(names):
  a=t[:,i];out['strata'][n]=dict(hands=int(round(a[:,1].sum())),matches=metric(a[:,0],a[:,1]),match_fraction=metric(a[:,0],a[:,2]))
 return out
v={c:np.mean([rows[f'{c}_{s}'] for s in SEEDS],0) for c in CONFIGS}
t={c:np.mean([strata[f'{c}_{s}'] for s in SEEDS],0) for c in CONFIGS}
r=dict(training_games=1000,training_positions=pr['train_positions'],development_games=200,final_games=200,
 positions=read(OUT/'final_prepared.json')['positions'],pretrained_games=0,models={},selected_actual={},fits=f['fits'],
 primary_difference=metric(v['river'][:,0]-v['plain'][:,0],v['plain'][:,1],2),
 riichi_difference=metric(t['river'][:,names.index('riichi'),0]-t['plain'][:,names.index('riichi'),0],t['plain'][:,names.index('riichi'),1],2),
 per_seed_differences=[float((rows[f'river_{s}'][:,0]-rows[f'plain_{s}'][:,0]).sum()/rows[f'plain_{s}'][:,1].sum()) for s in SEEDS],
 selected=f['selected'],uncertainty='paired whole-game10000 bootstrap, conditional on3 seeds, not ensemble',
 production_unchanged=True,elapsed_seconds=time.time()-START,training_seconds_sum=sum(x['training_seconds'] for x in f['fits'].values()))
r['opponent_hands']=r['positions']*3
for c in CONFIGS:
 m=summary(v[c],t[c]);m['per_seed_matches']=[float(rows[f'{c}_{s}'][:,0].sum()/rows[f'{c}_{s}'][:,1].sum()) for s in SEEDS];m['confusion']=np.mean([cm[f'{c}_{s}'].sum(0) for s in SEEDS],0).tolist();r['models'][c]=m
 s=f['selected_seeds'][c];r['selected_actual'][c]=dict(seed=s,**summary(rows[f'{c}_{s}'],strata[f'{c}_{s}']))
save(OUT/'results.json',r)
def fmt(m):return '-' if m['value'] is None else f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
lines=['# 事前学習なし：標準NNと周辺河特徴NNの同条件比較','',
 '標準は通常の全結合NN。自分の手牌・各席の河・副露・立直等390項目と、伏せ牌枚数・残り山・場風・親・本場・供託・点数等の公開20項目を数値列として学習。',
 '研究側だけ、予測対象と同色の±1・±2の河枚数4項目を追加する。字牌・色の境界には周辺関係を作らない。基本入力には両方とも河の全牌種の枚数があり、追加の観測情報ではなく対応付けの設計を比べる。',
 '両方とも事前学習0対局、乱数初期化。過去の履歴モデル・CNN・学習済み確率・確率補正は使わない。旧研究から使うのは生の公開局面と正解ラベルのみ。',
 '全結合256→256→510、GELU・dropout0.1。周辺用4→16→5はbiasなし。標準側は追加入力を常に0とし、その出力は厳密に0なので通常の全結合NNと同じ。両者の名目の全構造・初期重みは共通302,222パラメータ。標準側の予測に寄与するのは通常MLPの302,078、研究側は周辺ルート144個を加えた302,222。自由度が完全に同じという主張ではなく、追加特徴ルートの有無を比べる。',
 '同じ学習1000対局・調整200対局、初期値3回、120周、batch128、AdamW初期0.001→cosine最終0.00005、weight_decay0.0001、勾配上限1。損失は0～4枚の分類誤差だけ。KL・テンパイ・役・ロンなどの補助学習はない。',
 '正規化は学習局面だけで計算。調整用NLL最小の重みを採用し、構成は3初期値平均開発NLL、単一モデルは同構成の最小開発NLLで選んだ。最終評価の正解を開く前に重み・選択・コードを固定。',
 '相手の実手牌は教師と採点のみ。両方の公開物理マスク・出力配分は共通。予測枚数は公開された伏せ牌枚数と厳密一致、同種4枚上限・公開残り枚数・3人共有制約を守る。赤5は通常5に含めた34種。','',
 f"学習{r['training_positions']:,}局面。過去の使用ID/XML重複を除く未使用200対局・{r['positions']:,}局面・{r['opponent_hands']:,}手牌で最終評価。",
 '数値は3回の評価値平均。確率を混ぜたアンサンブルではない。95%区間は対局をまとめて引き直す10000回bootstrapで対局内の依存を考慮し、観測3初期値に条件を付ける。','',
 '|モデル|平均一致枚数 [95%区間]|一致割合|確率予測誤差|全手牌完全一致率|',
 '|---|---:|---:|---:|---:|']
for c in CONFIGS:
 m=r['models'][c];lines.append(f"|{NAMES[c]}|{fmt(m['matches'])}|{fmt(m['match_fraction'])}|{fmt(m['nll'])}|{fmt(m['complete_hand_accuracy'])}|")
lines+=['','平均一致枚数は、34牌種ごとの予測・実枚数の小さい方を合計し、相手手牌数で平均。一致割合は一致枚数合計／実際の伏せ牌数合計で、全手牌完全一致の確率とは異なる。',
 '完全一致0件のbootstrap区間0～0は真の確率0の証明ではない。','']
for key,title in [('primary_difference','全体・主評価'),('riichi_difference','立直中・事前指定した副評価')]:
 m=r[key];lines.append(f"{title}の研究－標準差：{fmt(m)}枚。2比較を考慮した同時95%区間：{m['simultaneous95']}。")
ci=r['primary_difference']['simultaneous95']
lines+=['',('全体で研究側の改善を確認。' if ci[0]>0 else '全体で研究側の悪化を確認。' if ci[1]<0 else '全体で差を確定できなかった。'),f"初期値別の差：{r['per_seed_differences']}。",'',
 '|状態|手牌数|標準一致枚数|研究一致枚数|','|---|---:|---:|---:|']
for n in names:
 a=r['models']['plain']['strata'][n];b=r['models']['river']['strata'][n];lines.append(f"|{n}|{a['hands']}|{fmt(a['matches'])}|{fmt(b['matches'])}|")
lines+=['','巡目群は異なる局面群であり同じ局で必ず精度が上がる証明ではない。公開面子には暗槓も含む。',
 'この対照は今回の研究特徴を持たない通常NNであり、以前の工夫入り標準CNNとは別。過去の別評価セットの6枚前後の値と直接順位付けしない。',
 'これは本実験における入力設計の効果の検証であり、先行研究にない新規性や放銃減少までを示すものではない。',
 f"\nモデル別学習時間合計{r['training_seconds_sum']/60:.1f}分、作業開始から集計まで{r['elapsed_seconds']/60:.1f}分。並列なので両時間は異なる。",
 '\n各初期値の曲線・採用周回・混同行列はresults.jsonとmodels/。モデル・予測・対局別採点を保存済み。GUI／engine・現行モデルは変更なし。']
p=OUT/'比較結果.md';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)
with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as out:
 writer=csv.writer(out);writer.writerow(['model','matches','ci_low','ci_high','match_fraction','nll','complete_hand_accuracy'])
 for c,m in r['models'].items():writer.writerow([c,m['matches']['value'],*m['matches']['ci95'],m['match_fraction']['value'],m['nll']['value'],m['complete_hand_accuracy']['value']])
 out.flush();os.fsync(out.fileno())
done=dict(complete=True,timestamp=time.time(),elapsed_seconds=time.time()-START,trained_models=6,pretrained_games=0,training_games=1000,final_games=200,report_sha256=sha(p),results_sha256=sha(OUT/'results.json'),production_unchanged=True)
save(OUT/'completion.json',done);status('complete',**done)
