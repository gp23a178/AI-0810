"""Independent saved-hand checks and Japanese report."""
import csv,os,time
from common_new import *
def main():
    split=read(OUT/'datasets.json');history=read(OUT/'history_evidence.json');proto=read(OUT/'protocol.json');frozen=read(OUT/'models_frozen.json')
    r=read(OUT/'results.json');data=load_public_role('final')
    assert not set(history['excluded_ids'])&{g['game_id'] for g in split['final']}
    assert not set(history['possible_xml_hashes'])&{g['xml_sha256'] for g in split['final']}
    for role in ('train','development'):
        assert not {g['game_id'] for g in split[role]}&{g['game_id'] for g in split['final']}
        assert not {g['xml_sha256'] for g in split[role]}&{g['xml_sha256'] for g in split['final']}
    for mapping in ('sources','dependencies','reference_hashes'):
        for name,h in proto[mapping].items():assert sha(ROOT/name)==h
    assert sha(OLD/'models/history_joint/best.weights.h5')==frozen['weights_sha256']
    assert baseline_hashes()==split['baseline_hashes']
    assert frozen['timestamp']<min(p.stat().st_mtime for p in (OUT/'final_data').glob('*.json'))
    assert np.all(data['events'][:,:,2][(data['events'][:,:,1]==2)&(data['events'][:,:,0]!=0)]==0)
    sums={k:0 for k in r['methods']};exact={k:0 for k in r['methods']};live={k:[] for k in ('beam1','beam4','beam8')};seatmatch={k:np.zeros(3) for k in r['methods']}
    for gi,g in enumerate(split['final']):
        p=OUT/'predictions'/(g['game_id']+'.npz');assert sha(p)==read(p.with_suffix('.json'))['sha256']
        use=data['game']==gi;truth=data['y'][use];sizes=data['extra'][use,:3];available=data['x'][use,-35:-1]
        with np.load(p) as z:
            for k in r['methods']:
                h=z[k+'_hands'];match=np.minimum(h,truth).sum(-1)
                assert np.array_equal(h.sum(-1),sizes) and np.all(h.sum(1)<=available) and np.all(h<=4)
                assert match.sum()==z[k+'_metrics'][0]
                sums[k]+=int(match.sum());exact[k]+=int(np.all(h==truth,axis=-1).sum());seatmatch[k]+=match.sum(0)
            for k in live:
                candidates=z[k+'_candidates'];scores=z[k+'_scores']
                assert np.array_equal(candidates[:,0],z[k+'_hands'])
                assert np.all(scores[:,1:]<=scores[:,:-1])
                live[k].extend(np.isfinite(scores).sum(1).tolist())
    for k in sums:
        assert np.isclose(sums[k]/r['opponent_hands'],r['methods'][k]['matches']['value'])
    audit=dict(historical_final_overlap=0,split_overlap=0,all_saved_matches_reproduce=True,all_candidate_physical_constraints=True,only_top_probability_candidate_displayed=True,model_and_production_hashes_unchanged=True,opponent_hidden_draws_unknown=True,exact_hands=exact,total_matches=sums,relative_seat_matches={k:(v/r['positions']).tolist() for k,v in seatmatch.items()},final_live_beam_counts={k:dict(mean=float(np.mean(v)),minimum=int(np.min(v)),maximum=int(np.max(v))) for k,v in live.items()})
    save(OUT/'verification.json',audit)
    def fmt(m):
        if m['value'] is None:return '対象なし'
        return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    improved=[k for k in ('beam1','beam4','beam8') if r['primary_contrasts'][k+'_minus_allocation']['simultaneous95'][0]>0]
    declined=[k for k in ('beam1','beam4','beam8') if r['primary_contrasts'][k+'_minus_allocation']['simultaneous95'][1]<0]
    verdict=('従来配分からの改善を確認した方式：'+'、'.join(NAMES[k] for k in improved)+'。') if improved else '今回の条件では、候補を残す方法による従来配分からの一致枚数改善は確認できなかった。'
    if declined:verdict+=' 従来配分からの低下を確認：'+'、'.join(NAMES[k] for k in declined)+'。'
    lines=['# 学習済み手牌モデルを固定した選択方法の比較','',verdict,'',
      '| 方式 | 平均一致枚数 [95%区間] | 一致割合 | 全手牌完全一致率 | 完全一致件数 |','|---|---:|---:|---:|---:|']
    for k,m in r['methods'].items():lines.append(f"| {m['name']} | {fmt(m['matches'])} | {100*m['match_fraction']['value']:.3f}% | {100*m['complete_hand_accuracy']['value']:.3f}% | {exact[k]} / {r['opponent_hands']} |")
    lines+=['','## 何を比較したか','',
      '- 学習・重み更新は一切行わず、保存済みの履歴Transformer・手牌生成2,000対局モデルを固定した。',
      '- 従来配分：同モデルの牌ごとの0〜4枚確率に、以前固定した温度補正を適用し、期待一致枚数を最大化する共有残枚数付き配分で一組を選ぶ。',
      '- 候補1・4・8組：既存の自己回帰生成器で、相手1→2→3、牌種1→34の102段階について0〜4枚を決める。各段階で累積対数確率の高いK通りを残す。候補は相手3人をまとめた組で、各相手K組を無条件に組み合わせる方法ではない。',
      '- 最後に確率順1位の一組だけを予測として採点。実手牌に一番似た候補を正解を見ながら選ばない。候補の確率平均や期待一致による再選択、向聴・立直を使った候補フィルターは今回入れない。',
      '- K=1は毎段階で最も確率の高い枚数を一つ選ぶ逐次選択。K=4/8は途中で別の選択肢を残すビーム探索。全候補の厳密な最適探索ではない。',
      '- 全方式で伏せ牌と同じ枚数、同牌種0〜4枚、相手3人の共有残枚数を順守。候補がK未満しかない場合、実在する候補だけを有効として残す。',
      '',
      '**比較の限界：従来配分と候補探索では、同じ固定モデル内でも使用する出力が異なる。前者は牌ごとの周辺確率と期待一致、後者は既存の生成器の同時確率を使う。したがって、この差を探索幅だけの効果とは呼ばない。候補1・4・8間が探索幅を切り分けた比較。**',
      '',
      '従来の強いCNN補正モデル（追加学習100対局、以前の開発だけで選んだseed 2026121302）による配分も、今回の同じ対局で固定参照として採点。生成器にはこの補正層がないため、CNNとの差には補正の有無も含む。','',
      '## 評価条件と分離','',
      f"- 新規最終50対局・{r['positions']:,}局面・{r['opponent_hands']:,}相手手牌。各対局最大32局面、自分が打牌できる場面。過去のIDとXML内容ハッシュを除外し、今回の前2実験の最終対局も流用していない。",
      '- 凍結モデルの過去の学習2,000対局と、今回は学習なしという条件を区別する。既存の開発データは実装検査・速度測定だけに使用。新しい対局で学習・重み選択を行わない。',
      '- 学習済み重みと、候補数・順序・採点規則・主比較・評価件数を固定してから、新規最終の正解を展開。予測には公開情報、自分の手牌と予測済みの枚数だけを使う。',
      '- 相手の実手牌は採点だけに使用。実装検査のteacherという引数には、合成した手牌や自分で生成した予測を入れて計算の一致を確認しており、最終対局の実手牌を予測器に渡していない。',
      '- 対局単位の対応付きブートストラップ10,000回。主比較3件の同時95%区間。局面を独立対局とみなさず、固定済みの1モデルに条件付けた区間。学習乱数全体の不確実性は含まない。',
      '- 平均一致枚数は34牌種についてmin(予測枚数,実枚数)の和を相手手牌数で割った値。一致割合は一致枚数総和/実伏せ牌総和。完全一致は一組の全牌種枚数がすべて一致した場合だけ。',
      '- 前回と最終対局が違うため、前回の絶対値と今回を直接順位付けしない。','',
      '## 従来配分との差：事前の主比較','',
      '| 比較 | 一致枚数差 | 3比較同時95%区間 |','|---|---:|---:|']
    for k,m in r['primary_contrasts'].items():
        a=k.split('_minus_')[0];lines.append(f"| {NAMES[a]} − 従来配分 | {m['value']:+.5f}枚 | [{m['simultaneous95'][0]:+.5f}, {m['simultaneous95'][1]:+.5f}] |")
    lines+=['','## 候補数だけを変えた差','',
      '| 比較 | 一致枚数差 | 3比較同時95%区間 |','|---|---:|---:|']
    for k,m in r['secondary_width_contrasts'].items():
        a,b=k.split('_minus_');lines.append(f"| {NAMES[a]} − {NAMES[b]} | {m['value']:+.5f}枚 | [{m['simultaneous95'][0]:+.5f}, {m['simultaneous95'][1]:+.5f}] |")
    lines+=['','これは幅を変えた補足比較。確率の高い候補が、実際の手牌と最も多く一致する候補になるとは限らない。','',
      '## 計算時間','',
      'CPU・TensorFlow各2スレッド。32局面ずつのバッチ処理時間を局面数で割った値。単独1局面の操作応答時間ではない。共通の履歴読み取り時間は各方式に加え、計算グラフ作成は開発局面で先に済ませて除外。モデル読み込み・牌譜展開は除外するが、全体の60分には含める。CNN参照は補正入力特徴の事前作成時間を除く。','',
      '| 方式 | バッチ処理の平均 秒/局面 [95%区間] |','|---|---:|']
    for k,m in r['methods'].items():lines.append(f"| {m['name']} | {fmt(m['batch_seconds_per_position'])} |")
    lines+=['','## 巡目別・副露別：平均一致枚数','',
      '| 条件 | 相手手牌数 | 従来配分 | 候補1 | 候補4 | 候補8 |','|---|---:|---:|---:|---:|---:|']
    groups=dict(no_discards='捨て牌0枚',early1_5='打牌1〜5枚',middle6_10='6〜10枚',late11_plus='11枚以降',closed='副露なし',open='副露あり',riichi='立直済み',not_riichi='立直なし')
    for group,name in groups.items():
        ms=[r['methods'][k]['strata'][group] for k in NAMES]
        vals=' | '.join('対象なし' if m['matches']['value'] is None else f"{m['matches']['value']:.5f}" for m in ms)
        lines.append(f"| {name} | {ms[0]['hands']:,} | {vals} |")
    lines+=['','別集団の集計であり、同一の相手について時間とともに必ず収束するという証拠ではない。副露後は伏せ牌数も減る。','',
      '## 実際の枚数0〜4別：表示の枚数も正しかった割合','',
      '| 実枚数 | 対象牌種セル数 | 従来配分 | 候補1 | 候補4 | 候補8 |','|---|---:|---:|---:|---:|---:|']
    for c in range(5):
        ms=[r['methods'][k]['counts'][str(c)] for k in NAMES];vals=' | '.join('対象なし' if m['exact_recall']['value'] is None else f"{100*m['exact_recall']['value']:.3f}%" for m in ms)
        lines.append(f"| {c}枚 | {ms[0]['true_cells']:,} | {vals} |")
    lines+=['','0枚の多さで全体正答率を水増しせず、一致枚数を主指標とする。希少例や完全一致の観測が0件の場合、ブートストラップ区間[0,0]は未知の対局で真の率が厳密に0だという証明ではない。','',
      '## 結論と保存','',verdict,
      '今回の結果で手法を選ぶ場合、次回の最終確認には別対局を使う。放銃減少や危険牌の精度は今回評価しておらず主張しない。',
      f"学習時間0秒。データ準備・実装・検査・比較・報告まで {(time.time()-START)/60:.2f}分。",
      'GUI／engineと現行モデルは変更なし。候補・得点・表示手牌・対局ごとの集計・モデルハッシュ・検査記録を保存。']
    report=OUT/'比較結果.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(report)
    short=OUT/'結果の要点.txt';short.write_text(verdict+'\n'+'\n'.join(m['name']+': '+fmt(m['matches']) for m in r['methods'].values())+'\n',encoding='utf-8');fsync(short)
    with (OUT/'比較一覧.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out);w.writerow(['方式','平均一致枚数','95%下限','95%上限','一致割合','完全一致率','完全一致件数','平均秒/局面'])
        for k,m in r['methods'].items():w.writerow([m['name'],m['matches']['value'],*m['matches']['ci95'],m['match_fraction']['value'],m['complete_hand_accuracy']['value'],exact[k],m['batch_seconds_per_position']['value']])
        out.flush();os.fsync(out.fileno())
    elapsed=time.time()-START;assert elapsed<3600
    save(OUT/'completion.json',dict(status='complete',start_timestamp=START,completed_timestamp=time.time(),elapsed_seconds=elapsed,within_one_hour=True,no_training=True,final_games=50,positions=r['positions'],verdict=verdict,production_unchanged=True,results_sha256=sha(OUT/'results.json'),report_sha256=sha(report),verification_sha256=sha(OUT/'verification.json'),protocol_sha256=sha(OUT/'protocol.json')))
    status('complete',minutes=elapsed/60);print(verdict)
if __name__=='__main__':main()
