from pathlib import Path
import sys,time,os,csv,json
sys.path.insert(0,'tenhou_data/experiments/quick_riichi_anchor100_20261221')
from common_new import OUT,ROOT,OLD,START,read,save,sha,baseline_hashes
RESUME=1797855349.861977
def main():
    r=read(OUT/'training_analysis.json');v=read(OUT/'verification.json');policy=read(OUT/'analysis_policy.json')
    assert not r['go'] and not r['passed'] and v['bootstrap_statistics_reproduce']
    assert not (OUT/'models').exists() and not (OUT/'final_data').exists() and not (OUT/'datasets.json').exists()
    assert baseline_hashes()==v['baseline_hashes_at_resume']
    names={'declaration':'立直宣言牌','pre3_tedashi':'宣言直前3打牌以内の手出し','post3_tsumogiri':'宣言後の直近3回のツモ切り'}
    def pct(m):return f"{100*m['value']:.2f}% [{100*m['ci95'][0]:.2f}, {100*m['ci95'][1]:.2f}]"
    lines=['# 立直前後の捨て方と隣接牌の所持傾向：学習対局のみの分析','',
      '結論：今回の学習100対局では、現行CNNが捉えていない追加の所持傾向を確認できず、事前基準に従い新規モデルの学習・最終比較へは進まなかった。手法が無効・CNNが完全に捉えているという証明ではない。','',
      '## 対象と集計方法','',
      '- 既存の学習100独立対局、最大32局面/対局、計3,200局面だけを使用。開発・最終の対局はこの分析に使用していない。',
      f"- 立直アンカーが見える相手局面は{r['snapshot_opponent_anchors']}件。門前の伏せ牌13枚、三条件すべてに数牌の対象が存在する局面へ限定し、同じ立直を重複させず{r['paired_games']}対局の{r['paired_declarations']}件を対応付けた。",
      '- 一つの立直につき、公開情報の条件を満たす最初の抽出局面だけを採用。同じゲーム・局・相手の後続局面を別事例として数えない。相手の実手牌を見て局面を選んでいない。',
      '- 対象は数牌の同色±1の隣接牌。例えば5萬を捨てた場合の4萬・6萬。1・9では存在する片側だけを対象とし、色境界をまたがず字牌は含めない。',
      '- 各条件内で数牌の捨て牌に隣接する牌を集め、その牌を分析時点の伏せ牌に1枚以上持っている割合を求め、一つの立直内で平均してから全体を集計。これは牌種の所持割合であり、一組の手牌予測の一致率ではない。',
      '- 宣言前の手出しは宣言直前3打牌のうちの手出し。宣言後はその時点までの直近3回のツモ切り。宣言牌そのものは前後に重複させない。',
      '- 現行CNNのP(1枚以上)を同じ局面・同じ対象牌で集計。CNNは既にこの100対局で補正を学習しているため、これは探索的な訓練内分析であり、独立した汎化性能の検証ではない。','',
      '## 所持割合と現行CNNの平均予測','',
      '| 条件 | 対応する立直件数 | 対象となる隣接牌の延べ観測数 | 実際の所持率 [95%区間] | CNNの平均予測 | 実率−予測 |','|---|---:|---:|---:|---:|---:|']
    for key,label in names.items():
        m=r['summaries'][key]
        lines.append(f"| {label} | {m['units']} | {m['neighbor_observations']} | {pct(m['actual_presence'])} | {100*m['cnn_presence']['value']:.2f}% | {100*m['residual']['value']:+.2f}ポイント |")
    lines+=['',
      '単純な観測数の比率ではなく、立直ごとに平均した値。延べ観測は同じ対局・手牌に依存するため、独立標本数として信頼区間を計算していない。',
      '数値上は宣言牌の隣接牌が高いが、次の3比較をまとめた区間では差を確定できない。宣言後に残る手牌を比較した結果で、捨て牌が手牌を変化させたという因果効果でもない。','',
      '## 条件間の差：同じ対局を対応付けた比較','',
      '学習100対局を単位に10,000回再標本化。3比較のBonferroni同時95%区間を使用。同じ対局の複数局面・複数の隣接牌を独立事例とみなさない。','',
      '| 比較 | 実際の所持率差 | 3比較同時95%区間 |','|---|---:|---:|']
    for key,m in r['contrasts'].items():
        a,b=key.split('_minus_');q=m['actual']
        lines.append(f"| {names[a]} − {names[b]} | {100*q['value']:+.2f}ポイント | [{100*q['simultaneous95'][0]:+.2f}, {100*q['simultaneous95'][1]:+.2f}] |")
    lines+=['',
      '宣言牌−宣言前手出しは通常の単独95%区間では差が正だが、3比較を考慮すると0を含む。都合のよい単独比較だけで有効と判定しない。','',
      '## CNNが捉えていない差は残るか','',
      '各条件の「実際の所持率−CNN予測」を求め、その残差の条件間差も同じ対局で対応付けた。','',
      '| 比較 | 残差の差 | 3比較同時95%区間 |','|---|---:|---:|']
    for key,m in r['contrasts'].items():
        a,b=key.split('_minus_');q=m['residual']
        lines.append(f"| {names[a]} − {names[b]} | {100*q['value']:+.2f}ポイント | [{100*q['simultaneous95'][0]:+.2f}, {100*q['simultaneous95'][1]:+.2f}] |")
    lines+=['',
      '追加学習への事前基準：対応事例40件以上かつ20対局以上、CNNの未捕捉差が少なくとも2ポイントあり、3比較同時95%区間で0を除くこと。件数は満たしたが、残差差の区間は全て0を含み、基準を満たす比較は0件。',
      'したがって今回はモデル作成を見送る。区間は広く、2〜3ポイントの小さな追加効果まで否定できたものではない。平均残差だけの検査では、条件の細部にある改善余地を検出できない可能性もある。','',
      '## 未来情報・正解混入の検査','',
      '- 公開済みイベントの接頭辞だけから立直と宣言牌を特定。REACHの宣言と成立の二つのイベントを二回の立直として扱わない。',
      '- 宣言だけ見えて打牌が未観測なら宣言牌は未確定。立直前の局面に将来の宣言牌や「宣言直前」という分類を与えない。',
      '- 履歴の切り詰めで宣言が見えない場合は不明扱い。成立イベントだけを新しい宣言に誤認しない。',
      '- 相手の非公開ツモ牌が入力で0（不明）となっていることを確認。相手の実手牌は今回の所持率の答え合わせだけ。',
      '- 保存したCNN予測・集計対象の選択・対象牌のラベル・確率を読み直し、全152事例とブートストラップの統計値を独立に再計算して一致を確認。','',
      '## 再開時に修正した記録','',
      '元の局番号用メタデータは、変換器が同じ公開イベントを観測者と対象者の組合せ12通りに展開するため、INITを12回数えた番号になっていた。公開XMLイベントを1回ずつ数え直し、実際の局連番へ修正した。',
      '元の番号も一局の中では同じで、局同士を分離する一対一対応は保たれていた。152件の選択・重複除外・所持率・信頼区間・見送り判断は全て不変だったことを検証済み。修正前JSONを保存し、再現コードも修正した。予測・学習をやり直してはいない。','',
      '## 実施範囲と時間','',
      '- 完了：学習対局のみの分析、条件別・CNN残差の対応付き集計、公開入力と重複の検査、記録の修正、追加学習可否の判定、結果報告。',
      '- 未実施：新規モデル学習、開発データによる選択、未使用最終対局の抽出・開封・比較。分析基準未達による意図した見送りで、利用制限で残った未完了学習ではない。',
      '- GUI／engine・現行モデルは変更なし。未使用最終データは今回使用していない。',
      f"- 前回の分析完了記録まで：{r['elapsed_seconds']:.2f}秒（約{r['elapsed_seconds']/60:.2f}分）。今回の再開から本報告生成まで：約{(time.time()-RESUME)/60:.2f}分。",
      '- 利用制限による中断を含む依頼からの実経過は1時間を超えた。前回と再開後の実作業時間は別記し、中断時間を除いた値を連続した1時間以内の完了と表現しない。',
      '',
      '根拠：analysis_policy.json、training_analysis.json、training_analysis_before_round_id_fix.json、training_reference_predictions.npz、verification.json。']
    path=OUT/'分析結果.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with path.open('rb') as stream:os.fsync(stream.fileno())
    with (OUT/'条件別所持率.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream);w.writerow(['条件','立直件数','寄与対局数','隣接牌延べ観測','実際所持率','95%下限','95%上限','CNN平均予測','実率とCNNの差'])
        for key,label in names.items():
            q=r['summaries'][key];w.writerow([label,q['units'],q['games'],q['neighbor_observations'],q['actual_presence']['value'],*q['actual_presence']['ci95'],q['cnn_presence']['value'],q['residual']['value']])
        stream.flush();os.fsync(stream.fileno())
    key=OUT/'結果の要点.txt';key.write_text('学習100対局のみの分析で追加学習基準を満たさず、モデル作成は見送り。\n'+'\n'.join(f"{label}: 実所持率 {100*r['summaries'][name]['actual_presence']['value']:.2f}%, CNN {100*r['summaries'][name]['cnn_presence']['value']:.2f}%" for name,label in names.items())+'\n新規最終対局は未使用。GUI/engine変更なし。\n',encoding='utf-8')
    with key.open('rb') as stream:os.fsync(stream.fileno())
    wall=time.time()-START;resume=time.time()-RESUME
    save(OUT/'completion.json',dict(status='complete_conditional_no_training',completed_timestamp=time.time(),original_start_timestamp=START,resume_start_timestamp=RESUME,prior_analysis_elapsed_seconds=r['elapsed_seconds'],resume_elapsed_seconds=resume,active_elapsed_estimate_seconds=r['elapsed_seconds']+resume,wall_elapsed_seconds=wall,within_one_hour_wall=wall<=3600,within_one_hour_active_estimate=r['elapsed_seconds']+resume<=3600,training_analysis_complete=True,training_gate_passed=False,new_models_trained=0,final_evaluation_performed=False,final_holdout_opened=False,decision='No additional unmodeled effect confirmed in training-only analysis; conditional training intentionally not performed',production_unchanged=True,analysis_sha256=sha(OUT/'training_analysis.json'),report_sha256=sha(path),verification_sha256=sha(OUT/'verification.json'),policy_sha256=sha(OUT/'analysis_policy.json')))
    save(OUT/'status.json',dict(stage='complete_conditional_no_training',timestamp=time.time(),declarations=152,games=72,training_gate=False))
    os.sync();print('COMPLETED',dict(new_models=0,final_opened=False,resume_minutes=resume/60,prior_analysis_minutes=r['elapsed_seconds']/60),flush=True)
if __name__=='__main__':main()
