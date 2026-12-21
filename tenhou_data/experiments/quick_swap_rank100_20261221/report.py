"""Permanent concise Japanese report, including failed hypotheses."""
import csv,os,time
from common_new import *
def main():
    r=read(OUT/'results.json');checks=read(OUT/'pair_checks.json');frozen=read(OUT/'models_frozen.json');read(OUT/'final_verification.json')
    def fmt(m):
        if m['value'] is None:return '対象なし'
        return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    improved=[c for c in ('weak','medium') if r['primary_contrasts'][c+'_minus_control']['simultaneous95'][0]>0]
    declined=[c for c in ('weak','medium') if r['primary_contrasts'][c+'_minus_control']['simultaneous95'][1]<0]
    verdict=('一致枚数の改善を確認した構成：'+'、'.join(NAMES[c] for c in improved)+'。') if improved else '今回の条件では、取り違えを追加で教える学習による一致枚数の改善は確認できなかった。'
    if declined:verdict+=' 対照より低下を確認：'+'、'.join(NAMES[c] for c in declined)+'。'
    lines=['# 配分時の取り違えを教える学習：3構成比較','',verdict,'',
      '| 構成 | 追加する比較学習の重み | 平均一致枚数 [95%区間] | 一致割合 | 完全一致率 |','|---|---:|---:|---:|---:|']
    for c,m in r['models'].items():lines.append(f"| {NAMES[c]} | {r['fits'][c+'_'+str(SEEDS[0])]['rank_coefficient']} | {fmt(m['matches'])} | {100*m['match_fraction']['value']:.3f}% | {100*m['complete_hand_accuracy']['value']:.3f}% |")
    lines+=['','## 事前に決めた主比較','',
      '対局単位の対応付きブートストラップ10,000回。2比較をまとめた95%区間（Bonferroni補正）。同じ対局内の局面を独立対局と数えず、3seedも別対局数に足さない。区間は実行した3seedに条件付けたもので、未知の学習乱数全体の不確実性ではない。','',
      '| 比較 | 一致枚数差 | 2比較同時95%区間 |','|---|---:|---:|']
    for c in ('weak','medium'):
        m=r['primary_contrasts'][c+'_minus_control'];lines.append(f"| {NAMES[c]} − 通常学習 | {m['value']:+.5f}枚 | [{m['simultaneous95'][0]:+.5f}, {m['simultaneous95'][1]:+.5f}] |")
    lines+=['','## 実装した学習','',
      '予測に入った不要牌を取り除いて、取り逃した牌を加えた方が実手牌と多く一致する場合に、その候補の選択得点を高くする学習を追加した。相手の正解手牌は教師と採点だけに使用する。',
      '',
      f"- 元の学習100対局・3,200局面だけから交換候補を生成。固定した従来CNN（seed2026121302）の配分を起点に、全{checks['positions_with_pairs']:,}局面で最大16組、計{checks['total_pairs']:,}組を固定。開発・最終対局から候補を作っていない。",
      f"- 同一相手内の1枚交換 {checks['within_seat_pairs']:,}組、相手2人間の牌交換 {checks['cross_seat_pairs']:,}組。伏せ牌枚数・0〜4枚・3人の共有残枚数を全候補で検査し、教師で一致枚数が1枚増す{checks['teacher_gains']['1']:,}組、2枚増す{checks['teacher_gains']['2']:,}組だけを採用。",
      '- 適格候補が16超なら固定乱数で一様抽出。学習局面の頻度を変えず、一局面内の比較損失を平均する。候補の多い局面だけの重みを増やさない。',
      '- 候補得点は現在の配分と同じ、含めたk枚目のP(実枚数>=k)の合計。改善候補と元候補の得点差についてsoftplus(-差/0.1)を追加。通常の5クラス枚数学習の重み1、基礎確率からのKL0.05は維持する。',
      '- 追加係数0、0.02、0.05を最終評価前に固定。改善候補を使う勾配の向き、候補がない場合の追加損失0、直接計算した候補得点差との一致を検査。',
      '- 学習時だけ交換候補を使用。推論時は現行と同じ一回の確率予測と期待一致配分を使い、正解を見て交換したり、表示候補を増やしたりしない。',
      '- 教師を入力作成処理で入れ替えても特徴が変わらないこと、相手の非公開ツモ牌が履歴入力に含まれないことを確認。','',
      '## 公平性・データ分離','',
      '- 共通の履歴2,000対局モデルは固定。候補生成用の従来CNNも固定し、その過去の補正学習100対局は今回と同じ対局。今回の独立対局数が増えたとは数えない。',
      '- 新しい3構成は既存CNNと同じ構造・seed別初期値から追加部分を学習し直した。全方式に同じ既存教師・公開特徴・学習100対局・開発100対局を使用。',
      '- 追加学習3,200局面、開発3,200局面、入力140枠（有効136）、幅24、名目4,301パラメータ、3seed、固定25周、batch128、AdamW、学習率0.0005、weight decay0.0001、勾配ノルム上限1。同じseedの初期重みと局面順序は全構成で同じ。',
      '- 旧予測の誤り分析150対局を含む過去利用記録をIDとXML内容のハッシュで除外。新規最終50対局・1,600局面・4,800相手手牌。既知の記録内の重複0を確認し、記録外の利用まで証明したものではない。',
      '- 重み・学習条件・採点コードを固定してから最終対局の正解を展開。25周目を採用し、開発の手牌NLLだけで構成とseedを選択。最終を見て係数や学習周数を調整していない。',
      '- 全方式で同じ配分方法、同じ伏せ牌枚数、同種0〜4枚、共有残枚数を順守。表示枚数・残枚数制約違反0件。',
      '- 3回の成績平均であり、確率を平均したアンサンブルではない。補正100・開発100は過去にも使用しており、これらへの適応と、固定基礎モデルの制約は残る。','',
      '## 誤りは減ったか','',
      '| 構成 | 1枚目の取り逃し/相手手牌 | 2枚目以降の取り逃し/相手手牌 | 存在しない牌を余分に選んだ枚数/相手手牌 |','|---|---:|---:|---:|']
    for c,m in r['models'].items():lines.append(f"| {NAMES[c]} | {fmt(m['missed_first_per_hand'])} | {fmt(m['missed_later_per_hand'])} | {fmt(m['surplus_absent_per_hand'])} |")
    lines+=['','1枚目の取り逃しは実際に持つ牌種を0枚と表示した分。2枚目以降は同じ牌種の追加のコピーが不足した分。2枚表示が増えただけで改善とは判断しない。上の内訳は探索的で、主指標は平均一致枚数。','',
      '## 確率の品質とseed別成績','',
      '| 構成 | 5クラスNLL [95%区間] | 期待枚数MAE [95%区間] | seed別一致枚数 |','|---|---:|---:|---|']
    for c,m in r['models'].items():
        vals=', '.join(f'{x:.5f}' for x in m['per_seed_matches']);lines.append(f"| {NAMES[c]} | {fmt(m['count_nll'])} | {fmt(m['expected_count_mae'])} | {vals} |")
    lines+=['','NLLは正解の0〜4枚に付けた確率の負の対数平均。期待枚数MAEは分布から求めた平均枚数と実枚数の差の絶対値平均。どちらも低い方が良い。手牌の一致枚数は各牌種のmin(予測枚数,実枚数)を足した数であり、0枚同士を加点しない。','',
      '## 2枚以上の確率合計と表示の切り分け','',
      '| 構成 | P(2枚以上)を全件足した予測件数 | 実際の件数 | 2枚以上の表示件数 |','|---|---:|---:|---:|']
    for c,m in r['models'].items():
        cal=m['calibration']['2'];n_pred=sum(m['counts'][str(k)]['predicted_cells'] for k in range(2,5));lines.append(f"| {NAMES[c]} | {cal['expected_events']:.2f} | {cal['actual_events']:,} | {n_pred:.2f} |")
    lines+=['','件数は局面×相手×牌種の事象数。予測確率の合計と表示件数を一致させる指標ではない。確率帯別の予測率・実率・Brierと区間はresults.jsonに保存。','',
      '## 実際の枚数別：表示も同じ枚数だった割合','',
      '| 実枚数 | 対象牌種セル数 | 通常学習 | 弱 | 中 |','|---|---:|---:|---:|']
    for k in range(5):
        ms=[r['models'][c]['counts'][str(k)] for c in NAMES];vals=' | '.join('対象なし' if m['exact_recall']['value'] is None else f"{100*m['exact_recall']['value']:.3f}%" for m in ms);lines.append(f"| {k}枚 | {ms[0]['true_cells']:,} | {vals} |")
    lines+=['','3・4枚の希少例や完全一致の観測0件では、標本ブートストラップ区間[0,0]が真の率0を保証するものではない。','',
      '## 同一最終での固定参照','',
      '| 参照 | 平均一致枚数 [95%区間] | 条件 |','|---|---:|---|']
    for k,m in r['references'].items():
        name='従来CNN（3seedの成績平均）' if k=='previous_cnn' else '固定した履歴2,000対局モデル';cond='同じ更新100・開発100。過去の採用重みは3seedすべて25周目。' if k=='previous_cnn' else '今回の補正なし。';lines.append(f"| {name} | {fmt(m['matches'])} | {cond} |")
    lines+=['','過去の別テスト対局の数値とは直接差を取らず、今回の同一局面の比較を使う。','',
      '## 巡目・副露別の平均一致枚数','',
      '| 条件 | 相手手牌数 | 通常 | 弱 | 中 |','|---|---:|---:|---:|---:|']
    groups=dict(no_discards='捨て牌0枚',early1_5='打牌1〜5枚',middle6_10='6〜10枚',late11_plus='11枚以降',closed='副露なし',open='副露あり',riichi='立直済み',not_riichi='立直なし')
    for group,name in groups.items():
        ms=[r['models'][c]['strata'][group] for c in NAMES];vals=' | '.join('対象なし' if m['matches']['value'] is None else f"{m['matches']['value']:.5f}" for m in ms);lines.append(f"| {name} | {ms[0]['hands']:,} | {vals} |")
    lines+=['','異なる局面群の集計であり、一局面ずつ必ず収束する証拠ではない。副露後は伏せ牌数も減る。','',
      '## 判断','',verdict,
      '今回の係数・候補生成・温度・固定基礎モデル・更新量での結果に限る。比較学習全般の有効性や無効性へ一般化しない。既存の確率校正が良い状態でも、実現した一つの正解へ順位を強く合わせると確率が歪む可能性がある。',
      '研究の売りとして改善を主張できるのは、主指標で上積みを確認した場合だけ。放銃減少・役の狙い・未来テンパイ時刻は今回評価していない。',
      '今回の最終対局は確認済みとなった。結果から次の設定を決める場合、新しい最終確認対局を使う。','',
      f"開発NLLだけで選んだ構成：{NAMES[frozen['selected']['config']]}、seed {frozen['selected']['seed']}。",
      f"9本の学習・保存確認合計：{sum(v['training_seconds'] for v in r['fits'].values()):.2f}秒。",
      f"データ準備・候補生成・実装・学習・最終評価・検証・報告まで：{(time.time()-START)/60:.2f}分。",
      'GUI／engine・現行モデル・旧研究モデルは変更なし。モデル・予測・固定条件・交換候補・検査記録・対局ごとの統計をこのフォルダに保存。']
    path=OUT/'比較結果.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(path)
    with (OUT/'比較一覧.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out);w.writerow(['構成','平均一致枚数','95%下限','95%上限','一致割合','NLL','期待枚数MAE','1枚目取り逃し/手牌','2枚目以降取り逃し/手牌'])
        for c,m in r['models'].items():w.writerow([NAMES[c],m['matches']['value'],*m['matches']['ci95'],m['match_fraction']['value'],m['count_nll']['value'],m['expected_count_mae']['value'],m['missed_first_per_hand']['value'],m['missed_later_per_hand']['value']])
        out.flush();os.fsync(out.fileno())
    p=OUT/'結果の要点.txt';p.write_text(verdict+'\n'+'\n'.join(NAMES[c]+': '+fmt(m['matches']) for c,m in r['models'].items())+'\n',encoding='utf-8');fsync(p)
    elapsed=time.time()-START;assert elapsed<3600 and baseline_hashes()==read(OUT/'datasets.json')['baseline_hashes']
    save(OUT/'completion.json',dict(status='complete',start_timestamp=START,completed_timestamp=time.time(),elapsed_seconds=elapsed,within_one_hour=True,models=9,configurations=3,seeds=3,train_games=100,development_games=100,final_games=50,verdict=verdict,production_unchanged=True,results_sha256=sha(OUT/'results.json'),report_sha256=sha(path),artifacts={str(p.relative_to(OUT)):sha(p) for p in [OUT/'protocol.json',OUT/'models_frozen.json',OUT/'evaluation_frozen.json',OUT/'pair_checks.json',OUT/'gradient_checks.json',OUT/'final_verification.json']}))
    status('complete',minutes=elapsed/60);print(verdict)
if __name__=='__main__':main()
