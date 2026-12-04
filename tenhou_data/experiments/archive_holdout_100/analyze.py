"""Write evidence-based findings and proposed experiments after completing the holdout."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def main():
    r = json.loads((OUT/'comparison.json').read_text())
    a, p, native = r['allocation_metrics'], r['point_metrics'], r['native_probability_metrics']
    training = json.loads((OUT/'training_class_frequencies.json').read_text())
    delta = r['paired_new_minus_control']['ce_raw_overlap']
    classes = a['cal_overlap']['all']['exact_count']['per_count']
    lines = ['未使用100対局で確認できた課題と、次に試す改善策', '',
        '今回実行したのは保存済みモデルの評価のみ。以下の改善策は未実行であり、効果は仮説。', '',
        '1. 未使用対局への改善の持ち越し',
        f"新モデル−補正なし分布＋最大化: 平均一致枚数 {delta['mean_delta']:+.6f}枚。対局bootstrap参考95%区間 {delta['game_bootstrap_95pct']}。",
        f"改善{delta['games_improved']}対局、同点{delta['games_tied']}対局、悪化{delta['games_worse']}対局。対象者cluster区間 {delta['source_player_cluster_bootstrap_95pct']}。",
        '対局は未使用だが選手は既知を含む。今回の高段位条件における確認であり、一般卓・未知選手への保証ではない。', '',
        '2. 3・4枚の弱さは、出力上限とは別の問題',
        f"学習用タイル項目の頻度: 3枚 {training['frequencies'][3]*100:.6f}%、4枚 {training['frequencies'][4]*100:.6f}%。連続局面や複数観測席が含まれ、独立例数ではない。",
        f"新規配分評価の3枚: 正解{classes[3]['actual']}件、予想{classes[3]['predicted']}件、完全一致{classes[3]['correct']}件。",
        f"新規配分評価の4枚: 正解{classes[4]['actual']}件、予想{classes[4]['predicted']}件、完全一致{classes[4]['correct']}件。",
        '配分器へ確率1の3枚・4枚分布を与える検証では、そのまま3枚・4枚を選択した。2枚までの実装制限はない。',
        '一致枚数最大化は、k枚目の価値をP(実際にk枚以上)で比べる。3枚目・4枚目の確率が低ければ、他の牌の1枚目が優先される。',
        'したがって、3・4枚を強制的に増やすだけでは一致枚数が改善するとは限らない。識別力・確率の信頼性・配分目標を分けて改善する。', '',
        '3. 全体平均で隠れる局面別の課題（探索的分析）',
        f"河12枚以上の対象者: 新 {a['cal_overlap']['river_12_plus']['mean_matched']:.6f}枚、MSE200 {a['mse200']['river_12_plus']['mean_matched']:.6f}枚。対象{a['cal_overlap']['river_12_plus']['targets']}人分。",
        f"立直対象者: 新 {a['cal_overlap']['riichi']['mean_matched']:.6f}枚、補正なし分布＋最大化 {a['ce_raw_overlap']['riichi']['mean_matched']:.6f}枚。対象{a['cal_overlap']['riichi']['targets']}人分。",
        f"河12枚以上の新−MSE200の参考95%区間: {r['slice_paired_new_minus_control']['mse200']['river_12_plus']['game_bootstrap_95pct']}。",
        f"立直対象者の新−補正なし分布＋最大化の参考95%区間: {r['slice_paired_new_minus_control']['ce_raw_overlap']['riichi']['game_bootstrap_95pct']}。この区間は0を跨ぐため、立直での劣化の確証とは扱わない。",
        '群は重なり、河の現存枚数は実際の巡目そのものではない。群別の参考区間はcomparison.jsonのslice_paired_new_minus_controlを参照。',
        '対処候補: 立直・副露・進行度・残り牌量を入力した条件付き確率補正。独立した補正用対局で学習する。',
        '小さな群ごとに独立モデルを増やすより、まず共有モデル＋局面条件で比較する。群別混合比をこの100対局に合わせて手動設定しない。', '',
        '4. MAEと一致枚数の目的の違い',
        f"新モデルのMAE {p['calibrated']['all']['mae']:.9f}、従来の平均値補正分布モデル {p['ce_corrected']['all']['mae']:.9f}。新モデルは一致枚数で上回るがMAEは悪い。",
        f"平均値補正分布モデルの期待合計 {p['ce_corrected']['all']['mean_expected_total']:.6f}枚、正解 {p['ce_corrected']['all']['mean_actual_total']:.6f}枚。新モデルは {p['calibrated']['all']['mean_expected_total']:.6f}枚。",
        '0枚が多いため、MAEが良くても期待枚数の合計や整数配分が良いとは限らない。平均値の縮小だけを目的に選ばない。', '',
        '優先候補A: 全5クラス分布＋累積確率の補助損失',
        '34種×5クラス出力は維持し、P(T>=1), P(T>=2), P(T>=3), P(T>=4)を補助学習する。',
        '具体案: CE + lambda * sum_k w_k*(P(T>=k)-I[T>=k])^2。w_kは正解クラスで変えず、固定の正の重みとする。',
        '配分器が利用する累積確率を直接学習対象にできる。既存のsoftmaxから累積を計算すれば単調性と0〜4枚分布を保持できる。',
        '重みやlambdaは開発用対局で選び、未使用最終テストを見て変更しない。改善は未検証。',
        '比較実験: 同じ200対局・同じNN・同じ更新予算で、CEのみ／CE＋累積補助損失を比較。確率補正と最大化配分も同条件で揃える。', '',
        '優先候補B: 独立対局数を増やし、3・4枚の独立例を増やす',
        'archiveの未使用部分から、例として学習200→1000→3000対局を段階比較する。今回の100対局は学習に入れない。',
        '単なるepoch増加や同一牌姿の複製と区別する。対局・半荘内の局・選手・年代の偏りを抑え、同一手牌が続く局面の採り過ぎも制御する。',
        '同epoch比較は更新回数も増えるため、同更新回数の比較も併用し、多様性と学習量の効果を切り分ける。',
        '3・4枚例の追加抽出を行う場合は抽出確率を記録し、重要度補正または別の自然分布の補正用データで確率を再調整する。',
        '単純な希少クラス重み付けやfocal lossを、そのまま確率として配分へ渡すことは避け、NLL/Brierと枚数別成績も確認する。', '',
        '優先候補C: 打牌順序・手出し／ツモ切り＋全5クラス分布＋最大化配分',
        '今回比較した200対局モデルはcounts390入力であり、順序情報を学習していない。',
        '牌譜変換には符号付きの捨て牌情報がある。まず同じデータでcountsのみ／順序特徴追加を比較し、次にイベント埋め込み＋GRUや小型Transformerを試す。',
        '捨て牌・手出し区別・立直宣言・鳴きの順序を、予測時点までの公開イベントに限定して入力する。',
        '未来の打牌、終局時の公開手牌、他家のツモ牌種などを入力に混ぜない。手出しとツモ切りを導入先から取得する作業は別途必要で、今回はGUI/engineを変更していない。', '',
        '優先候補D: 基本モデルと補正器の学習データを分離',
        '現状の補正器は、基本NNを学習した200対局で補正も学習している。未使用100対局での成績は測れたが、補正手順の最適性は別問題。',
        '基本学習・補正学習・方式選択・最終テストを対局単位で分ける。データが少ない場合は対局単位のout-of-fold予測から補正器を学習する。',
        '既存の6信号補正を維持した方式と、温度補正・クラス別補正・立直/副露/進行度を加えた条件付き補正を別々に比較する。',
        '具体的な条件入力候補: 立直フラグ、副露数、相手の伏せ牌枚数、河の現存枚数、見えていない牌の合計。現在の6信号には立直フラグ自体を直接含めていない。',
        '温度補正だけで希少枚数の識別情報が増えるとは限らない。確率の信頼性の改善と識別力を区別する。', '',
        '追加候補E: 伏せ牌枚数と確率分布の整合性',
        f"新モデルの期待枚数合計平均 {p['calibrated']['all']['mean_expected_total']:.6f}、実際の伏せ牌枚数平均 {p['calibrated']['all']['mean_actual_total']:.6f}。",
        'コード上、牌種ごとの確率を独立に出しており、期待値の合計が相手の伏せ牌数へ厳密一致する制約はない。平均差だけでは各局面の誤差はわからない。',
        '学習時の合計枚数補助損失、または確率分布を指数傾斜して期待値合計を揃える補正を試す。0〜4枚分布・不可能枚数0を保持し、NLL悪化がないか検証する。',
        '相手3人の同一牌の期待値合計と残り牌数の整合性も候補。整数配分段階の制約は既に適用済み。', '',
        '追加候補F: 牌の組み合わせと局面条件を学習',
        '数牌の隣接関係・同色・対子/刻子・順子の相関を共有するCNNや牌種埋め込みを導入する。',
        '立直・副露・進行度を条件にする小型の分岐モデルや、聴牌/向聴数を補助タスクとする共有モデルも候補。補助教師は学習用の正解手牌から作り、推論入力は公開情報のみ。',
        '完成形を全局面に強制しない。途中手牌は和了形ではないため、合法な途中手牌の分布を扱う。', '',
        '追加候補G: アンサンブルと学習容量',
        '複数seedの分布モデルを平均してから確率補正・最大化配分する。NN幅や深さ・正則化も一つずつ比較する。',
        '0〜4枚の分布を持つモデル同士なら確率を平均できる。MSE期待値と確率を単純に混ぜても分布にはならないため、分布への変換・再補正が必要。', '',
        '推奨する実験順序（未実行）',
        '最初に、現在の基本分布NNを固定した局面条件付き補正を試す。終盤相当の群の弱点へ対応し、追加パラメータが少なく比較しやすい。',
        '次に、同じ200対局で累積確率補助損失だけを変えた分布NNを比較する。0〜4枚別のNLL・再現率と全体一致枚数を併記する。',
        'その後200→1000対局の学習量比較、順序情報追加を別々に評価し、改善を確認した要素だけを組み合わせる。',
        '局面条件付き補正だけで3・4枚を解決できるとは考えない。希少例の多様性と、牌の組み合わせを見分ける入力情報の改善を併行して検討する。', '',
        '評価設計の継続',
        '主指標は平均一致枚数、同時にNLL/Brier・0〜4枚別precision/recall・表示枚数と的中率を報告する。MAEだけで勝敗を決めない。',
        '今回の100対局は、結果を見て改善案を考えた時点から開発用評価になる。次の最終判定用対局を別に取り置きし、選定・閾値・方式を固定してから開封する。',
        '将来は選手単位・年代単位の分割、実際のGUI送信タイミングに近い局面の評価を追加する。今回の全イベント評価と実運用は同じ分布とは限らない。', '',
        '技術的根拠と位置付け（麻雀での効果を証明するものではない）',
        '・Gneiting & Raftery (2007): 確率予測を評価するproper scoring rulesの理論。累積二乗誤差を候補にする根拠。',
        'https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf',
        '・Shi et al. (CORN): 順序付きクラスを条件付き確率で扱う方法。0〜4枚への応用は提案段階。',
        'https://arxiv.org/abs/2111.08851',
        '・Guo et al. (2017): 学習済み分類器の温度補正など。独立の補正用データで比較する候補。',
        'https://proceedings.mlr.press/v70/guo17a.html',
        '・Charoenphakdee et al. (2021): focal lossの出力がそのまま真の事後確率となるとは限らないことを分析。',
        'https://arxiv.org/abs/2011.09172']
    lines += ['', '局面別の実測差（新−200対局MSE、参考分析）']
    for group in ['river_0_5', 'river_6_11', 'river_12_plus', 'closed', 'open', 'riichi', 'not_riichi']:
        lines.append(f"{group}: {a['cal_overlap'][group]['mean_matched']-a['mse200'][group]['mean_matched']:+.6f}枚、対象{a['cal_overlap'][group]['targets']}人分。")
    (OUT/'findings_and_next_steps.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Saved findings_and_next_steps.txt', flush=True)


if __name__ == '__main__':
    main()
