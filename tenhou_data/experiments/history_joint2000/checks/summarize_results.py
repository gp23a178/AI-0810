"""Concise conclusions from completed, immutable research measurements."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT, read, save, sha, fsync, require_baseline, code_hashes
from evaluate import MODELS


def main():
    require_baseline()
    assert read(OUT/'artifact_integrity.json')['complete']
    timing = read(OUT/'timing_summary.json'); assert timing['complete']
    result = read(OUT/'final_summary.json')
    names = dict(current='現行：色入れ替え＋局面別確率補正', counts_aux500='枚数＋テンパイ／ロン補助・500対局',
        counts_aux='枚数＋テンパイ／ロン補助・2000対局', history_joint='履歴Transformer＋手牌生成・2000対局',
        history_joint_aux='履歴Transformer＋手牌生成＋テンパイ／ロン補助・2000対局')
    def fmt(m, scale=1, digits=3):
        return f"{m['value']*scale:.{digits}f} [{m['ci95'][0]*scale:.{digits}f}, {m['ci95'][1]*scale:.{digits}f}]"
    lines = ['今回の研究結果まとめ', '',
        '学習済み4モデルの作成と、現行モデルを含む5モデルの比較を完了。GUI/engine・現行モデルは変更していない。',
        '今回比較した中で、手牌の平均一致枚数・枚数確率NLL・枚数MAEが最良だったのは history_joint。',
        '学習済みモデル：models/history_joint/saved_model。名前は「打牌履歴Transformer・手牌生成・2000対局」。', '',
        '過去使用1308対局を除外し、新規2700対局をIDとXML内容の重複なしで分割した。',
        '新規モデルの学習2000（小規模版は同じ集合の先頭500）、選択200、補正100、閾値100、最終300対局。',
        '重み・補正・閾値を固定してから最終データを作成。全モデルで同じ18,932局面・56,796相手手牌・190,605候補牌を比較。',
        '自分の打牌可能局面を対象とし、正解手牌は教師と答え合わせだけに使用。相手のツモ牌・未来情報は予測入力に含めない。',
        '新モデルはTensorFlow CPUで学習。新モデル同士の基本条件は幅64、batch64、AdamW初期学習率0.0003、最大30周、開発NLLによる選択。',
        'モデル構成や使用特徴は比較対象として異なる。全モデルの手牌配分・最終対局・評価指標は共通。', '',
        '【手牌予測】数値の括弧は対局単位20,000回ブートストラップ95%区間。',
        'モデル | 平均一致枚数 | 現行との差と対応あり95%区間 | 枚数NLL（小さいほど良い）']
    for name in MODELS:
        model = result['models'][name]
        if name == 'current': delta = '基準'
        else:
            d = result['paired_hand_differences'][name]
            delta = f"{d['pooled_difference']:+.3f} [{d['pooled_ci95'][0]:+.3f}, {d['pooled_ci95'][1]:+.3f}]"
        lines.append(f"{names[name]} | {fmt(model['hand_matches'])} | {delta} | {fmt(model['count_nll'],digits=5)}")
    lines += ['',
        '一致枚数＝牌種ごとのmin(予測枚数,実枚数)を合計し、相手1人あたりで平均。副露で伏せ牌が減るため13枚固定ではない。',
        '全モデルで、予測確率と公開牌数制約から期待一致枚数を最大化する共通の配分を使った。',
        'NLL＝各牌種の0〜4枚の確率分布の対数損失。MAE＝牌種別期待枚数の絶対誤差。',
        'history_jointは5.769→5.864枚、差+0.095枚 [0.079,0.111]。補助学習併用版の差は+0.0015枚で区間は0を含み、改善を確認できなかった。',
        '以前の5.860枚と今回の5.864枚は評価対局が異なる。改善量は今回の同一300対局で再評価した現行5.769枚との比較。',
        'history_jointの序盤1〜5巡は5.485→5.497枚、中盤6〜10巡は5.908→6.047枚、11巡以降は6.041→6.211枚（いずれも点推定）。',
        '学習seedは1つ。95%区間は評価対局のばらつきであり、学習seedのばらつき・精度の理論上限を表さない。', '',
        '【手牌候補の構造】',
        '立直者の通常提案テンパイ率は、現行0.119%→履歴版40.889%、補助学習併用版50.675%。',
        '対局ごと最大8局面の共通標本中、立直者がいる401局面（207対局）を確認。',
        '4096提案までに、立直者全員がテンパイとなる同時手牌128組を確保できた局面は、現行0/401→履歴2モデルとも401/401。',
        '対局単位で対象局面すべてが成功した割合は207/207、正確二項95%区間98.23〜100%。これは局面単位の成功率とは異なり、将来の全件成功を保証しない。',
        '仮手牌のロン可能割合と、実手牌に対する警告の的中率は別の指標。', '',
        '【合法ロン予測】',
        '正解は、今その候補牌を捨てた場合に少なくとも相手1人が合法ロンできること。役・捨て牌フリテン・同巡／立直後フリテンを考慮。',
        '現行と補助学習なし履歴版は128組の仮手牌、補助学習版は直接の合法ロン出力を使用。全モデルの危険度を同じ独立100対局で確率補正した研究評価。',
        '危険確率全体の誤差が最小だったのは枚数＋補助・2000対局版（Brier=0.023376、NLL=0.091713）。現行は0.025202、0.118529。',
        '下表は最終結果を見る前に固定した比較用条件。閾値が違うので、的中率や捕捉率だけでモデル全体の優劣を決めない。',
        '警告的中率＝警告のうち実際にロン可能だった割合。捕捉率＝実際にロン可能な候補牌のうち警告できた割合。',
        'モデル | 固定閾値 | 的中率% [95%区間] | 捕捉率% [95%区間] | 警告数 | 誤警告FP | 見逃しFN | 警告局面率% [95%区間]']
    for name in MODELS:
        p = result['models'][name]['frozen_warning_policy']
        lines.append(f"{names[name]} | {p['threshold']} | {fmt(p['precision'],100,2)} | {fmt(p['recall'],100,2)} | {p['warnings']} | {p['fp']} | {p['fn']} | {fmt(p['warning_fraction'],100,2)}")
    lines += ['',
        '閾値検討用100対局では全モデルが「的中率80%以上・警告100件以上」を満たさず、導入向けの適格条件は選ばれなかった。',
        '最終300対局でも、事前指定した全15閾値の範囲でこの条件を満たしたモデルはなかった。矢印表示の導入根拠は得られていない。', '',
        '【計算時間】同じ300局面を各モデルで順番に実測。手牌配分も含む。単位ms、平均と95%区間。']
    for name in MODELS:
        t = timing['models'][name]
        lines.append(f"{names[name]}: {t['mean_seconds']*1000:.3f} [{t['mean_ci95'][0]*1000:.3f}, {t['mean_ci95'][1]*1000:.3f}]")
    lines += ['',
        '現行・履歴版の時間は128組の生成とロン判定を含む。他は直接の合法ロン出力を使用。モデル読込・初回・GUI通信・任意の4096提案診断は含めない。', '',
        '【次に優先する方向】',
        '手牌予測はhistory_jointを基礎として、独立対局数を増やす比較を優先する。今回の同構成の枚数版でも500→2000対局で5.581→5.759枚となり、履歴版にも学習／開発誤差の差が残る。履歴版の上積み量は未検証。',
        '危険度の学習は、今回よかった手牌側を保持して別枝で学習する候補を検討する。今回の補助損失を共有する方法では手牌精度が下がったため、同じ組み合わせをそのまま採用する根拠はない。',
        '役の意図を直接分類する学習は今回含まない。GUIへの切替・矢印追加・上記の追加学習は実施していない。',
        '今回の最終300対局を今後のモデル選択に使った場合、次の確証的な最終評価には新しい対局を用意する。', '',
        '【記録】', '比較結果.txt / final_summary.json：全指標と全閾値、95%区間。',
        '補足検証.txt / artifact_integrity.json：2700教師データ・2500予測ファイルの整合性と立直局面の候補確保率。',
        '計算時間実測.txt / timing_summary.json：共通300局面の追加実測。',
        'protocol.json / datasets.json / probability_calibration.json / model_selection.json：固定した条件と分割。',
        'checks/launch_detached.py：完了済みなら再起動せず、結果ファイルの整合性を確認して終了する。']
    target = OUT/'結果まとめ.txt'
    target.write_text('\n'.join(lines)+'\n', encoding='utf-8'); fsync(target)
    save(OUT/'research_complete.json', dict(complete=True, production_unchanged=True,
        summary_report_sha256=sha(target), primary_report_sha256=sha(OUT/'比較結果.txt'),
        audit_sha256=sha(OUT/'artifact_integrity.json'), timing_sha256=sha(OUT/'timing_summary.json'),
        frozen_sources_unchanged=read(OUT/'protocol.json')['sources']==code_hashes()))
    print('Summary saved', target)


if __name__ == '__main__': main()
