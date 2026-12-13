"""Render the completed audit as a readable UTF-8 report, without model changes."""
import importlib.metadata
import json
import os
from pathlib import Path

import pifw_ron_arrow_audit as audit

final = audit.read(audit.OUT/'final_summary.json')
dev = audit.read(audit.OUT/'development_summary.json')
selection = audit.read(audit.OUT/'selection.json')
protocol = audit.read(audit.OUT/'protocol.json')
assert audit.digest((audit.OUT/'protocol.json').read_bytes()) == selection['protocol_sha256']
assert audit.digest((audit.OUT/'development_summary.json').read_bytes()) == selection['development_summary_sha256']
assert protocol['source_hashes'] == audit.source_hashes()
assert not final['selected'] and not final['conservative_selected']
families = {
    'joint_frequency': '128組の同時仮手牌における1人以上のロン可能割合',
    'conditional_union': '立直者をテンパイ条件付きにした合成スコア',
    'conditional_union_min8': '条件付き合成スコア／立直者の有効組数8未満の寄与は0',
    'conditional_union_min32': '条件付き合成スコア／立直者の有効組数32未満の寄与は0',
}

def percent(metric):
    if metric['value'] is None:
        return '算出不可（警告なし）'
    lo, hi = metric['ci95']
    return f"{metric['value']*100:.2f}% [95%区間 {lo*100:.2f}–{hi*100:.2f}%]"

def number(metric):
    lo, hi = metric['ci95']
    return f"{metric['count']:,}件 [再抽出95%区間 {lo:,.0f}–{hi:,.0f}件]"

lines = [
    '現行モデルの放銃注意矢印に関する独立対局検証（2026-12-08）',
    '',
    '結論：今回検証した警告方式では、的中率80%以上かつ警告100件以上を満たせず、強い放銃注意矢印の表示条件は確立できなかった。',
    'GUI、engine、現行モデルの重み・補正値は変更していない。',
    '',
    '【評価の分離】',
    '現行モデル：色入れ替え学習＋局面別確率補正。基礎学習500対局・補正学習100対局。既存の選択・評価・閾値検討を含む過去使用1,008対局を除外。',
    '新規の閾値選択100対局と新規の最終評価200対局を分離。対局IDと解凍後XMLのSHA-256を照合し、過去使用・新規分割間の重複は0。',
    '最終評価前にselection.jsonで条件を固定。開発データで適格条件なしのため、100警告以上で最も的中率が高い条件を診断用として固定し、最終評価で変更していない。',
    '最終評価の全閾値表は、事前に定めた64条件の比較結果であり、最終結果を使った再選択や再調整は行っていない。',
    '',
    '【対象と正解】',
    '天鳳の標準4人喰いタンあり、全員7段以上・収集対象者が9/10段の牌譜。各対局で観測席をハッシュで1席固定。',
    '自分のツモ後およびチー・ポン後の打牌可能局面を対象に、1対局64局面まで無作為抽出。立直後はツモ牌のみ、鳴き直後は喰い替え禁止を適用。',
    '評価単位は「局面×捨てられる牌種」。同じ牌を手に複数枚持っていても1件。実際に選ばれた打牌だけに限定しない。',
    '正解は今この牌を捨てると、少なくとも相手1人が合法ロンできるか。予測は自分の手牌・公開情報・公開の伏せ牌枚数のみ。実手牌は独立した正解判定にのみ使用。',
    '役なし、捨て牌フリテン（鳴かれた捨て牌も含む）、見逃しによる同巡・立直後フリテンを追跡。役なしで形が完成する見逃しも同巡フリテンとし、逆巡副露では解除しない。',
    '河底・搶槓による役と通常打牌の違い、嶺上後の打牌に河底を付けないことも区別。赤牌・ドラは単独では役にならないためロン可否の正解を変えない。',
    'ルール根拠：https://tenhou.net/man/#RULE',
    '事前検証：旧20対局の記録ロン121件を全件再現。七対子・国士・副露4面子・喰いタン・役なし・見逃し・河底・搶槓等の合成事例も確認。',
    '実手牌入れ替えと非公開フリテンフラグの変更で予測入力が変わらず、余分な非公開手牌項目は入力検証で拒否されることを旧20対局で確認。',
    '',
    '【仮手牌とスコアの意味】',
    '各局面128組。現行pifw_live.sample_handsと同じ、可視牌を除く物理牌から相手3人分を重複なしで同時生成する方式。モデルの期待枚数を重みとして使用。',
    'joint_frequencyは128組中の1人以上ロン可能な組数/128。これは仮手牌生成分布内の割合であり、実際の警告的中率ではない。',
    'conditional_unionは各相手のhit/trialを1−積(1−p)で合成。立直者はテンパイの仮手牌だけをtrialに数える。相手間独立を仮定した参考スコアであり、128組の直接の同時割合ではない。',
    '立直者は128提案の大半がノーテンになるため、条件付き分母は128ではない。有効組数8・32未満の相手の寄与を0にする比較も実施。表示しない候補も評価分母に残す。',
    '現行GUIの16組をそのまま測定したものではなく、現行モデルと同じ生成・ロン判定を128組にした警告専用経路の検証。GUI用の経路推定等の追加計算は含まない。',
    '',
    '【指標と95%区間】',
    '的中率=TP/(TP+FP)、捕捉率=TP/(TP+FN)、警告局面率=1枚以上に警告した局面数/評価局面数。',
    'TPは正しい警告、FPは誤警告、FNは合法ロン可能だが警告しなかった候補。同じ対局内の候補・局面を独立標本とは扱わない。',
    '20,000回の対局単位クラスターブートストラップの百分位95%区間。1回ごとに対局全体を同じ対局数だけ復元抽出する。',
    '観測件数自体は確定値。件数に付けた再抽出区間は、同数の対局を再抽出した集計のばらつき。希少・0件の条件では区間が不安定/退化し、未知事例がないことを保証しない。',
    '対象はこの高段位データ分布。別の段位・ルール・実運用環境への一般化や、新しい時代の対局での保証はしていない。',
    '',
    f"【最終評価母数】200対局、{final['timing']['positions']:,}局面、{final['policies'][0]['candidate_pairs']:,}候補。",
    f"合法ロン可能な候補 {final['policies'][0]['actual_ron_candidates']['count']:,}件、該当局面 {final['policies'][0]['positive_positions']:,}局面。",
    '',
    '【開発データで固定した診断用条件の最終結果】',
]

chosen = final['diagnostic_fallback']
lines.extend([
    f"条件：{families[chosen['family']]}、閾値{chosen['threshold']*100:g}%以上。導入適格条件として選ばれたものではない。",
    f"警告候補数：{number(chosen['warnings'])}。警告が発生した対局数：{chosen['warning_games']}/200。",
    f"的中率：{percent(chosen['precision'])}（TP/警告数）。捕捉率：{percent(chosen['recall'])}（TP/合法ロン候補数）。",
    f"正しい警告TP：{number(chosen['tp'])}。誤警告FP：{number(chosen['fp'])}。見逃しFN：{number(chosen['fn'])}。",
    f"警告局面数：{number(chosen['warning_positions'])}。警告局面率：{percent(chosen['warning_position_fraction'])}。",
    '',
])
timing = final['timing']
mean = timing['mean_seconds']
lines.extend([
    f"【1局面の計算時間】平均{mean['value']*1000:.2f}ms、対局クラスタ95%区間 {mean['ci95'][0]*1000:.2f}–{mean['ci95'][1]*1000:.2f}ms。",
    f"参考：中央値{timing['median_seconds']*1000:.2f}ms、95パーセンタイル{timing['p95_seconds']*1000:.2f}ms。",
    '公開入力のモデル推論・128組生成・合法ロン推定・合成を含み、XML読込、答え合わせ、モデル起動、GUI全体の処理は除く。実機1回の測定であり、ハードウェア一般の速度保証ではない。',
    '',
    '【表示条件の提案】',
    '現在の方式による強い「放銃注意」矢印は表示しない。高い仮手牌スコアを実際の的中率80%と解釈しない。矢印なしも安全を意味しない。',
    '将来の採用基準は、開発データだけで表示条件を固定し、新しい未使用対局で警告100件以上・点推定的中率80%以上を最低条件とする。慎重な表示には95%区間の下限80%以上も別途求める。',
    '仮手牌については128提案ではなく、立直などの観測条件に整合する十分な有効仮手牌を得る構造化生成を検討する。単に128個から少数を残した高比率で強い警告を出さない。',
    '精度改善は合法ロン可否を直接目的にした予測・補正と、手牌の面子/待ちの整合を保つ生成の改善を優先し、今回の最終200対局は次回以降は開発扱いとし、最終評価には新規対局を確保する。',
    '',
    '【事前固定64条件の最終比較】',
])
for p in final['policies']:
    lines.extend([
        f"\n{families[p['family']]}／閾値{p['threshold']*100:g}%以上",
        f"警告 {number(p['warnings'])}、的中率 {percent(p['precision'])}、捕捉率 {percent(p['recall'])}",
        f"TP {number(p['tp'])}、FP {number(p['fp'])}、FN {number(p['fn'])}",
        f"警告局面 {number(p['warning_positions'])}、警告局面率 {percent(p['warning_position_fraction'])}、警告対局 {p['warning_games']}/200",
    ])
lines.extend(['', '【仮手牌スコアと実際の陽性率（参考、最終結果からの再調整には使用しない）】'])
for b in final['calibration_bins']:
    actual = f"{b['empirical_rate']*100:.2f}%" if b['count'] else '算出不可'
    lines.append(f"直接割合 {b['low']*100:g}–{b['high_exclusive']*100:g}%未満：{b['count']:,}候補、合法ロン {b['actual_ron']:,}件、実際の陽性率 {actual}")
lines.extend(['', '【有効組数等の診断】', json.dumps(final['support'], ensure_ascii=False), '',
              '【参照ファイル】', 'protocol.json：事前条件と本番ソース/モデルのハッシュ',
              'datasets.json / exclusions.json：対局分割・除外・内容ハッシュ',
              'selection.json：最終評価前に固定した条件',
              'development_summary.json / final_summary.json：全指標と95%区間',
              'oracle_validation.json / input_isolation_checks.json / extra_rule_checks.json：判定と漏洩検証',
              'results/development, results/final：対局別・局面別の予測スコア、正解、実測時間'])

support = final['support']
lines.extend(['', '【立直時の有効組数の不足】',
    f"立直者がいる{support['riichi_threat_positions']:,}局面の全てに、有効組数8未満の立直者が存在した。",
    f"うち{support['riichi_threat_with_any_zero']:,}局面には有効0組の立直者がいた。128組生成と、立直に整合する128組の確保は異なる。",
])
sensitivity = audit.read(audit.OUT/'furiten_reset_sensitivity.json')
assert sensitivity['counts']['changed_positive_to_negative'] == 0
assert sensitivity['counts']['changed_negative_to_positive'] == 0
lines.extend(['', '【鳴き後のフリテン解消に関する追加確認】',
    '主集計では事前に固定した、自分の摸打完了までフリテンを保つ規則を採用した。',
    '比較用に逆巡副露後の打牌でも解除する、より広く解除する扱いを適用した。関連する10対局を再リプレイし、残り190対局は状態差分が生じないことを確認。',
    '最終12,658局面の正解候補の変更は0件。TP=72、FP=332、FN=3,128も変化せず、この端点の扱いによって結論は変わらなかった。',
    'この追加確認による予測スコア・閾値・モデルの変更はない。furiten_reset_sensitivity.jsonに記録。'])

path = audit.OUT/'検証結果.txt'
with path.open('w', encoding='utf-8') as f:
    f.write('\n'.join(lines)+'\n')
    f.flush()
    os.fsync(f.fileno())

audit.save(audit.OUT/'verification_checks.json', {
    'protocol_hash_matches_selection': True, 'development_summary_hash_matches_selection': True,
    'production_sources_and_model_unchanged': True, 'development_games_complete': 100,
    'final_games_complete': 200, 'tensorflow': importlib.metadata.version('tensorflow_cpu'),
    'mahjong': importlib.metadata.version('mahjong'), 'numpy': importlib.metadata.version('numpy'),
    'final_qualifying_point_policies': sum(p['target_point_pass'] for p in final['policies']),
    'final_qualifying_ci_policies': sum(p['target_ci_pass'] for p in final['policies']),
    'strong_arrow_recommended': False,
})
print(path)
