"""Persist the comparison, conditions, negative findings and reusable ledger."""
from collections import Counter
import csv
from datetime import datetime,timezone
import io
from pathlib import Path
import time
from prepare import OUT,ROOT,START,read,save,sha,status


def interval(m,percent=False,digits=4):
    if m.get('value') is None: return '算出不可（警告0等）'
    f=100 if percent else 1
    value=m['value']*f; ci=m.get('ci95')
    suffix='%' if percent else ''
    if ci is None: return f'{value:.{digits}f}{suffix} [区間なし]'
    return f'{value:.{digits}f}{suffix} [{ci[0]*f:.{digits}f}, {ci[1]*f:.{digits}f}]'


def main():
    r=read(OUT/'results.json'); latency=read(OUT/'latency.json'); verification=read(OUT/'verification.json')
    split=read(OUT/'datasets.json'); protocol=read(OUT/'protocol.json'); train=read(OUT/'training_complete.json')
    clean=read(OUT/'cleanup.json') if (OUT/'cleanup.json').exists() else {}
    ap=r['primary_differences']; good=[name for name,x in ap.items() if x['confirmed_improvement']]
    conclusion=('Pの手牌補助学習による改善を確認した主指標：'+', '.join(good)) if good else 'Pの手牌補助学習による改善は、2つの主指標の同時95%区間では確認できなかった。'
    if ap['tenpai_AP']['simultaneous_ci95'][1]<0:
        conclusion+=' テンパイAPはDより低下した。今回の条件では、Pを進行度・危険牌の改善手法として採用する根拠は得られない。'
    rows=['# H・D・P：未使用50対局での比較結果','',conclusion,'',
      'GUI／engine・現行の予測重みは変更していない。追加モデルは研究フォルダに保存した。','',
      '## 比較条件','',
      '- H＝手牌だけ、D＝進行度と合法ロン直接、P＝D＋0.1×手牌復元。共有MLPはDense128→64、ReLU、dropout0.1。',
      f'- 事前学習なし、同じ{train["parameters"]:,}名目パラメータ、Adam0.001・batch128・固定25epoch、同じ3seed・初期値・局面順。',
      '- 更新100対局、開発100対局、最終50対局。外側200対局／50対局が80/20で、200全部を重み更新に使ったわけではない。',
      f'- 最終：{r["positions"]:,}局面、{r["opponent_hands"]:,}相手手牌、非立直{r["nonriichi_opponent_hands"]:,}手、合法打牌候補{r["candidate_pairs"]:,}件。',
      f'- 非立直の形テンパイ{r["shape_tenpai_positives_nonriichi"]:,}件、合法ロン可能な候補{r["legal_ron_positive_pairs"]:,}件。',
      f'- 九段・十段期51,384独立対局の旧調査で残った未使用在庫{split["inventory_games"]:,}対局から最新の使用履歴を除外し、残る{split["fresh_pool_games"]:,}対局から無作為抽出。代表者以外の段位制限なし。',
      '- 同じ対局ID・XML内容は役割間および記録済み過去使用と重複0。記録にない過去使用までは保証できない。未登場プレイヤーへの評価ではなく未使用対局への評価。',
      '- 実手牌・実際の非公開フリテンは教師／採点専用。公開手牌枚数、自分の手牌、河・時点・手出し／ツモ切り、副露等を全構成で共有。',
      '- 自分の立直後はツモ切り候補だけとし、食い替え禁止牌を除外。役・永久／一時／立直後フリテンを含む合法ロンの真値を、既存リプレイ判定器v4で作成。',
      '- Hは全局面で128組の物理制約付き仮手牌からテンパイ・ロン頻度を求めた。D/Pと同じ全局面、同じ3seedを評価。仮手牌内の頻度と実際の警告的中率は別の値。',
      '- 初期の開発4局面診断は、計算速度を確認後、最終評価前に全32局面へ拡張。モデル・損失・主指標は変更していない。変更記録と旧診断結果を保存。',
      '- HとPの表示用手牌は同じ期待一致配分で、公開伏せ牌枚数と完全一致、0〜4枚、3人共有残枚数を遵守。Dの未学習手牌層は採点しない。',
      '- 3seed平均の性能。予測確率を平均したアンサンブルではない。独立な最終対局数は50のまま。','',
      '## 主な性能：値 [対局単位95%区間]','',
      '| 構成 | 手牌平均一致枚数 ↑ | 非立直テンパイAP ↑ | 非立直向聴MAE ↓ | 合法ロンAP ↑ | 補正後ロンBrier ↓ |',
      '|---|---:|---:|---:|---:|---:|']
    for v,m in r['models'].items():
        rows.append('| '+v+' | '+('—（手牌を学ばない）' if v=='D' else interval(m['hand_matches']))+' | '+interval(m['tenpai_AP'])+' | '+interval(m['shanten_MAE_nonriichi'])+' | '+interval(m['legal_ron_AP'])+' | '+interval(m['legal_ron_Brier'],digits=6)+' |')
    rows+=['','APは危険／テンパイ事例を上位に順位付けする指標で、警告の的中率ではない。大きいほど良い。向聴MAEは予測した向聴数の絶対誤差、Brierは0/1の真値と予測確率の二乗誤差の平均で、小さいほど良い。',
      'HのテンパイAPは128候補のテンパイ頻度、向聴MAEは表示用の一組の手牌から計算。D/Pの向聴MAEは7クラスのargmax。Hとの比較は出力方法全体の比較で、補助学習だけの効果判定はP−Dを使う。',
      '', '## P−D：手牌補助学習の主判定','',
      '| 主指標 | 差 | 同時95%区間（2主比較を補正） | 改善確認 |','|---|---:|---|---|']
    for name,d in ap.items():
        ci=d['simultaneous_ci95']; rows.append(f'| {name} | {d["value"]:+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] | '+('あり' if d['confirmed_improvement'] else 'なし')+' |')
    delta=r['secondary_differences']['P_minus_H_hand_matches']; ci=delta['ci95']
    rows+=['',f'手牌一致のP−Hは {delta["value"]:+.5f}枚、対局単位95%区間 [{ci[0]:+.5f},{ci[1]:+.5f}]。手牌復元には改善があっても、主目的の状況予測に効果があるとは限らない。']
    rows+=['','対応付きの対局単位bootstrap2,000回。1対局の全局面・相手・候補をまとめて再標本化した。主指標2つはBonferroniに相当する分位点1.25〜98.75%で同時95%区間を作成。固定した3seedに条件付けた区間であり、学習乱数の全変動を含むものではない。','',
      '## 警告：開発用の誤警告率1%以下を目標に固定した閾値','',
      '整数件数を説明できるよう、最終評価前に決めた代表seed2026122001を掲載。他の2seedもresults.jsonに保存。最終評価の誤警告率が正確に1%になるよう調整し直してはいない。','',
      '| 構成 | 的中率 [95%区間] | 検出率 [95%区間] | 的中TP | 誤警告FP | 見逃しFN | 警告局面割合 [95%区間] | 実際の誤警告率 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for v,m in r['models'].items():
        w=m['representative_warning_policies']['fpr_0.01']
        rows.append(f'| {v} | {interval(w["precision"],True,2)} | {interval(w["recall"],True,2)} | {w["tp"]} | {w["fp"]} | {w["fn"]} | {interval(w["warning_position_fraction"],True,2)} | {interval(w["false_positive_rate"],True,2)} |')
    rows+=['','- 的中率＝TP/(TP+FP)、検出率＝TP/(TP+FN)。警告局面割合は、候補牌に1つ以上警告が出る局面の割合。',
      '- 警告件数・TP/FP/FN/TN・警告局面件数の区間、寄与対局数はresults.jsonに保存。警告を減らして的中率だけを上げた場合も、件数・検出率と併せて評価する。',
      '', '## 「的中率80%以上・警告100件以上」の確認','',
      '開発用でこの条件を満たす候補を選択し、ない場合は開発用で警告100件以上の中の最高的中率を診断用として固定。最終用で一番良かった閾値を探していない。','',
      '| 構成 | 的中率 [95%区間] | 警告件数 | 警告が出た対局数 | 検出率 | 80%・100件の点推定条件 |','|---|---:|---:|---:|---:|---|']
    for v,m in r['models'].items():
        w=m['representative_warning_policies']['precision_goal']
        rows.append(f'| {v} | {interval(w["precision"],True,2)} | {w["warnings"]} | {w["warning_games"]} | {interval(w["recall"],True,2)} | '+('達成' if w['target_point_pass'] else '未達')+' |')
    passes=[v for v,m in r['models'].items() if m['representative_warning_policies']['precision_goal']['target_point_pass']]
    rows+=['',('点推定の条件を満たした構成：'+','.join(passes)+'。区間の下限も80%以上かは別に確認する。') if passes else '今回固定した警告条件では、全構成とも目標未達。強い放銃注意矢印を表示できる信頼性が得られたとは言えない。',
       '', '## 複数の事前指定閾値：代表seed','',
       '| 構成 | 開発用の誤警告率目標 | 閾値 | 最終的中率 | 最終検出率 | 警告件数 | FP | FN |','|---|---|---:|---:|---:|---:|---:|---:|']
    for v,m in r['models'].items():
        for b in ('0.005','0.01','0.02'):
            w=m['representative_warning_policies']['fpr_'+b]
            rows.append(f'| {v} | {float(b)*100:g}% | {w["threshold"]:.6f} | {interval(w["precision"],True,2)} | {interval(w["recall"],True,2)} | {w["warnings"]} | {w["fp"]} | {w["fn"]} |')
    strata=read(OUT/'strata.json')
    rows+=['','## 巡目別の補足：事前計画した探索的評価','',
       '進行度は各相手の公開打牌履歴枚数、非立直の相手のみ。危険牌は自分の打牌機会の順番（自分の過去打牌数＋1、鳴き後も含む）で層別するため、両表の巡目の定義は異なる。','',
       '| 相手の打牌回数 | 相手手牌数 | 真のテンパイ数 | H 向聴MAE | D 向聴MAE | P 向聴MAE | H 一致割合 | P 一致割合 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,name in [('early_0_5','0〜5'),('middle_6_10','6〜10'),('late_11plus','11以上')]:
        d=strata['progress'][k]; ms=d['models']
        rows.append(f'| {name} | {d["opponent_hands"]} | {d["positives"]} | '+ ' | '.join(interval(ms[v]['shanten_MAE']) for v in ('H','D','P'))+' | '+interval(ms['H']['hand_match_fraction'],True,2)+' | '+interval(ms['P']['hand_match_fraction'],True,2)+' |')
    rows+=['','| 自分の打牌機会 | 局面数 | 合法ロン陽性／候補数 | H ロンAP | D ロンAP | P ロンAP |','|---|---:|---|---:|---:|---:|']
    for k,name in [('early_1_5','1〜5'),('middle_6_10','6〜10'),('late_11plus','11以上')]:
        d=strata['risk'][k]
        rows.append(f'| {name} | {d["positions"]} | {d["positives"]}/{d["candidates"]} | '+' | '.join(interval(d['models'][v]['legal_ron_AP']) for v in ('H','D','P'))+' |')
    rows+=['','一致割合が終盤に上がっても、向聴誤差が単調に減ったり、実手牌へほぼ確実に収束したりすることは、この結果からは言えない。層別の母集団と陽性率も変わる。副露・立直別を含む全補足はstrata.jsonに保存した。',
       '', '## 1局面の処理時間','',
       'CPU・2スレッド、batch1、代表seed。初回ロード・ウォームアップ・牌譜リプレイ・教師生成・GUI描画は除外。公開観測の枚数符号化、河特徴、NN、補正、H/Pの表示牌配分を含む。','',
       '| 構成 | 平均ms [平均の95%区間] | 中央値ms | 95パーセンタイルms |','|---|---:|---:|---:|']
    for v,m in latency['models'].items():
        ci=m['mean_ms_ci95']; rows.append(f'| {v} | {m["mean_ms"]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {m["median_ms"]:.3f} | {m["p95_ms"]:.3f} |')
    h=latency['models']['H']; rows+=['',f'Hの上表は表示手牌まで。危険牌計算の128組生成・合法ロン判定は追加平均{h["H128_additional_mean_ms"]:.3f}ms、合計の平均概算は{h["with_H128_mean_ms"]:.3f}ms。候補数・判定の計算量がD/Pと異なるため内訳を分けた。',
       '', '## 過去モデルの参考値：今回と順位を直接比較しない','',
       '| 過去モデル | 平均一致枚数 | 学習・評価条件の違い |','|---|---:|---|',
       '| 河局所補正C＋期待一致配分 | 5.99083 | 共通履歴モデル2,000対局学習済み＋400対局補正、旧100テスト |',
       '| 旧CNN補正 | 6.01417 | 共通事前学習あり、100補正・100開発、上記と同じ旧100テスト |',
       '| 履歴Transformer＋手牌生成 | 5.86402 | 2,000対局学習、別の旧300最終テスト |',
       '', '新旧は事前学習、学習対局、構造、最終評価対局が違う。今回の小型モデルの数値だけを見て、過去最高モデルを更新した／下回ったという同条件の結論にはしない。',
       '', '## 結論・限界','',conclusion,'',
       '- PはHより手牌一致を改善したが、その結果をDに対する進行度・危険牌の改善とは説明しない。表示手牌の一致と判断用予測を分けて評価する必要がある。',
       '- APが上がっただけでは警告の的中率向上や放銃減少を意味しない。進行度だけ改善した場合はその範囲に主張を限定する。',
       '- Hの128候補は周辺期待枚数を用いた既存サンプラーで、厳密な同時事後分布ではない。公開立直に整合したテンパイ候補だけに絞る処理もしていない。Hの結果だけで、あらゆる手牌生成法より直接予測が良いとは一般化しない。',
       '- 同一条件のP−Dが補助学習の主判定。HとD/Pは、目的関数・進行度の取り出し方も異なる。',
       '- MAEなどの副指標、巡目・副露別の層別評価は探索的な補足。良い部分だけを選んで両主指標の改善に置き換えない。',
       '- 学習量100対局・小型MLP・25epochという条件の結論であり、大規模モデルでの有効性を否定／保証するものではない。',
       '- 予測は現在の進行度・今の合法ロン可能性。「あと何巡」「狙い役」「勝率・放銃率の実改善」は今回未評価。',
       '', '## 実行時間・整理','',
       f'- 9回の学習時間合計：{train["total_training_seconds"]:.3f}秒。データ準備・コード作成・補正・128候補評価・統計・報告は別に全体時間へ含める。',
       f'- このレポート生成まで：{time.time()-START:.1f}秒（{(time.time()-START)/60:.2f}分）。開始はUTC 2026-12-19 22:09:51（日本時間12/20 07:09:51）。',
       f'- 削除：再生成可能なキャッシュ／一時抽出テキスト{clean.get("deleted_files",0)}ファイル、{clean.get("deleted_bytes",0):,}バイト。研究コード、過去の数値・実行結果、牌譜原本、今回9モデルの重みを保持。',
       '- 主要ファイル：protocol.json、datasets.json、selection_frozen.json、results.json、strata.json、latency.json、verification.json、cleanup.json、models/。']
    (OUT/'比較結果.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    # Human-readable chronological record, independent of chat memory.
    ledger=dict(created_at=datetime.now(timezone.utc).isoformat(),conclusion=conclusion,model_types=3,trained_weights=9,
         update_games=100,development_games=100,unseen_final_games=50,positions=r['positions'],
         primary_differences=ap,model_metrics={v:{k:m[k] for k in ('tenpai_AP','legal_ron_AP','shanten_MAE_nonriichi','legal_ron_Brier')} for v,m in r['models'].items()},
         exact_hand_count_constraint=True,production_changed=False,results_sha256=sha(OUT/'results.json'),
         report=str((OUT/'比較結果.md').relative_to(ROOT)))
    save(OUT/'研究結果台帳.json',ledger)
    with (OUT/'比較一覧.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['構成','平均一致枚数','テンパイAP','向聴MAE_非立直','合法ロンAP','ロンBrier_補正後','更新対局','開発対局','最終対局'])
        for v,m in r['models'].items(): writer.writerow([v,m.get('hand_matches',{}).get('value'),m['tenpai_AP']['value'],m['shanten_MAE_nonriichi']['value'],m['legal_ron_AP']['value'],m['legal_ron_Brier']['value'],100,100,50])
    complete=dict(status='complete',started_timestamp=START,finished_timestamp=time.time(),elapsed_seconds=time.time()-START,
          within_one_hour=time.time()-START<3600,training_seconds=train['total_training_seconds'],model_types=3,trained_weights=9,
          update_games=100,development_games=100,final_games=50,positions=r['positions'],production_changed=False,
          artifact_hashes={name:sha(OUT/name) for name in ('results.json','比較結果.md','研究結果台帳.json','latency.json','verification.json','strata.json')})
    save(OUT/'completion.json',complete)
    for p in OUT.glob('*'):
        if p.is_file():
            with p.open('rb') as f: import os; os.fsync(f.fileno())
    status('complete',elapsed_seconds_at_completion=complete['elapsed_seconds'],within_one_hour=complete['within_one_hour'])
    print(conclusion,flush=True)


if __name__=='__main__': main()
