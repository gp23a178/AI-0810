"""Append the verified six-fit, five-method comparison to the research handoff."""
from pathlib import Path
import os,json
OUT=Path(__file__).resolve().parent
def read(n):return json.loads((OUT/n).read_text())
def main():
    d=read('delivery.json');r=read('results.json');assert d['complete'] and read('integrity.json')['complete']
    p=OUT.parent/'研究運用条件.txt';text=p.read_text(encoding='utf-8');assert '最新完了: quick_river_attention100' not in text
    text=text.replace('最新完了: quick_river_neighborhood100','前回完了: quick_river_neighborhood100')
    selected=d['selected_actual_model']
    lines=['',
        '最新完了: quick_river_attention100（2026-12-16）。D牌種共通の時期/手出し・ツモ切り重み、E対象牌に条件付けた重みを各3seedで6本学習。A/B/Cの9重みとCNN3重みを固定し、全体を新規対局で再比較した。',
        '構造: Cと同じ現在河5特徴を、直近3打牌/その前3打牌/それ以前×手出し/ツモ切りの6カテゴリ割合で重み付け。一様重みならC入力を復元し、入力チャネルは増やさない。直近256公開イベントでカテゴリが見えない牌種は一様割合で元枚数を維持。鳴かれた牌を含む公開履歴のカテゴリ割合を使う近似であり、現在河の厳密な牌別履歴復元ではない。',
        'D/Eは140入力幅・32隠れ幅・Cのヘッド4677＋履歴48=4725パラメータ。重みは6*softmax(2*tanh(qW))、Wは8×6。Dは定数行のみ有効、Eは期待枚数/保有確率/数牌番号/字牌/端牌/立直/副露数も有効。有効自由度はEの方が多い。',
        '学習: 履歴Transformer2000モデルを凍結。前回と同じ追加学習100対局・3200局面、開発100対局・3200局面、CE＋KL0.05・AdamW0.0005・batch128・上限25周・seed別局面順序。D/Eヘッドは同じ初期値から学び、学習済みCへの追加最適化ではない。',
        f"評価: 過去使用{d['excluded_prior_games']}対局とID/XML内容が重複しない新規200対局・{d['test_positions']}局面・{d['opponent_hands']}相手手牌。前回200対局を再利用しない。各確率を期待一致/二乗誤差の2配分で採点し、全19確率・38配分結果。全て同じ公開枚数・0〜4枚・3人共有残枚数制約、表示省略なし。",
        '結果（3seed平均、確率アンサンブルではない）: '+', '.join(f"{c}={r['models'][c+'_overlap']['matches']['value']:.5f}枚/NLL{r['models'][c+'_overlap']['nll']['value']:.6f}" for c in 'ABCDE')+f", CNN={r['references']['cnn_overlap']['matches']['value']:.5f}枚/NLL{r['references']['cnn_overlap']['nll']['value']:.6f}。"]
    for key,m in r['primary_contrasts'].items():lines.append(f"主比較{key}: 差{m['value']:+.5f}枚、3比較同時95%区間={m['simultaneous95']}。{d['primary_verdicts'][key]}。seed別={m['per_seed_values']}。")
    for key,m in r['replication_abc'].items():lines.append(f"A/B/C再確認{key}: 差{m['value']:+.5f}枚、2比較同時区間={m['simultaneous95']}。既存重みの別対局での確認で、再学習ではない。")
    lines+=['比較上の注意: D/Eの効果とCNNの最高性能更新は別。基本特徴と凍結モデルにも河・履歴情報があり、それらを全く見ないモデルとの比較ではない。時期カテゴリ重みは因果的な説明・役意図予測を意味しない。',
        '全手牌完全一致の平均件数: '+', '.join(f"{c}={r['models'][c+'_overlap']['complete_hand_count_mean']}" for c in 'ABCDE')+'。観測0件のbootstrap区間[0,0]も母集団確率0の証明ではない。',
        f"事前選択: D/Eの平均開発NLLで{selected['config']}、構成内の開発NLLでseed{selected['seed']}、{selected['epoch']}周目。単一重みの一致枚数{r['selected_actual_model']['matches']['value']:.5f}枚。最終結果で選び直していない。推論手順はmodel_card.json。",
        f"時間: 新6モデルの学習合計{d['training_seconds']:.2f}秒、主処理{d['execution_seconds']:.2f}秒。学習と集計は前回約16分で完了しており、利用制限後の再開では独立検査・結果整理だけ実施。再開要求から{d['resumed_request_seconds']:.2f}秒、前回分を加えた推計実作業{d['estimated_active_work_seconds']:.2f}秒。中断込みの壁時計{d['task_elapsed_seconds']:.2f}秒で、元依頼から連続1時間以内の報告完了ではない。A/B/C・CNN・基礎の追加学習なし。",
        '検証: 19確率・38配分のスコア/混同行列/層別/対局区間を再計算。新6モデルと固定A/B/C9モデルの保存推論再現、公開カテゴリの独立再構成、隠れたツモの無影響、Dのquery独立性、一様履歴のC形式復元を確認。全38配分で枚数違反0、相手実手牌は教師/採点だけ。正常完了。',
        '選択時に未対応/読取不能123候補を最終正解展開前に除外したログを選択時の注意.txtに保存。採用後の性能に応じた対局差替え・追加・除外なし。',
        f"GUI/engine・現行モデル・既存研究のソース/重みは変更なし。次回の独立最終評価では今回を含む{d['next_excluded_games']}対局を除外する。",'']
    with p.open('w',encoding='utf-8') as f:f.write(text.rstrip()+'\n'+'\n'.join(lines));f.flush();os.fsync(f.fileno())
    print('Research handoff updated; next excluded games:',d['next_excluded_games'])
if __name__=='__main__':main()
