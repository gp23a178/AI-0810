"""Append verified outcomes to the standing research handoff, without editing old studies."""
from pathlib import Path
import json,os
OUT=Path(__file__).resolve().parent
def read(n):return json.loads((OUT/n).read_text())
def main():
    d=read('delivery.json');r=read('results.json');assert d['complete'] and read('integrity.json')['complete']
    p=OUT.parent/'研究運用条件.txt';text=p.read_text(encoding='utf-8')
    assert '最新完了: quick_river_neighborhood100' not in text
    text=text.replace('最新完了: quick_sequential_candidates100','前回完了: quick_sequential_candidates100')
    m={c:r['models'][c+'_overlap'] for c in 'ABC'};e=r['primary_contrasts'];s=d['selected_actual_model']
    lines=['',
        '最新完了: quick_river_neighborhood100（2026-12-16）。A局所河追加なし、B対象牌の河枚数1特徴、C=B＋同色±1/±2の河枚数4特徴を、同じ3seedで9本学習。D/Eなど別手法の追加学習は行っていない。',
        '条件: 共通の履歴Transformer2000モデルを凍結し、同じ学習/開発各100独立対局・3200局面で小型補正だけ学習。140入力幅・32隠れ幅・4677パラメータ・初期重み・局面順序・上限25周・CE＋KL0.05・AdamW0.0005・batch128を共通化。A/B/Cの有効入力は40/41/45で、名目数は同じでも実効自由度は異なる。',
        f"評価: 過去使用{d['excluded_prior_games']}対局をID/XML内容で除外した新規200対局・{d['test_positions']}局面・{d['opponent_hands']}相手手牌。最終件数は事前固定。重み・Cの開発NLLによるseed選択を固定してから正解展開。",
        '配分: 各保存分布を期待一致最大化/期待枚数への二乗誤差最小化の2方式で評価。両方とも公開伏せ牌枚数と等しい予測枚数、0〜4枚、3人共有残枚数、表示閾値なし。新18評価と固定CNN3seed/基礎参照8評価の計26。',
        f"結果: 期待一致配分でA={m['A']['matches']['value']:.5f}枚、B={m['B']['matches']['value']:.5f}枚、C={m['C']['matches']['value']:.5f}枚。固定CNN={r['references']['cnn_overlap']['matches']['value']:.5f}枚。",
        f"周辺C−B={e['neighbors']['value']:+.5f}枚、3比較同時95%区間={e['neighbors']['simultaneous95']}。{d['primary_verdicts']['neighbors']}。対象牌B−A={e['center']['value']:+.5f}枚、同時区間={e['center']['simultaneous95']}。{d['primary_verdicts']['center']}。",
        f"Cの配分差={e['decoder']['value']:+.5f}枚、同時区間={e['decoder']['simultaneous95']}。{d['primary_verdicts']['decoder']}。Cの二乗誤差配分は{r['models']['C_squared']['matches']['value']:.5f}枚。同じ確率の配分変更なのでNLLは変わらない。",
        f"C−固定CNN={r['secondary_vs_cnn']['C']['value']:+.5f}枚、副次3比較同時区間={r['secondary_vs_cnn']['C']['simultaneous95']}。局所河の寄与を確認したことと、最高性能の更新を区別する。今回のA/B/CはCNNの最高性能を更新していない。",
        '研究上の位置付け: 追加D5個を対象牌1個/周辺4個に分解した結果、周辺情報の追加効果を確認。対象牌単独の追加効果は未確定。基本特徴/基礎モデルにも河情報があり、河を全く使わない比較ではない。全手牌完全一致はA/B/CとCNNで観測0件。',
        f"事前選択重み: models/C/{s['seed']}/saved_model、{s['epoch']}周目。単一C重みの一致枚数{r['selected_actual_model']['matches']['value']:.5f}枚。最終結果で選び直していない。推論手順・温度・マスク・配分はmodel_card.json。GUI/engine未導入。",
        f"時間: 追加学習9本合計{d['training_seconds']:.2f}秒、主処理{d['execution_seconds']:.2f}秒、準備・独立検証・要点作成まで{d['task_elapsed_seconds']:.2f}秒で60分以内。",
        '検証: 13確率・26配分結果からスコア、混同行列、層別成績、対局単位10000回bootstrap区間を再計算。両配分の再実行、同seedの初期重み一致、無効特徴の不変性、9モデルの重みとエクスポート一致を確認。全26評価で枚数制約違反0、相手実手牌は教師/採点だけ、非公開ツモは入力しない。正常完了。',
        '牌譜選択時の注意: 未対応/読取不能106候補を最終正解展開前に除外したログを選択時の注意.txtに保存。採用した最終200対局を性能に応じて差替え/除外していない。',
        f"GUI/engine・現行モデル・過去の研究ソース/重みは変更なし。次回の独立最終評価では今回を含む{d['next_excluded_games']}対局を除外する。",'']
    with p.open('w',encoding='utf-8') as f:f.write(text.rstrip()+'\n'+'\n'.join(lines));f.flush();os.fsync(f.fileno())
    print('Standing research handoff updated; next excluded games:',d['next_excluded_games'])
if __name__=='__main__':main()
