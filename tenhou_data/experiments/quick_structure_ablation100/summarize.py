"""Interpret the completed ablation without altering model selection or metrics."""
from pathlib import Path
import importlib.util

OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ablation_run',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,fsync,require_baseline


def main():
    c=read(OUT/'completion.json');r=read(OUT/'results.json');a=read(OUT/'integrity.json')
    assert c['complete'] and c['within_one_hour'] and a['complete']
    assert c['report_sha256']==sha(OUT/'比較結果.txt') and c['results_sha256']==sha(OUT/'results.json')
    def fmt(m):return f"{m['value']:+.5f} [{m['ci95'][0]:+.5f},{m['ci95'][1]:+.5f}]"
    def simultaneous(m):return '['+', '.join(f'{v:+.5f}' for v in m['simultaneous95'])+']'
    lines=['牌構造の内訳を切り分けた結果（2026-12-13）','',
        '3群の全組み合わせ8構成を、それぞれ3種類の乱数seedで学習し、24モデルを作成した。',
        '既存の履歴2000モデルを固定し、追加部分は全構成で同じ100対局・3200局面を使用。開発100対局で選択。',
        '過去使用4208対局を除外し、新しい100対局・3200局面・9600相手手牌で、24モデルと固定参照2モデルを比較。',
        'GUI/engine・現行モデル・過去の研究は変更していない。',
        f"学習合計 {c['training_seconds']:.2f}秒（約6分15秒）。プログラム実行全体 {c['elapsed_seconds']:.2f}秒（約11分6秒）。",
        'コード作成・追加検査はこの実行時間には含まない。今後も結果表示まで60分以内を維持する。','',
        '【結論】',
        '今回、手牌の平均一致枚数への寄与を確認できたのはV群（自分の手牌・相手の河・副露）だった。',
        'PとRは、6比較を考慮した区間が0を含み、この試験では寄与を確定できなかった。Rは3seedとも一致枚数を下げる方向だったが、統計的な結論は保留。',
        'V単独の3seed平均一致枚数は最も高かった。ただし前回の全部入り固定モデルに対する新たな上積みは確認できなかった。',
        '確率分布のNLLは、全部入りPRVの3seed平均が最も小さい。手牌配分後の一致枚数と、確率分布の誤差では順位が異なる。','',
        '【3群の定義】',
        'P（9特徴）: 元モデルが予測した隣牌の期待枚数・存在確率と、現在牌の2枚以上確率。相手の実手牌の枚数ではない。',
        'R（12特徴）: 同色内での隣接の有効性、未見枚数、未見枚数から計算した順子/対子の候補。',
        'Rの未見枚数は見えている牌を差し引いた数で、実際の山の牌種別枚数を使っているわけではない。',
        'V（15特徴）: 自分の手牌・相手の河・相手の副露について、現在の牌種と同色の±1/±2の枚数。',
        '相手の実手牌は教師と答え合わせだけに使用。相手のツモ牌・赤牌状態は入力から隠している。',
        '各構成は同じ基本40特徴、隠れ幅32、4677パラメータ、AdamW0.0005、CE＋KL0.05、最大25周、同じseed別初期値・局面順序を使用。','',
        '【構成ごとの結果】新構成は3seedの評価値の平均。確率を平均したアンサンブルではない。',
        '構成 | 平均一致枚数 [95%区間] | NLL [95%区間] | seed別一致枚数']
    for name,m in r['models'].items():lines.append(f"{name} {m['name']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {m['per_seed_matches']}")
    for name,m in r['references'].items():lines.append(f"固定参照 {name}（単一モデル） | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','【群の効果】',
        '平均限界効果: 他の2群の有無4通りそれぞれについて、その群を追加した差を平均した。',
        '全部入りでの寄与: PRVからその群だけ外した場合に失う一致枚数。正なら追加が有利。',
        '区間は同じ対局をすべての構成・seedで対応させた10000回ブートストラップ。',
        '3平均効果と3除去差の計6比較を考慮した同時95%区間を併記。実行した3seedに条件付けた区間で、未知のseedのばらつきすべてを表すものではない。']
    for group,values in r['group_effects'].items():
        for name,m in values.items():
            decision='寄与を確認' if m['simultaneous95'][0]>0 else ('低下を確認' if m['simultaneous95'][1]<0 else '効果は未確定')
            lines.append(f"{group} {name}: {fmt(m)}、同時95%区間 {simultaneous(m)}、{decision}、seed別 {m['per_seed_values']}")
    lines+=['','【前回最良との比較】',
        '今回の同一対局で再評価した前回の全部入り固定モデルは5.87750枚。過去の5.94719枚とは評価対局が異なる。',
        'V単独の3seed平均は5.88642枚。前回固定モデルとの差は+0.00892枚、個別95%区間[-0.00031,+0.01781]、8比較同時95%区間[-0.00353,+0.02114]。明確な上積みは未確認。',
        '3seed平均の全部入り再学習版PRVは5.88007枚で、前回固定との差+0.00257枚の95%区間は0を含む。',
        '開発NLLで事前選択した具体的な重みはPRV / 2026121302。これは3seed平均を出す仮想モデルではなく、1つの学習済みモデル。']
    selected=r['selected_actual_model'];lines.append(str(selected))
    lines+=['選択された単一重みは5.88833枚、前回固定との差+0.01083枚 [95%区間 +0.00271,+0.01865]。',
        'ただし特徴構成は前回と同じ全部入りであり、この差は新しい特徴の追加効果とは扱わない。seed・再学習と開発データによる重み選択を含む結果。',
        '最終評価を見てV単独の重みを選び直す変更はしていない。V単独が有望という観察は次の独立検証の候補とする。','',
        '【次の研究候補】',
        'Vを「自分の手牌5特徴」「相手の河5特徴」「相手の副露5特徴」に分け、同じ100対局・時間上限で何が効いたかを検証する。',
        '今回のRはNLLを改善する一方、一致枚数では下向きだったため、評価指標を混同しない。手牌表示の選択基準を変える場合は、次の実験で開発データだけを用い、最終評価前に固定する。',
        '今回の最終100対局も使用済みとなる。次の最終候補からは過去分と合わせ4308対局を除外する。','',
        '【範囲と記録】',
        '高段者の四人麻雀牌譜、自分の打牌可能局面での評価。学習100対局・3seedの短時間条件で、理論上限や別の学習設定・別の対局集団の結果を保証しない。',
        '0〜4枚の確率と共通の制約付き手牌配分を比較した。元の自己回帰生成器は固定で、放銃警告・役の意図・GUIでの動作は今回未検証。',
        '比較結果.txt / results.json: 全構成・seedの比較と効果の区間。',
        'model_selection.json: 最終評価前の重み選択。選択モデルはmodels/PRV/2026121302/saved_model。',
        'models/V/<seed>/saved_model: V単独の各重み。どのseedを運用に採用するかは最終成績から選び直していない。',
        'integrity.json / verify.py: 分割、0〜4枚、公開入力、牌数制約、seed平均と検証件数、効果計算、保存モデルの確認。',
        'run.pyは完了済みなら再学習しない。次の研究は新しいフォルダと条件・期限を用意する。']
    target=OUT/'結果の要点.txt';target.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(target)
    require_baseline()
    save(OUT/'delivery.json',dict(complete=True,within_one_hour=True,trained_models=c['trained_models'],
        evaluated_prediction_sets=c['trained_models']+2,seeds=c['seeds'],training_seconds=c['training_seconds'],execution_seconds=c['elapsed_seconds'],
        primary_positive_group='V',selected_actual_model=r['selected_on_development'],
        report_sha256=sha(OUT/'比較結果.txt'),results_sha256=sha(OUT/'results.json'),
        integrity_sha256=sha(OUT/'integrity.json'),interpretation_sha256=sha(target),production_unchanged=True,previous_studies_unchanged=True))
    print('Interpretation saved',target,flush=True)


if __name__=='__main__':main()
