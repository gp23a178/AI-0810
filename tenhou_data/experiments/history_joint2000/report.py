"""Human-readable results and final integrity checks for this research only."""
from pathlib import Path
import os
import numpy as np
from common import OUT, VARIANTS, NAMES, read, save, sha, require_baseline


def run():
    require_baseline()
    result = read(OUT/'final_summary.json')
    data = read(OUT/'datasets.json')
    sets = [set(g['game_id'] for g in data[role]) for role in ('train', 'development', 'calibration', 'threshold', 'final')]
    assert sum(map(len, sets)) == len(set.union(*sets)) == 2700
    assert not set.union(*sets) & set(data['excluded_ids'])
    all_hashes = [g['xml_sha256'] for role in ('train', 'development', 'calibration', 'threshold', 'final') for g in data[role]]
    assert len(all_hashes) == len(set(all_hashes))
    tests = read(OUT/'tests_complete.json')
    assert tests['checkpoint_optimizer_and_rng_parity'] and tests['saved_model_public_signature_and_parity']
    for name in VARIANTS:
        complete = read(OUT/'models'/name/'complete.json')
        assert complete['weights_sha256'] == sha(OUT/'models'/name/'best.weights.h5')
    def fmt(metric, multiplier=1, digits=3):
        if metric['value'] is None: return '算出不可'
        low, high = metric['ci95']
        return f"{metric['value']*multiplier:.{digits}f} [{low*multiplier:.{digits}f}, {high*multiplier:.{digits}f}]"
    lines = ['打牌履歴と手牌生成を用いた新モデルの比較評価', '',
        'GUI/engine・現行のモデルは変更していない。新しい学習済みモデルは研究フォルダ内に保存。',
        f"過去使用{len(data['excluded_ids'])}対局を除外し、対局IDとXML内容ハッシュで重複を確認。",
        '学習2000対局、モデル選択200対局、確率補正100対局、警告閾値検討100対局、最終評価300対局。500対局モデルは2000対局の先頭500対局のみで学習・正規化。',
        'すべてのモデルを同一の最終局面・候補牌で比較。自分の打牌可能局面を対象とし、立直後のツモ切り・喰い替え禁止を考慮する。',
        '相手の実手牌・実フリテン状態は教師ラベルおよび答え合わせにのみ使用。相手のツモ牌はUNKNOWN。未来のイベントも入力しない。',
        '生成モデルはTransformer2層・幅64＋GRUによる3人分102牌種カウントの自己回帰。すべて0〜4枚を扱い、公開残枚数と伏せ牌枚数を常に守る。',
        '補助学習はシャンテン数・合法ロン牌・少なくとも1人が合法ロンできるか。狙う役の断定モデルやGUIへの危険牌表示は今回含まない。',
        '教師判定修正：捨て牌フリテン中の和了形牌を、別の見逃しとして重ねて記録すると鳴き後の合法ロンを誤って拒否する事例があった。新モデルでは独立したoracle.pyで修正。',
        '問題の学習対局に記録されたロン3件を全件再現。最終嶺上牌の打牌への河底ロン、上家のチー／ポンで通常の手番を迎えた後の打牌による同巡フリテン解除も、天鳳の記録に合わせて修正した。学習前に正解キャッシュをラベル版4へ更新。現行の予測コードは変更していない。',
        '', '数値の括弧は対局単位の20,000回クラスターブートストラップ95%区間。同じ対局内の局面・候補を独立標本とは扱わない。',
        '学習seedは各モデル1つ。区間は評価対局のばらつきであり、学習seedのばらつきや理論上限を表すものではない。0件など希少事例の区間が退化しても、未知のリスク0を保証しない。',
        '', '【全局面での手牌予測】',
        '一致枚数はmin(予測枚数,実枚数)の合計を相手1人あたりで平均。副露がある相手では伏せ牌数が13未満。',
        '全モデルで同じ「期待一致枚数を最大化する、牌数制約付きの配分」を使用。相手の正解手牌を渡さない推論結果のみから配分。',
        'NLLは0〜4枚の確率の対数損失で小さいほど良い。MAEは牌種別の期待枚数誤差で小さいほど良い。',
        '完全一致率は相手の伏せ牌すべてが一致した割合。高い0枚正解率だけで性能を判断しない。',
        '', 'モデル | 平均一致枚数 | 一致率% | 完全一致率% | NLL | MAE']
    for name, model in result['models'].items():
        lines.append(f"{model['name']} | {fmt(model['hand_matches'])} | {fmt(model['hand_match_fraction'],100,2)} | {fmt(model['complete_hand_accuracy'],100,2)} | {fmt(model['count_nll'],1,5)} | {fmt(model['count_mae'],1,5)}")
    lines.extend(['', '【現行モデルに対する同一対局での差】',
        '以下は対局ごとの平均一致枚数の差を平均した補助比較。上の全局面を合計した平均とは重みがわずかに異なる。'])
    for name, delta in result['paired_hand_differences'].items():
        lines.append(f"{NAMES[name]}: 全局面平均の差 {delta['pooled_difference']:+.4f}枚、対局単位の対応を保った95%区間 {delta['pooled_ci95']}。参考の対局平均差 {delta['game_mean_difference']:+.4f}枚、95%区間 {delta['ci95']}")
    lines.extend(['', '【局面別の手牌予測】', '巡目は自分の捨て牌数+1。実テンパイの区分は評価時の答え合わせだけに使う。'])
    for model in result['models'].values():
        for group, value in model['hand_strata'].items():
            lines.append(f"{model['name']} {group}: {value['hands']}手牌、一致枚数 {fmt(value['matches'])}、一致率% {fmt(value['match_fraction'],100,2)}")
    lines.extend(['', '【手牌候補の構造】',
        '各対局8局面までを結果に依存しない乱数で選び、全モデルで同じ局面を比較。1回128組を生成。',
        '立直者がいる場合は、立直者全員がテンパイとなる同時手牌を採用。4096提案までに128組集まらなければ不足を記録する。',
        '不足時の手牌一致評価は最初の128組を使う。条件付き警告は抑制する。128組に再複製して十分とみなす処理はしていない。',
        '手牌表示候補は生成された同時手牌の中から期待一致枚数が最大のものを選び、形を崩す再配分を避ける。',
        'モデル | 生成候補からの一致枚数 | 128有効組確保率% | 立直者の通常提案テンパイ率% | 生成処理秒'] )
    for model in result['models'].values():
        lines.append(f"{model['name']} | {fmt(model['structured_matches'])} | {fmt(model['structured_supported_fraction'],100,2)} | {fmt(model['raw_riichi_tenpai_fraction'],100,2)} | {fmt(model['structured_seconds'],1,4)}")
    lines.extend(['', '【合法ロン予測】',
        '役の有無、捨て牌フリテン、同巡・立直後フリテンを含む、今捨てると少なくとも1人が合法ロンできるかが正解。',
        '現行と補助学習なしモデルは128組の仮手牌からスコアを得る。補助学習モデルは合法ロンを直接学習した出力を使う。',
        '比較条件を揃えるため、全モデルのスコアを同一の独立100対局で確率補正する。現行モデルの補正も研究評価内だけであり、本番の危険度値は変更しない。',
        'Brierは確率と正解0/1の二乗誤差。NLLは正解に割り当てた確率の対数損失。ともに小さいほど良い。',
        'モデル | Brier | 合法ロンNLL | 平均1局面予測秒（単件推論＋必要なサンプル計算）'])
    for model in result['models'].values():
        lines.append(f"{model['name']} | {fmt(model['legal_ron_brier'],1,6)} | {fmt(model['legal_ron_nll'],1,6)} | {fmt(model['mean_prediction_seconds'],1,5)}")
    lines.extend(['', '【閾値検討100対局で固定した条件の最終結果】',
        '適格条件は的中率80%以上・警告100件以上・警告が20対局以上。適格なしの場合は100警告以上で最も的中率の高い診断条件を固定。',
        '最終結果を見てから閾値を変更しない。適格でなかった診断条件を導入推奨として扱わない。'])
    for model in result['models'].values():
        p = model['frozen_warning_policy']
        if not p:
            lines.append(model['name']+': 固定できる100警告以上の条件なし'); continue
        lines.extend([f"{model['name']}：閾値{p['threshold']}、開発時適格={model['warning_policy_qualified_on_development']}",
            f"警告{p['warnings']}、正しい警告TP={p['tp']}、誤警告FP={p['fp']}、見逃しFN={p['fn']}",
            f"的中率% {fmt(p['precision'],100,2)}、捕捉率% {fmt(p['recall'],100,2)}、警告局面率% {fmt(p['warning_fraction'],100,2)}、警告対局{p['warning_games']}/300"])
    lines.extend(['', '【事前指定した全閾値の最終比較】'])
    for model in result['models'].values():
        for p in model['warning_thresholds']:
            lines.append(f"{model['name']} 閾値={p['threshold']} 的中率%={fmt(p['precision'],100,2)} 捕捉率%={fmt(p['recall'],100,2)} 警告={p['warnings']} FP={p['fp']} FN={p['fn']} 警告局面率%={fmt(p['warning_fraction'],100,2)}")
    lines.extend(['', '【保存場所と再開】',
        'models/<モデルID>/best.weights.h5：学習済み重み', 'models/<モデルID>/saved_model：相手実手牌を入力に含めないTensorFlow推論モデル',
        'models/<モデルID>/state.jsonとcheckpoints：最適化状態・乱数状態を含む、途中再開用の保存',
        'protocol.json：学習・評価条件、ソースのハッシュ', 'datasets.json：固定した対局分割',
        'probability_calibration.json / model_selection.json：最終評価前に固定した補正・閾値',
        'final_summary.json：すべての指標と95%区間',
        '再開コマンド：venv/bin/python -B tenhou_data/experiments/history_joint2000/run.py',
        '今回の最終300対局も、次の研究で選択に利用した後は最終評価へ流用しない。'])
    target = OUT/'比較結果.txt'
    with target.open('w', encoding='utf-8') as f:
        f.write('\n'.join(lines)+'\n'); f.flush(); os.fsync(f.fileno())
    save(OUT/'completion.json', dict(complete=True, production_unchanged=True, datasets_disjoint=True,
        models={n: read(OUT/'models'/n/'complete.json') for n in VARIANTS}, final_games=300,
        report_sha256=sha(target), summary_sha256=sha(OUT/'final_summary.json')))
    print('Comparison complete:', target, flush=True)


if __name__ == '__main__': run()
