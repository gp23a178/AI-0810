"""Summarize matched context-calibration comparisons with game-level uncertainty."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from prepare import atomic_json, CONTEXT_NAME, CONTROL_NAME
from pifw_tehai_yosoku import model_path
spec = importlib.util.spec_from_file_location('archive_summary_metrics', ROOT/'tenhou_data/experiments/archive_holdout_100/summarize.py')
helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)

LABELS = dict(mse39='現行39対局MSE', mse200='200対局MSE＋平均値補正',
    ce_mean_corrected='分布＋平均値補正・旧配分', raw_overlap='分布・補正なし＋一致枚数最大化',
    previous_cal_overlap='前回・全5クラス補正＋一致枚数最大化（補正200・基本NNと同じ対局）',
    six_independent_overlap='対照・6信号補正＋一致枚数最大化（独立補正100）',
    context_overlap='新・局面条件付き全5クラス補正＋一致枚数最大化（独立補正100）',
    context_squared='新・局面条件付き全5クラス補正＋旧配分')
FORECAST = dict(mse39='mse39', mse200='mse200', ce_mean_corrected='ce_corrected', raw_overlap='raw',
                previous_cal_overlap='previous', six_independent_overlap='six', context_overlap='context', context_squared='context')


def summarize(role):
    directory = OUT/role
    records = [json.loads(p.read_text()) for p in sorted((directory/'per_game').glob('*.json'))]
    assert len(records) == len({r['game_id'] for r in records}) == 100
    config = json.loads((directory/'evaluation_config.json').read_text())
    assert all(r['config_hash'] == config['hash'] and len(r['evaluation_case_indices']) == 128 for r in records)
    raw_alloc = helper.sum_stats([r['allocated'] for r in records])
    raw_point = helper.sum_stats([r['point'] for r in records])
    raw_native = helper.sum_stats([r['native'] for r in records])
    allocation = {n: {g: helper.alloc_summary(s) for g, s in groups.items()} for n, groups in raw_alloc.items()}
    point = {n: {g: helper.point_summary(s) for g, s in groups.items()} for n, groups in raw_point.items()}
    native = {n: helper.native_summary(s) for n, s in raw_native.items()}
    for n, groups in raw_alloc.items():
        assert groups['all']['targets'] == 38400
        assert groups['all']['matrix'].sum() == 1305600
        for split in [('river_0_5', 'river_6_11', 'river_12_plus'), ('closed', 'open'), ('riichi', 'not_riichi')]:
            np.testing.assert_array_equal(sum(groups[k]['matrix'] for k in split), groups['all']['matrix'])
    positions = sum(r['positions'] for r in records)
    for s in native.values(): assert s['tile_entries'] == positions*12*34
    rng = np.random.default_rng(42)
    sampled = rng.integers(0, 100, (20000, 100))
    comparisons = {}
    selection_path = OUT/'selection.json' if role=='final' else ROOT/'tenhou_data/experiments/archive_holdout_100/selection.json'
    selection = json.loads(selection_path.read_text())
    metadata = selection['final_test_games'] if role=='final' else selection['games']
    by_id = {g['game_id']: g['source_player'] for g in metadata}
    sources = sorted(set(by_id.values()))
    source_index = np.array([sources.index(by_id[r['game_id']]) for r in records])
    clusters = rng.integers(0, len(sources), (20000, len(sources)))
    for baseline in LABELS:
        if baseline == 'context_overlap': continue
        comparisons[baseline] = {}
        for group in raw_alloc['context_overlap']:
            denominator = np.array([r['allocated']['context_overlap'][group]['targets'] for r in records])
            numerator = np.array([r['allocated']['context_overlap'][group]['matched']-
                                  r['allocated'][baseline][group]['matched'] for r in records])
            den = denominator[sampled].sum(1)
            valid = den > 0
            intervals = np.quantile(numerator[sampled].sum(1)[valid]/den[valid], [.025, .975])
            differences = numerator[denominator > 0]/denominator[denominator > 0]
            comparisons[baseline][group] = dict(mean_delta=float(numerator.sum()/max(1, denominator.sum())),
                game_bootstrap_95pct=intervals, games_improved=int((differences > 0).sum()),
                games_tied=int((differences == 0).sum()), games_worse=int((differences < 0).sum()),
                targets=int(denominator.sum()))
            if group == 'all':
                totals = np.bincount(source_index, weights=numerator)
                sizes = np.bincount(source_index, weights=denominator)
                cluster_draws = totals[clusters].sum(1)/sizes[clusters].sum(1)
                comparisons[baseline][group]['source_player_cluster_bootstrap_95pct'] = np.quantile(cluster_draws, [.025,.975])
    result = helper.plain(dict(role=role, games=100, positions=positions, allocation_cases=12800,
        allocation_metrics=allocation, point_metrics=point, native_probability_metrics=native,
        paired_context_minus_control=comparisons,
        model_hashes=config['model_hashes'], labels=LABELS,
        game_metrics=[dict(game_id=r['game_id'], allocated={k: helper.alloc_summary(v['all']) for k, v in r['allocated'].items()}) for r in records]))
    atomic_json(directory/'comparison.json', result)
    return result


def main():
    final, development = summarize('final'), summarize('development')
    train = json.loads((OUT/'training_completed.json').read_text())
    selection = json.loads((OUT/'selection.json').read_text())
    lines = ['局面条件付き全5クラス確率補正モデルの比較', '',
        f'新モデル: {CONTEXT_NAME}', f'同条件の対照モデル: {CONTROL_NAME}',
        '', '主要結果（新規の最終評価100対局）',
        f"平均一致枚数: 前回補正 {final['allocation_metrics']['previous_cal_overlap']['all']['mean_matched']:.6f} → 新モデル {final['allocation_metrics']['context_overlap']['all']['mean_matched']:.6f}。",
        f"条件追加のみの比較: 同じ独立100対局で学習した6信号対照との差 {final['paired_context_minus_control']['six_independent_overlap']['all']['mean_delta']:+.6f}枚、参考95%区間 {final['paired_context_minus_control']['six_independent_overlap']['all']['game_bootstrap_95pct']}。",
        f"分布NLL: 前回 {final['native_probability_metrics']['previous']['nll']:.6f} → 新 {final['native_probability_metrics']['context']['nll']:.6f}。",
        f"2枚の完全一致再現率: 前回 {final['allocation_metrics']['previous_cal_overlap']['all']['exact_count']['per_count'][2]['recall']*100:.4f}% → 新 {final['allocation_metrics']['context_overlap']['all']['exact_count']['per_count'][2]['recall']*100:.4f}%。ここは改善していない。",
        f"新モデルの最終配分の3枚予想 {final['allocation_metrics']['context_overlap']['all']['exact_count']['per_count'][3]['predicted']}件、4枚予想 {final['allocation_metrics']['context_overlap']['all']['exact_count']['per_count'][4]['predicted']}件。全5クラス確率を出力できることと、希少枚数を正しく選べることは別であり、課題は残る。",
        f"保有判定F1: 前回 {final['point_metrics']['previous']['all']['presence_f1']:.6f} → 新 {final['point_metrics']['context']['all']['presence_f1']:.6f}。全指標での改善ではない。", '',
        '基本NNは既存200対局の0〜4枚分布モデルを固定。別の100対局で補正器のみを学習。',
        '条件付き補正196パラメータ、6信号対照28パラメータ。元の6信号＋6条件＋36相互作用。',
        '条件: 立直、副露数、伏せ牌枚数、河の現存枚数、残り牌総数、河12枚以上フラグ。打牌順序や手出し区別は追加していない。',
        '0枚を基準logitとする1〜4枚の調整とsoftmax正規化で全5クラスを補正。不可能枚数は確率0。期待枚数と配分に同じ分布を使用。',
        f"補正学習: 100対局・{train['calibration_target_rows']//12:,}局面・{train['calibration_target_rows']:,}対象行。12epoch、batch128、Adam0.001、L2=0.00001、seed42。",
        '2つの補正器は同一バッチで独立の交差エントロピーを最適化。共有するのは固定NNと入力で、補正器の学習パラメータは共有しない。',
        '対照の更新と単独学習の更新が一致すること、固定入力キャッシュと全体モデル計算の更新が一致することをテスト。',
        f"過去使用済み{len(selection['excluded_game_ids'])}対局、補正100対局、最終評価100対局は対局ID単位で分離。各新規セットは九段時50・十段時50、同卓全員七段以上。",
        'モデル選択は最終epoch12で固定。評価を見たハイパーパラメータ変更・早期終了なし。',
        '基本NNの学習対局数は200のまま、補正を含めた学習対局の合計は300。旧補正は基本NNと同じ200対局、新補正と対照は独立100対局なので、旧補正との差には補正データの変更も含まれる。',
        '局面条件だけの効果は、新モデルと今回同時学習した6信号対照の差で判断する。',
        'GUI/engine・既定モデルは変更していない。新モデル名は保存後も既定に設定していない。', '']
    for result, title in [(final, '新しい未使用100対局（最終確認）'), (development, '前回と同じ100対局（開発用、観測も同じ）')]:
        a, p, native = result['allocation_metrics'], result['point_metrics'], result['native_probability_metrics']
        lines += [title, f"全{result['positions']:,}局面で期待枚数と分布を評価。配分は各対局128、計12,800観測。表示閾値0.35、保有判定0.5。",
            '方式 / 平均一致枚数 / 表示的中率 / 平均表示枚数 / MAE / MSE / 保有F1']
        for name, label in LABELS.items():
            m, q = a[name]['all'], p[FORECAST[name]]['all']
            lines.append(f"{label} / {m['mean_matched']:.9f} / {m['display_precision']:.9f} / {m['display_mean_tiles']:.6f} / {q['mae']:.9f} / {q['mse']:.9f} / {q['presence_f1']:.9f}")
        lines += ['', '新モデル−対照: 全体平均一致枚数差 / 対局bootstrap参考95%区間 / 改善・同点・悪化対局数']
        for name in ['previous_cal_overlap', 'six_independent_overlap', 'mse200']:
            c = result['paired_context_minus_control'][name]['all']
            lines.append(f"{LABELS[name]} / {c['mean_delta']:+.9f} / {c['game_bootstrap_95pct']} / {c['games_improved']},{c['games_tied']},{c['games_worse']} / 対象者cluster参考区間 {c['source_player_cluster_bootstrap_95pct']}")
        lines += ['', '局面別平均一致枚数 / 従来MSE200 / 前回補正 / 独立6信号対照 / 新条件付き補正']
        for group in a['context_overlap']:
            lines.append(group+' / '+' / '.join(f"{a[name][group]['mean_matched']:.9f}" for name in ['mse200','previous_cal_overlap','six_independent_overlap','context_overlap']))
        lines += ['', '新モデル−独立6信号対照: 群別差と参考95%区間（探索的・多重比較補正なし）']
        for group, c in result['paired_context_minus_control']['six_independent_overlap'].items():
            lines.append(f"{group} / {c['mean_delta']:+.9f} / {c['game_bootstrap_95pct']} / 対象{c['targets']}")
        lines += ['', '確率分布NLL / Brier（全局面、小さいほど良い）']
        for name in ['raw', 'previous', 'six', 'context']:
            lines.append(f"{name} / {native[name]['nll']:.9f} / {native[name]['brier']:.9f}")
        lines += ['', '配分後の0〜4枚別成績: 枚数 / 正解数 / 予想数 / 完全一致数 / precision / recall']
        for name in ['previous_cal_overlap', 'six_independent_overlap', 'context_overlap']:
            lines.append(LABELS[name])
            for c in a[name]['all']['exact_count']['per_count']:
                lines.append(f"{c['count']} / {c['actual']} / {c['predicted']} / {c['correct']} / {c['precision']:.9f} / {c['recall']:.9f}")
        lines.append('')
    c = final['paired_context_minus_control']['six_independent_overlap']['all']
    lines += ['結論の読み方',
        f"条件追加のみの主比較: 平均一致枚数差 {c['mean_delta']:+.9f}、参考95%区間 {c['game_bootstrap_95pct']}。",
        '数値が改善でも全枚数・全局面での改善を意味しない。3・4枚の成績と局面別成績も確認する。',
        '最終評価100対局は新規だが、同じ選手を含む。選手未知の性能や一般卓への汎化は測定していない。',
        '対局単位bootstrapは近似的な参考区間であり、同一選手・同卓者の再登場などの相関は残る。',
        '前回100対局は、既存モデルの保存済み結果を再利用し、新2モデルだけを同じ観測で追加評価した。',
        'この結果を見て次の方式を選ぶ場合は、今回の最終評価100対局も今後は開発用評価として扱い、次の最終判定用対局を別途確保する。', '',
        '中断と修正:',
        '利用制限後も学習は12epochまで完了していた。学習済みモデルを再利用して評価を実行した。',
        '元の評価8対局の局面数がモデル情報に残っていたため、新しい最終評価100対局の106632局面・1279584対象行へ修正。予測用の重みは変更していない。',
        '評価中のWSL再起動で空になった19件の評価JSONはwsl_restart_recoveryへ.invalidとして退避し、正常な結果を保持して再計算。以後の保存はファイルとディレクトリのfsyncを実施。',
        '全200件の正式結果を検証し、前回の破損記録は集計に含めていない。19件のテスト、公開JSON推論、モデルの不変性・分割の非重複を確認。', '',
        '再実行:', 'python tenhou_data/experiments/context_calibration_base200_cal100/prepare.py',
        'python tenhou_data/experiments/context_calibration_base200_cal100/cache_inputs.py',
        'python tenhou_data/experiments/context_calibration_base200_cal100/train.py',
        'python tenhou_data/experiments/context_calibration_base200_cal100/cache_final.py',
        'python tenhou_data/experiments/context_calibration_base200_cal100/evaluate.py --role final',
        'python tenhou_data/experiments/context_calibration_base200_cal100/evaluate.py --role development',
        'python tenhou_data/experiments/context_calibration_base200_cal100/summarize.py']
    (OUT/'comparison_report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    for name, policy in [(CONTEXT_NAME, 'context_overlap'), (CONTROL_NAME, 'six_independent_overlap')]:
        atomic_json(model_path(name)/'independent_final_evaluation.json', dict(test_games=100,
            test_positions=final['positions'], allocation_cases=12800, allocation=final['allocation_metrics'][policy],
            point=final['point_metrics'][FORECAST[policy]], probability=final['native_probability_metrics'][FORECAST[policy]]))
    atomic_json(OUT/'evaluation_completed.json', dict(final_games=100, development_games=100,
        model_fit_after_test=False, conditional_model=CONTEXT_NAME, matched_control=CONTROL_NAME))
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
