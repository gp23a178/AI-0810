"""Aggregate paired game results without fitting or changing any forecast."""
import json
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from prepare import atomic_json, model_hashes

LABELS = {
    'deployed_mse39': '現行導入39対局MSE・平均値補正・旧配分',
    'mse200': '200対局MSE・平均値補正・旧配分',
    'ce_mean_corrected': '200対局分布・平均値補正・旧配分',
    'ce_raw_squared': '200対局分布・補正なし・旧配分',
    'ce_raw_overlap': '200対局分布・補正なし・一致枚数最大化',
    'cal_squared': '全5クラス確率補正・旧配分',
    'cal_overlap': '全5クラス確率補正・一致枚数最大化（新）',
}
FORECASTS = dict(deployed_mse39='mse39', mse200='mse200', ce_mean_corrected='ce_corrected',
                 ce_raw_squared='ce_raw', ce_raw_overlap='ce_raw',
                 cal_squared='calibrated', cal_overlap='calibrated')


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    return value


def sum_stats(records):
    first = records[0]
    if isinstance(first, dict):
        assert all(r.keys() == first.keys() for r in records)
        return {k: sum_stats([r[k] for r in records]) for k in first}
    if isinstance(first, list): return np.asarray(records).sum(axis=0)
    return sum(records)


def divide(a, b):
    return float(a / b) if b else 0.


def confusion(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    actual, predicted, correct = matrix.sum(1), matrix.sum(0), np.diag(matrix)
    classes = []
    for k in range(5):
        precision, recall = divide(correct[k], predicted[k]), divide(correct[k], actual[k])
        classes.append(dict(count=k, actual=int(actual[k]), predicted=int(predicted[k]),
                            correct=int(correct[k]), precision=precision, recall=recall,
                            f1=divide(2 * precision * recall, precision + recall)))
    return dict(matrix=matrix, accuracy=divide(correct.sum(), matrix.sum()),
                macro_f1=float(np.mean([c['f1'] for c in classes])), per_count=classes)


def point_summary(s):
    return dict(mae=divide(s['absolute'], s['n']), mse=divide(s['squared'], s['n']),
                presence_f1=divide(2*s['tp'], 2*s['tp']+s['fp']+s['fn']),
                presence_precision=divide(s['tp'], s['tp']+s['fp']),
                presence_recall=divide(s['tp'], s['tp']+s['fn']),
                mean_expected_total=divide(s['predicted_total'], s['targets']),
                mean_actual_total=divide(s['actual_total'], s['targets']),
                targets=s['targets'], tile_entries=s['n'])


def alloc_summary(s):
    c = confusion(s['matrix'])
    matrix = np.asarray(s['matrix'])
    return dict(mean_matched=divide(s['matched'], s['targets']),
                matched_fraction=divide(s['matched'], s['actual_tiles']),
                display_precision=divide(s['hits'], s['shown']),
                display_mean_tiles=divide(s['shown'], s['targets']),
                targets=s['targets'], matches=s['matched'], display_hits=s['hits'], display_shown=s['shown'],
                exact_count=c, two_plus_precision=divide(matrix[2:, 2:].sum(), matrix[:, 2:].sum()),
                two_plus_recall=divide(matrix[2:, 2:].sum(), matrix[2:, :].sum()))


def native_summary(s):
    bins = np.asarray(s['tail_bins'])
    n = s['n']
    reliability = []
    for k in range(4):
        counts, probability, actual = bins[k].T
        ece = np.abs(probability-actual).sum()/n
        reliability.append(dict(at_least=k+1, ece=float(ece), count=counts,
                                predicted_probability_sum=probability, actual_positive=actual))
    support = np.asarray(s['actual_counts'])
    return dict(nll=s['nll_sum']/n, brier=s['brier_sum']/n, tile_entries=n,
                exact_count=confusion(s['matrix']),
                predicted_class_frequency=np.asarray(s['predicted_mass'])/n,
                actual_class_frequency=support/n,
                class_conditional_nll=np.asarray(s['class_nll_sum'])/np.maximum(support, 1),
                tail_reliability=reliability)


def main():
    selection = json.loads((OUT/'selection.json').read_text())
    completed = json.loads((OUT/'completed.json').read_text())
    assert completed['games'] == 100 and model_hashes() == selection['frozen_model_hashes']
    records = [json.loads((OUT/'per_game'/f"{g['game_id']}.json").read_text()) for g in selection['games']]
    assert len({r['game_id'] for r in records}) == 100
    assert all(r['config_hash'] == completed['config_hash'] for r in records)
    assert all(len(r['evaluation_case_indices']) == len(set(r['evaluation_case_indices'])) == 128 for r in records)
    assert sum(r['positions'] for r in records) == completed['positions']
    point = sum_stats([r['point'] for r in records])
    allocation = sum_stats([r['allocated'] for r in records])
    native = sum_stats([r['native'] for r in records])
    points = {name: {group: point_summary(s) for group, s in groups.items()} for name, groups in point.items()}
    allocations = {name: {group: alloc_summary(s) for group, s in groups.items()} for name, groups in allocation.items()}
    natives = {name: native_summary(s) for name, s in native.items()}
    for groups in allocation.values():
        assert groups['all']['targets'] == 12800 * 3
        assert groups['all']['matrix'].sum() == 12800 * 3 * 34
        for split in [('river_0_5', 'river_6_11', 'river_12_plus'), ('closed', 'open'), ('riichi', 'not_riichi')]:
            assert sum(groups[k]['targets'] for k in split) == groups['all']['targets']
            np.testing.assert_array_equal(sum(groups[k]['matrix'] for k in split), groups['all']['matrix'])
    for s in native.values():
        assert s['n'] == completed['positions'] * 12 * 34
        assert np.asarray(s['matrix']).sum() == s['n']
        np.testing.assert_allclose(np.asarray(s['predicted_mass']).sum(), s['n'], rtol=1e-6)
    rng = np.random.default_rng(42)
    sample = rng.integers(0, 100, (20000, 100))
    source_names = sorted({g['source_player'] for g in selection['games']})
    player_index = np.array([source_names.index(g['source_player']) for g in selection['games']])
    clusters = rng.integers(0, len(source_names), (20000, len(source_names)))
    comparisons = {}
    for baseline in LABELS:
        if baseline == 'cal_overlap': continue
        values = np.array([r['allocated']['cal_overlap']['all']['matched']/384 -
                           r['allocated'][baseline]['all']['matched']/384 for r in records])
        cluster_sum = np.bincount(player_index, weights=values)
        cluster_n = np.bincount(player_index)
        cluster_delta = cluster_sum[clusters].sum(1)/cluster_n[clusters].sum(1)
        comparisons[baseline] = dict(mean_delta=float(values.mean()),
             game_bootstrap_95pct=np.quantile(values[sample].mean(1), [.025, .975]),
             source_player_cluster_bootstrap_95pct=np.quantile(cluster_delta, [.025, .975]),
             games_improved=int((values>0).sum()), games_tied=int((values==0).sum()),
             games_worse=int((values<0).sum()))
    slice_comparisons = {}
    for baseline in ['ce_raw_overlap', 'mse200']:
        slice_comparisons[baseline] = {}
        for group in allocation['cal_overlap']:
            denominator = np.array([r['allocated']['cal_overlap'][group]['targets'] for r in records])
            difference = np.array([r['allocated']['cal_overlap'][group]['matched'] -
                                   r['allocated'][baseline][group]['matched'] for r in records])
            bootstrap_denominator = denominator[sample].sum(1)
            valid = bootstrap_denominator > 0
            draws = difference[sample].sum(1)[valid]/bootstrap_denominator[valid]
            slice_comparisons[baseline][group] = dict(
                mean_delta=divide(difference.sum(), denominator.sum()),
                game_bootstrap_95pct=np.quantile(draws, [.025, .975]),
                targets=int(denominator.sum()), exploratory=True)
    result = dict(completed=completed, labels=LABELS, point_metrics=points, allocation_metrics=allocations,
                  native_probability_metrics=natives, paired_new_minus_control=comparisons,
                  slice_paired_new_minus_control=slice_comparisons,
                  game_metrics=[dict(game_id=r['game_id'], positions=r['positions'],
                      allocated={k: alloc_summary(v['all']) for k, v in r['allocated'].items()},
                      point={k: point_summary(v['all']) for k, v in r['point'].items()}) for r in records])
    atomic_json(OUT/'comparison.json', plain(result))
    lines = ['archive未使用100対局・保存済みモデルの比較検証', '',
        f"評価: {completed['positions']:,}局面、{completed['positions']*12:,}対象行。配分評価は各対局128観測、計12,800観測・38,400人分。",
        f"過去の学習・評価等で使用済みの{len(selection['excluded_game_ids'])}対局を除外。選択seed20261203、観測抽出seed4242＋対局ID。",
        '対象者九段時50対局・十段時50対局、同卓全員七段以上、対象者ごと最大4対局。29アーカイブ対象者。',
        '対局IDと選択100件内の牌譜payload重複なし。学習と同じ選手は含み、選手未知の性能は測っていない。',
        '抽出は予測前に固定。再学習・補正再推定・閾値調整なし。表示期待枚数閾値0.35、保有判定閾値0.5。',
        '特徴量390・公開局面v2・赤牌統合・残り牌制約は既存評価と同じ。配分と表示の定義も同じ。',
        '全100対局のモデルファイルSHA256不変を検証。旧8対局の結果ファイルも上書きしていない。',
        '', '配分・表示（全方式が同じ12,800観測）',
        '方式 / 平均一致枚数 / 表示的中率 / 平均表示枚数 / 枚数完全一致率']
    for name, label in LABELS.items():
        m = allocations[name]['all']
        lines.append(f"{label} / {m['mean_matched']:.9f} / {m['display_precision']:.9f} / {m['display_mean_tiles']:.6f} / {m['exact_count']['accuracy']:.9f}")
    lines += ['', '期待枚数（全104,420局面）', '方式 / MAE / MSE / 保有F1 / 期待合計枚数 / 実際合計枚数']
    for name in ['deployed_mse39', 'mse200', 'ce_mean_corrected', 'ce_raw_overlap', 'cal_overlap']:
        m = points[FORECASTS[name]]['all']
        lines.append(f"{LABELS[name]} / {m['mae']:.9f} / {m['mse']:.9f} / {m['presence_f1']:.9f} / {m['mean_expected_total']:.6f} / {m['mean_actual_total']:.6f}")
    lines += ['', '新モデル−比較対象: 平均一致枚数差・対局単位bootstrap95%区間・対象者cluster区間（参考）']
    for name, c in comparisons.items():
        lines.append(f"{LABELS[name]} / {c['mean_delta']:+.9f} / {c['game_bootstrap_95pct'].tolist()} / {c['source_player_cluster_bootstrap_95pct'].tolist()} / 改善{c['games_improved']}同点{c['games_tied']}悪化{c['games_worse']}")
    lines += ['', '確率分布の成績（生の確率・全局面）']
    for name, s in natives.items():
        lines.append(f"{name}: NLL={s['nll']:.9f}, Brier={s['brier']:.9f}, 最頻値の正解率={s['exact_count']['accuracy']:.9f}")
        lines.append('枚数 / 正解頻度 / 平均予測確率 / 正解クラス条件付きNLL')
        for k in range(5):
            lines.append(f"{k} / {s['actual_class_frequency'][k]:.9f} / {s['predicted_class_frequency'][k]:.9f} / {s['class_conditional_nll'][k]:.9f}")
    lines += ['', '配分後の0〜4枚別成績: 実数 / 予想回数 / 完全一致数 / precision / recall']
    for name in ['ce_raw_overlap', 'cal_overlap', 'mse200']:
        lines.append(LABELS[name])
        for c in allocations[name]['all']['exact_count']['per_count']:
            lines.append(f"{c['count']} / {c['actual']} / {c['predicted']} / {c['correct']} / {c['precision']:.9f} / {c['recall']:.9f}")
    lines += ['', '局面別（対象者の河の現存枚数は進行度の代理指標、打牌順序ではない）',
              '群 / 対象人数 / 前回分布の一致枚数 / 新モデルの一致枚数 / MSE200の一致枚数 / 新モデルMAE']
    for group in allocation['cal_overlap']:
        s = allocations['cal_overlap'][group]
        lines.append(f"{group} / {s['targets']} / {allocations['ce_raw_overlap'][group]['mean_matched']:.9f} / {s['mean_matched']:.9f} / {allocations['mse200'][group]['mean_matched']:.9f} / {points['calibrated'][group]['mae']:.9f}")
    lines += ['', '局面別の新モデル−対照差と対局bootstrap参考95%区間（探索的・多重比較補正なし）']
    for baseline, groups in slice_comparisons.items():
        for group, value in groups.items():
            lines.append(f"{LABELS[baseline]} / {group} / {value['mean_delta']:+.9f} / {value['game_bootstrap_95pct'].tolist()}")
    lines += ['', '注意:',
        '新100対局は過去208対局とは非重複だが、同一選手・同一アーカイブの相関は残る。対局bootstrapと対象者cluster bootstrapは近似的な参考区間。',
        '対象者は選手全員を独立clusterに分けるものではない。同卓者の再登場などを完全には制御していない。',
        '高段位・アーカイブ対象者・過去年代の条件付き評価であり、一般卓や実GUI対局への汎化は別途確認が必要。',
        '複数方式・群別比較の区間は多重比較補正なし。主比較は全5クラス補正＋最大化と補正なし分布＋最大化。',
        '配分評価は抽出観測、確率/期待枚数は全局面。配分評価の対局重みは等しく、期待枚数全体は局面数で重み付け。',
        '改善策の検討後、この100対局は今後の開発用評価に扱い、次の最終判定用対局を別途温存する。',
        'GUI/engine・既定モデルの切り替えなし。新モデル学習も行っていない。', '',
        '再実行: python tenhou_data/experiments/archive_holdout_100/prepare.py',
        'python tenhou_data/experiments/archive_holdout_100/compare.py',
        'python tenhou_data/experiments/archive_holdout_100/summarize.py']
    (OUT/'comparison_report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
