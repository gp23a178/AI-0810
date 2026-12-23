"""Descriptive turn analysis of frozen, already evaluated predictions. No fitting."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / 'tenhou_data/experiments/plain_river1000_20261222'
SEEDS = (2026121301, 2026121302, 2026121303)
NAMES = {'plain': '標準モデル', 'river': '研究モデル（周辺河特徴）'}
COLORS = {'plain': '#70849a', 'river': '#087e8b'}


def main():
    dependencies = {}

    def track(path):
        dependencies[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    p = SOURCE / 'cache/final'
    y = np.load(track(p / 'y.npy')).astype(int)
    games = np.load(track(p / 'game.npy'))
    e = np.load(track(p / 'events.npy'))
    sizes = y.sum(-1)
    assert np.array_equal(sizes, np.load(p / 'extra.npy')[:, :3])
    turns = np.stack([np.where((e[:, :, 0] == j) & (e[:, :, 1] == 3),
                               e[:, :, 5], 0).max(1) for j in (1, 2, 3)], 1)
    # Same turn definition as the source study's stratum_masks.
    bins = np.minimum(turns, 18)
    ng = len(np.unique(games))
    assert np.array_equal(np.unique(games), np.arange(ng))
    weights = np.random.default_rng(2026122201).multinomial(ng, [1 / ng] * ng, 10000)
    records, plotted = [], {}
    old = json.loads((SOURCE / 'results.json').read_text(encoding='utf-8'))
    for model in NAMES:
        matches = []
        for seed in SEEDS:
            with np.load(track(SOURCE / 'scores' / f'{model}_{seed}.npz')) as z:
                h = z['hands'].astype(int)
            assert h.shape == y.shape and np.array_equal(h.sum(-1), sizes)
            assert np.all((h >= 0) & (h <= 4))
            matches.append(np.minimum(h, y).sum(-1))
        match = np.mean(matches, axis=0)
        # Reproduce the published pooled endpoints before using new turn bins.
        assert np.isclose(match.mean(), old['models'][model]['matches']['value'])
        assert np.isclose(match.sum() / sizes.sum(), old['models'][model]['match_fraction']['value'])
        rows = []
        for turn in range(19):
            mask = bins == turn
            numer, denom, count = (np.zeros(ng) for _ in range(3))
            for gi in range(ng):
                use = mask & (games == gi)[:, None]
                numer[gi], denom[gi], count[gi] = match[use].sum(), sizes[use].sum(), use.sum()
            valid = count > 0
            game_rate = np.divide(numer, denom, out=np.zeros(ng), where=denom > 0)
            game_matches = np.divide(numer, count, out=np.zeros(ng), where=valid)
            boot_den = weights @ valid.astype(float)
            good = boot_den > 0
            rate_ci = np.percentile((weights @ game_rate)[good] / boot_den[good], [2.5, 97.5])
            match_ci = np.percentile((weights @ game_matches)[good] / boot_den[good], [2.5, 97.5])
            row = dict(model=model, turn=str(turn) if turn < 18 else '18+',
                       games=int(valid.sum()), opponent_hands=int(count.sum()),
                       accuracy=float(game_rate[valid].mean()), ci_low=float(rate_ci[0]), ci_high=float(rate_ci[1]),
                       matching_tiles=float(game_matches[valid].mean()),
                       matches_ci_low=float(match_ci[0]), matches_ci_high=float(match_ci[1]),
                       pooled_accuracy=float(numer.sum() / denom.sum()),
                       pooled_matching_tiles=float(numer.sum() / count.sum()))
            records.append(row)
            rows.append(row)
        plotted[model] = rows

    with (OUT / 'turn_accuracy.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    plt.rcParams.update({'font.family': 'Meiryo', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#26354a', 'text.color': '#26354a',
                         'xtick.color': '#526176', 'ytick.color': '#526176'})
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.5), sharex=True,
                             gridspec_kw={'height_ratios': [3, 2, 1.25]})
    fig.subplots_adjust(top=.87, bottom=.16, left=.09, right=.96, hspace=.18)
    fig.suptitle('相手の手牌予測は、巡目が進むとどれくらい当たる？',
                 x=.09, y=.975, ha='left', fontsize=21, fontweight='bold')
    fig.text(.09, .926, f'評価済み {ng} 試合・{len(y):,} 局面・{y.shape[0]*3:,} 相手手牌｜各試合の精度を計算し、試合間で等しく平均', fontsize=11)
    x = np.arange(19)
    for model, rows in plotted.items():
        color = COLORS[model]
        for ax, key, low, high in [(axes[0], 'accuracy', 'ci_low', 'ci_high'),
                                    (axes[1], 'matching_tiles', 'matches_ci_low', 'matches_ci_high')]:
            ax.plot(x, [r[key] for r in rows], color=color, marker='o', ms=4,
                    lw=2.2, label=NAMES[model])
            ax.fill_between(x, [r[low] for r in rows], [r[high] for r in rows], color=color, alpha=.13)
    axes[0].set_ylabel('伏せ牌の一致率')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc='upper left', frameon=False, ncol=2)
    axes[1].set_ylabel('平均一致枚数（枚）')
    axes[1].set_ylim(0, 9)
    rows = plotted['river']
    axes[2].bar(x, [r['opponent_hands'] for r in rows], color='#c4d6df', width=.7)
    axes[2].set_ylabel('評価手牌数')
    for i in (0, 5, 10, 15, 18):
        axes[2].annotate(f"{rows[i]['opponent_hands']:,}", (i, rows[i]['opponent_hands']),
                         xytext=(0, 4), textcoords='offset points', ha='center', fontsize=9)
    axes[2].set_ylim(0, 2050)
    axes[2].set_xticks(x, ['0'] + [str(i) for i in range(1, 18)] + ['18+'])
    axes[2].set_xlabel('相手の打牌回数（巡目の目安）　0＝まだ打牌なし ／ 18+＝18回以上')
    for ax in axes:
        ax.grid(axis='y', alpha=.17)
        ax.set_axisbelow(True)
        ax.set_xlim(-.5, 18.5)
    fig.text(.09, .095, '一致率＝牌種ごとの min（予測枚数, 実枚数）の合計 ÷ 実際の伏せ牌枚数。全手牌が完全一致する確率ではありません。', fontsize=9)
    fig.text(.09, .067, '帯：試合単位 bootstrap 10,000回による各点の95%信頼区間。3初期値の採点結果を平均（アンサンブルではありません）。', fontsize=9)
    fig.text(.09, .039, '各試合から抽出した局面の事後集計です。後半ほど対象試合・手牌の構成が変わり、同じ手牌の改善を追跡した曲線ではありません。', fontsize=9)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'turn_accuracy.{ext}', dpi=180, facecolor='white')
    plt.close(fig)
    summary = dict(source=str(SOURCE.relative_to(ROOT)), games=ng, positions=len(y),
                   opponent_hands=int(y.shape[0]*3), seeds=list(SEEDS),
                   aggregation='within-game matched tiles / true tiles, then equal-game mean; 3 seed scores averaged',
                   intervals='pointwise whole-game bootstrap 10000, conditional on observed seeds',
                   source_hashes=dependencies, rows=records)
    (OUT / 'analysis.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    text = ['# 巡目別の手牌予測精度', '',
            '既に評価済みの200試合の正解と保存済み予測を事後集計。追加学習・モデル選択は行っていません。',
            '標準と研究モデルは、事前学習なし・同じ1000試合で学習した全結合NNです。研究側は周辺河特徴を追加しています。', '',
            '## 読み方', '',
            '- 横軸は相手がその局で打牌した回数。局が変わると0に戻ります。副露による打牌も含むため、厳密なツモ回数とは異なります。',
            '- 各試合・各巡目で「一致枚数合計÷正解の伏せ牌枚数合計」を計算し、その巡目のデータがある試合を等しい重みで平均します。',
            '- 平均一致枚数も、各試合の平均を試合間で平均します。CSVには全手牌をまとめて重み付けする pooled 値も併記しています。',
            '- 同じ牌の重複枚数も評価し、赤5は通常5に含めます。実手牌と予測の伏せ牌枚数が全件一致することを確認済みです。',
            '- 信頼区間は試合単位bootstrapの各点95%区間で、曲線全体の同時区間や個別局面のばらつきではありません。',
            '- 3初期値は独立した試合数に数えず、採点結果を平均しています。',
            '- 保存データは各試合32局面の抽出で、配牌から終局までの全打牌を網羅しません。0も必ずしも配牌直後ではありません。',
            '- 18回は128手牌、19回は12手牌、20回は1手牌のため18+にまとめています。終盤は対象の構成変化にも注意してください。', '',
            '## 研究モデルの数値', '',
            '|相手の打牌回数|一致率|95%区間|平均一致枚数|試合数|評価手牌数|',
            '|---|---:|---:|---:|---:|---:|']
    for r in plotted['river']:
        text.append(f"|{r['turn']}|{r['accuracy']:.1%}|{r['ci_low']:.1%}～{r['ci_high']:.1%}|{r['matching_tiles']:.2f}|{r['games']}|{r['opponent_hands']:,}|")
    text += ['', '## 再現', '', '`python tenhou_data/reports/turn_accuracy_20261222/plot_turn_accuracy.py`', '',
             '元の全体一致枚数・全体一致割合を既存results.jsonと照合して一致を検証。元の実験フォルダは変更しません。']
    (OUT / 'README.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(json.dumps({r['turn']: {'accuracy': r['accuracy'], 'games': r['games'], 'hands': r['opponent_hands']} for r in plotted['river']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
