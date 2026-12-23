"""Single requested chart; pool sparse late positions into turn 17+."""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[2] / 'tenhou_data/experiments/plain_river1000_20261222'


def main():
    cache = SOURCE / 'cache/final'
    y, game, events = [np.load(cache / f'{k}.npy') for k in ('y', 'game', 'events')]
    sizes = y.sum(-1)
    turns = np.stack([np.where((events[:, :, 0] == seat) & (events[:, :, 1] == 3),
                               events[:, :, 5], 0).max(1) for seat in (1, 2, 3)], 1)
    scores = {}
    for model in ('plain', 'river'):
        seeds = []
        for seed in (2026121301, 2026121302, 2026121303):
            with np.load(SOURCE / 'scores' / f'{model}_{seed}.npz') as z:
                hands = z['hands'].astype(int)
            assert np.array_equal(hands.sum(-1), sizes)
            seeds.append(np.minimum(hands, y).sum(-1))
        scores[model] = np.mean(seeds, axis=0)

    def summarize(mask):
        groups = [mask & (game == gi)[:, None] for gi in np.unique(game)
                  if (mask & (game == gi)[:, None]).any()]
        return dict(hands=int(mask.sum()), games=len(groups),
                    mean_concealed_tiles=float(np.mean([sizes[g].mean() for g in groups])),
                    reduced_hand_fraction=float(np.mean([(sizes[g] < 13).mean() for g in groups])),
                    models={m: dict(matching_tiles=float(np.mean([score[g].mean() for g in groups])),
                                    match_fraction=float(np.mean([score[g].sum()/sizes[g].sum() for g in groups])))
                            for m, score in scores.items()})

    rows = [dict(turn=i, **summarize(turns == i if i < 17 else turns >= 17)) for i in range(18)]
    diagnostics = {label: summarize(mask) for label, mask in
                   [('16', turns == 16), ('17', turns == 17), ('18+', turns >= 18), ('17+', turns >= 17)]}
    (OUT / 'late_turn_diagnostics.json').write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUT / 'matching_tiles_simple.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['turn', 'games', 'opponent_hands', 'plain_matching_tiles', 'river_matching_tiles', 'mean_concealed_tiles'])
        for r in rows:
            writer.writerow([str(r['turn']) if r['turn'] < 17 else '17+', r['games'], r['hands'],
                             r['models']['plain']['matching_tiles'], r['models']['river']['matching_tiles'],
                             r['mean_concealed_tiles']])
    plt.rcParams.update({'font.family': 'Meiryo', 'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(13, 7.5))
    fig.subplots_adjust(left=.105, right=.96, top=.85, bottom=.26)
    ax.set_title('巡目ごとの平均一致枚数（200試合）', fontsize=20, pad=22)
    x = np.arange(18)
    for model, label, color, style, marker in [
        ('plain', '標準モデル', '#cc6b29', '--', 's'),
        ('river', '研究モデル', '#087e8b', '-', 'o')]:
        ax.plot(x, [r['models'][model]['matching_tiles'] for r in rows], label=label,
                color=color, linestyle=style, marker=marker, markersize=5, linewidth=2.3,
                markerfacecolor='white' if model == 'plain' else color, clip_on=False)
    ax.set_ylabel('平均一致枚数（枚）', fontsize=15, labelpad=15)
    ax.set_xlabel('局面（巡目）', fontsize=15, labelpad=14)
    ax.set_xticks(x, [f'{i}巡目' for i in range(17)] + ['17巡目以上'], rotation=35, ha='right')
    ax.set_xlim(0, 17)
    ax.set_ylim(4.5, 6.1)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.margins(x=0)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=False)
    fig.text(.105, .085, '巡目は相手の打牌回数。0巡目は相手の初打牌前で、全員の捨て牌がない状態とは限りません。', fontsize=10)
    fig.text(.105, .04, '各試合の平均を等しく平均。縦軸は4.5〜6.1枚に拡大。17巡目以上は423手牌をまとめて再集計。', fontsize=10)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'matching_tiles_simple.{ext}', dpi=170, facecolor='white')
    plt.close(fig)
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
