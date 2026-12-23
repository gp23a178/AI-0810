"""Readable matched-tile graph and an audit of the zero-discard endpoint."""
from pathlib import Path
from functools import lru_cache
from math import comb
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / 'tenhou_data/experiments/plain_river1000_20261222'


@lru_cache(None)
def random_match(total, available, hand_size, true_count):
    """Expected multiset intersection for a uniform physical-tile sample."""
    return sum(min(k, true_count) * comb(available, k) * comb(total-available, hand_size-k)
               for k in range(max(0, hand_size-(total-available)), min(available, hand_size)+1)) / comb(total, hand_size)


def main():
    analysis = json.loads((OUT / 'analysis.json').read_text(encoding='utf-8'))
    rows = {m: [r for r in analysis['rows'] if r['model'] == m] for m in ('plain', 'river')}
    values = {m: np.array([r['matching_tiles'] for r in rr]) for m, rr in rows.items()}
    plt.rcParams.update({'font.family': 'Meiryo', 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'text.color': '#26354a', 'axes.labelcolor': '#26354a'})
    fig, (ax, delta) = plt.subplots(2, 1, figsize=(14, 9.5), sharex=True,
                                   gridspec_kw={'height_ratios': [3.5, 1]})
    fig.subplots_adjust(left=.09, right=.965, top=.82, bottom=.29, hspace=.18)
    fig.suptitle('巡目ごとの平均一致枚数', x=.09, y=.965, ha='left', fontsize=24, fontweight='bold')
    fig.text(.09, .905, '200試合の平均｜標準モデルと研究モデルを、同じ正解手牌で比較', fontsize=13)
    fig.text(.09, .86, '上段の縦軸は 4.5〜6.1枚に拡大。下段はモデル間の差を枚数で表示。', fontsize=11)
    x = np.arange(19)
    ax.plot(x, values['plain'], color='#cc6b29', linestyle='--', marker='s',
            markerfacecolor='white', markersize=6, linewidth=2, label='標準モデル', clip_on=False, zorder=4)
    ax.plot(x, values['river'], color='#087e8b', marker='o', markersize=5,
            linewidth=2.4, label='研究モデル（周辺河特徴）', clip_on=False, zorder=5)
    ax.set_ylim(4.5, 6.1)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.set_ylabel('平均一致枚数（枚）', fontsize=13)
    ax.legend(loc='lower right', frameon=False, ncol=2)
    for i in (0, 5, 10, 15, 18):
        ax.annotate(f"{values['river'][i]:.2f}枚", (i, values['river'][i]),
                    xytext=(8 if i==0 else -8 if i==18 else 0, 16),
                    textcoords='offset points', ha='left' if i==0 else 'right' if i==18 else 'center',
                    fontsize=10, color='#087e8b')
    d = values['river'] - values['plain']
    delta.axhline(0, color='#526176', linewidth=1)
    delta.plot(x, d, color='#087e8b', marker='o', ms=4, lw=1.8, clip_on=False)
    delta.fill_between(x, 0, d, color='#087e8b', alpha=.12)
    delta.set_ylim(min(-.025, d.min()-.02), max(.15, d.max()+.035))
    delta.yaxis.set_major_locator(MultipleLocator(.05))
    delta.yaxis.set_major_formatter(FormatStrFormatter('%+.2f'))
    delta.set_ylabel('研究 − 標準\n（枚）')
    for i in (0, 5, 10, 15, 18):
        delta.annotate(f'{d[i]:+.3f}', (i, d[i]), xytext=(6 if i==0 else -6 if i==18 else 0, 8),
                       textcoords='offset points', ha='left' if i==0 else 'right' if i==18 else 'center', fontsize=9)
    for a in (ax, delta):
        a.set_xlim(0, 18)
        a.margins(x=0)
        a.grid(axis='y', alpha=.2)
        a.set_axisbelow(True)
    delta.set_xticks(x, [f'{i}巡目' for i in range(18)] + ['18巡目以上'], rotation=35, ha='right')
    delta.set_xlabel('相手の巡目（その局での打牌回数を基準）', fontsize=12)
    fig.text(.09, .125, '※ 0巡目＝予測対象の相手がまだ捨てていない局面。他の席の捨て牌がある場合も含み、対局開始時点とは異なります。', fontsize=10)
    fig.text(.09, .085, '各試合の平均一致枚数を計算し、該当巡目がある試合を等しく平均。3初期値の採点結果の平均です。', fontsize=10)
    fig.text(.09, .045, '各試合の抽出局面を集計。18巡目以上は141手牌と少数です。信頼区間・手牌数はCSV／前版に保存しています。', fontsize=10)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'matching_tiles_by_turn.{ext}', dpi=180, facecolor='white')
    plt.close(fig)

    p = SOURCE / 'cache/final'
    e, y, game, features = [np.load(p / (k+'.npy')) for k in ('events', 'y', 'game', 'x')]
    turns = np.stack([np.where((e[:, :, 0] == j) & (e[:, :, 1] == 3), e[:, :, 5], 0).max(1)
                      for j in (1, 2, 3)], 1)
    no_discards = ~(e[:, :, 1] == 3).any(1)
    no_melds = ~((e[:, :, 1] >= 4) & (e[:, :, 1] <= 9)).any(1)
    initial = no_discards & no_melds
    masks = {'target_no_discards': turns == 0,
             'no_discards_or_melds_any_seat': np.repeat(initial[:, None], 3, axis=1)}
    result = {}
    for name, mask in masks.items():
        info = dict(hands=int(mask.sum()), games=int(len(np.unique(np.repeat(game[:, None], 3, 1)[mask]))))
        for model in rows:
            scores = []
            for seed in analysis['seeds']:
                with np.load(SOURCE / 'scores' / f'{model}_{seed}.npz') as z:
                    scores.append(np.minimum(z['hands'].astype(int), y.astype(int)).sum(-1))
            score = np.mean(scores, axis=0)
            per_game = [score[mask & (game == gi)[:, None]].mean() for gi in np.unique(game)
                        if (mask & (game == gi)[:, None]).any()]
            info[model] = dict(matching_tiles=float(np.mean(per_game)),
                               accuracy=float(np.mean([score[mask & (game == gi)[:, None]].sum() /
                                 y.sum(-1)[mask & (game == gi)[:, None]].sum() for gi in np.unique(game)
                                 if (mask & (game == gi)[:, None]).any()])))
        baseline = np.zeros(mask.shape)
        for i, j in zip(*np.where(mask)):
            pool = features[i, -35:-1].astype(int)
            total, size = int(pool.sum()), int(y[i, j].sum())
            baseline[i, j] = sum(random_match(total, int(n), size, int(c))
                                 for n, c in zip(pool, y[i, j]) if c)
        info['uniform_random_physical_tiles'] = dict(matching_tiles=float(np.mean([
            baseline[mask & (game == gi)[:, None]].mean() for gi in np.unique(game)
            if (mask & (game == gi)[:, None]).any()])))
        result[name] = info
    result['target_no_discards_but_other_seat_has_discarded_hands'] = int(((turns == 0) & ~no_discards[:, None]).sum())
    result['baseline_definition'] = 'Exact expected overlap when drawing the public concealed size uniformly without replacement from unseen physical tiles (own hand and visible tiles excluded); no fitting or use of truth in prediction. Truth used only to compute expected score.'
    (OUT / 'start_point_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
