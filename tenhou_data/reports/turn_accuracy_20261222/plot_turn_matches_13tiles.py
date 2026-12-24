"""伏せ牌が13枚の相手だけの、巡目ごとの平均一致枚数。保存済み予測の集計のみで、学習はしない。"""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / 'experiments/plain_river1000_20261222'
LAST = 17
MODELS = (('plain', '標準モデル', '#f47230', '9 6'), ('river', '本研究モデル', '#257de0', ''))

y, game, ev = [np.load(SRC / 'cache/final' / f'{k}.npy') for k in ('y', 'game', 'events')]
turn = np.stack([np.where((ev[:, :, 0] == s) & (ev[:, :, 1] == 3), ev[:, :, 5], 0).max(1) for s in (1, 2, 3)], 1)
turn = np.minimum(turn, LAST)
games = np.repeat(game[:, None], 3, 1)
closed = y.sum(-1) == 13  # ポン・チー・カンをしていない相手
line = {}
for key, *_ in MODELS:
    score = np.mean([np.minimum(np.load(SRC / f'scores/{key}_{s}.npz')['hands'].astype(int), y).sum(-1)
                     for s in (2026121301, 2026121302, 2026121303)], 0)
    print(key, '全体', round(float(score.mean()), 6))
    # 試合ごとに平均してから、試合間で等しく平均する（従来の図と同じ）。
    line[key] = [np.mean([score[(turn == t) & closed & (games == g)].mean() for g in np.unique(games[(turn == t) & closed])]) for t in range(LAST + 1)]
with (OUT / 'turn_matches_13tiles.csv').open('w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f); w.writerow(['巡目', '標準モデル', '本研究モデル', '差', '評価した手牌数'])
    for t in range(LAST + 1):
        a, b = line['plain'][t], line['river'][t]
        w.writerow([f'{t}以上' if t == LAST else t, f'{a:.4f}', f'{b:.4f}', f'{b - a:+.4f}', int(((turn == t) & closed).sum())])

W, H, L, R, T, B = 1000, 560, 90, 50, 70, 85
lo, hi = 4.5, 7.5
X = lambda t: L + t * (W - L - R) / LAST  # 0巡目を縦軸の上に置く
Y = lambda v: H - B - (v - lo) / (hi - lo) * (H - T - B)
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="\'Noto Sans CJK JP\',\'Yu Gothic\',Meiryo,sans-serif" fill="#191919">',
     f'<rect width="{W}" height="{H}" fill="#fff"/>']
for v in np.arange(lo, hi + .01, .5):
    s.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e4e4e4"/>')
    s.append(f'<line x1="{L-6}" x2="{L}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#191919" stroke-width="2"/>')
    s.append(f'<text x="{L-12}" y="{Y(v)+6:.1f}" text-anchor="end" font-size="17">{v:.1f}</text>')
s.append(f'<path d="M{L} {T-12}V{H-B}H{W-R+12}" fill="none" stroke="#191919" stroke-width="2"/>')
for t in range(LAST + 1):
    s.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{H-B}" y2="{H-B+6}" stroke="#191919" stroke-width="2"/>')
    s.append(f'<text x="{X(t):.1f}" y="{H-B+27}" text-anchor="middle" font-size="17">{"17以上" if t == LAST else t}</text>')
s.append(f'<text x="{(L+W-R)/2}" y="{H-18}" text-anchor="middle" font-size="20">巡目</text>')
s.append(f'<text transform="translate(26 {(T+H-B)/2}) rotate(-90)" text-anchor="middle" font-size="20">平均一致枚数（枚）</text>')


def mark(key, x, yy, c):
    return (f'<rect x="{x-5:.1f}" y="{yy-5:.1f}" width="10" height="10" fill="#fff" stroke="{c}" stroke-width="2.5"/>' if key == 'plain'
            else f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="5.5" fill="{c}" stroke="#fff" stroke-width="1.5"/>')


for i, (key, name, c, dash) in enumerate(MODELS):
    p = [(X(t), Y(v)) for t, v in enumerate(line[key])]
    s.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in p)}" fill="none" stroke="{c}" stroke-width="2.8" stroke-dasharray="{dash}"/>')
    s += [mark(key, a, b, c) for a, b in p]
    x = W - R - 390 + i * 190
    s.append(f'<line x1="{x}" x2="{x+44}" y1="36" y2="36" stroke="{c}" stroke-width="2.8" stroke-dasharray="{dash}"/>' + mark(key, x + 22, 36, c)
             + f'<text x="{x+54}" y="42" font-size="18">{name}</text>')
(OUT / 'turn_matches_13tiles.svg').write_text('\n'.join(s + ['</svg>']), encoding='utf-8')
