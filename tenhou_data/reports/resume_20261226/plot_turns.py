"""巡目ごとの平均一致枚数（標準・河考慮・本研究）。保存済みの採点結果の集計だけで、学習はしない。"""
import csv, json, subprocess, tempfile
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent; SRC = OUT.parents[1] / 'experiments/three_stage_20261224'; LAST = 17
MODELS = (('plain', '標準', '#f47230', '9 6'), ('river', '河考慮', '#1f9d63', '3 4'), ('new', '本研究', '#1f6fd6', ''))
z = np.load(SRC / 'scores.npz'); ys, ts = [], []
for g in json.loads((SRC / 'final_complete.json').read_text())['games']:
    with np.load(SRC / f'data/{g}.npz') as d: y, ev = d['y'], d['events']
    ys.append(y.sum(-1)); ts.append(np.stack([((ev[:, :, 0] == s) & (ev[:, :, 1] == 3)).sum(1) for s in (1, 2, 3)], 1))
size, turn = np.concatenate(ys).astype(int), np.minimum(np.concatenate(ts), LAST); game = np.repeat(z['game'][:, None], 3, 1)
score = {k: np.mean([z[f'{k}_{i}'] for i in range(3)], 0) for k, *_ in MODELS}
R = json.loads((SRC / 'results.json').read_text())['parts']['全体']['models']
for k in score: assert abs(score[k].mean() - R[k]['match']) < 1e-9          # 資料の全体の値と一致することを確認
def draw(name, use, lo, hi):
    line = {k: [np.mean([v[(turn == t) & use & (game == g)].mean() for g in np.unique(game[(turn == t) & use])]) for t in range(LAST + 1)] for k, v in score.items()}   # 対局ごとに平均してから平均（前回と同じ）
    n = [int(((turn == t) & use).sum()) for t in range(LAST + 1)]; assert all(lo < v < hi for l in line.values() for v in l)
    with (OUT / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(['巡目', '標準', '河考慮', '本研究', '本研究−標準', '本研究−河考慮', '評価した手牌数'])
        for t in range(LAST + 1): a, b, c = (line[k][t] for k in ('plain', 'river', 'new')); w.writerow([f'{t}以上' if t == LAST else t, f'{a:.4f}', f'{b:.4f}', f'{c:.4f}', f'{c - a:+.4f}', f'{c - b:+.4f}', n[t]])
    W, H, L, Rr, T, B = 1000, 600, 90, 50, 70, 85; X = lambda t: L + t * (W - L - Rr) / LAST; Y = lambda v: H - B - (v - lo) / (hi - lo) * (H - T - B)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="\'Yu Gothic\',Meiryo,\'Noto Sans CJK JP\',sans-serif" fill="#191919">', f'<rect width="{W}" height="{H}" fill="#fff"/>']
    for v in np.arange(lo, hi + .01, .5): s += [f'<line x1="{L}" x2="{W-Rr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e4e4e4"/>', f'<line x1="{L-6}" x2="{L}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#191919" stroke-width="2"/>', f'<text x="{L-12}" y="{Y(v)+6:.1f}" text-anchor="end" font-size="17">{v:.1f}</text>']
    s.append(f'<path d="M{L} {T-12}V{H-B}H{W-Rr+12}" fill="none" stroke="#191919" stroke-width="2"/>')
    for t in range(LAST + 1): s += [f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{H-B}" y2="{H-B+6}" stroke="#191919" stroke-width="2"/>', f'<text x="{X(t):.1f}" y="{H-B+27}" text-anchor="middle" font-size="17">{"17以上" if t == LAST else t}</text>']
    s += [f'<text x="{(L+W-Rr)/2}" y="{H-18}" text-anchor="middle" font-size="20">巡目</text>', f'<text transform="translate(26 {(T+H-B)/2}) rotate(-90)" text-anchor="middle" font-size="20">平均一致枚数（枚）</text>']
    def mark(k, x, y, c): return {'plain': f'<rect x="{x-4.5:.1f}" y="{y-4.5:.1f}" width="9" height="9" fill="#fff" stroke="{c}" stroke-width="2.3"/>', 'river': f'<path d="M{x:.1f} {y-6:.1f}l5.6 10h-11.2z" fill="#fff" stroke="{c}" stroke-width="2.3"/>', 'new': f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" fill="{c}" stroke="#fff" stroke-width="1.3"/>'}[k]
    for i, (k, label, c, dash) in enumerate(MODELS):
        p = [(X(t), Y(v)) for t, v in enumerate(line[k])]; x = W - Rr - 450 + i * 155
        s += [f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in p)}" fill="none" stroke="{c}" stroke-width="2.6" stroke-dasharray="{dash}"/>'] + [mark(k, a, b, c) for a, b in p] + [f'<line x1="{x}" x2="{x+44}" y1="34" y2="34" stroke="{c}" stroke-width="2.6" stroke-dasharray="{dash}"/>' + mark(k, x + 22, 34, c) + f'<text x="{x+54}" y="40" font-size="18">{label}</text>']
    svg = OUT / f'{name}.svg'; svg.write_text('\n'.join(s + ['</svg>']), encoding='utf-8'); win = lambda p: subprocess.check_output(['wslpath', '-w', str(p)], text=True).strip(); png = OUT / f'{name}.png'; png.unlink(missing_ok=True)
    subprocess.run(['/mnt/c/Program Files/Google/Chrome/Application/chrome.exe', '--headless=new', '--disable-gpu', '--no-first-run', '--hide-scrollbars', '--force-device-scale-factor=3', f'--window-size={W},{H}', r'--user-data-dir=C:\Windows\Temp\lr_chrome_pdf', '--screenshot=' + win(png), 'file:' + win(svg).replace(chr(92), '/')], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=90); assert png.exists(); print(name, n)
draw('巡目ごとの一致枚数_伏せ牌13枚', size == 13, 4.5, 7.5)
draw('巡目ごとの一致枚数_全体', size > 0, 4.5, 6.5)
