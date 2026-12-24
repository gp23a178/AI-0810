"""Compact manuscript figures: structure, numeric arrays, and saved results."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from matplotlib.ticker import MultipleLocator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DEST = OUT/'figures_v2'
DEST.mkdir(exist_ok=True)
DELIVERY = Path('C:/Users/p-user/.codex/visualizations/2026/12/23/01a2a1b9-93c4-7b72-ab81-183c509a00ea/resume-figures-v2')
DELIVERY.mkdir(parents=True, exist_ok=True)
font_manager.fontManager.addfont('C:/Windows/Fonts/meiryo.ttc')
plt.rcParams.update({'font.family': 'Meiryo', 'font.size': 11, 'svg.fonttype': 'none',
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.unicode_minus': False})
INK, BLUE, ORANGE = '#222222', '#087e8b', '#c77720'
PALE, LIGHT = '#edf5f6', '#f5f5f5'

def diagram(height):
    fig, ax = plt.subplots(figsize=(7.2, height))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, height/7.2*10)
    ax.axis('off')
    fig.subplots_adjust(left=.015, right=.985, bottom=.035, top=.965)
    return fig, ax

def label(ax, x, y, text, size=11, **kw):
    return ax.text(x, y, text, ha='center', va='center', fontsize=size, color=INK, **kw)

def arrow(ax, start, end, dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=11,
                                linewidth=1, color=INK, linestyle='--' if dashed else '-'))

def rect(ax, x, y, w, h, text='', fill='white', size=11, edge=INK):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=.8))
    if text:
        label(ax, x+w/2, y+h/2, text, size)

def cells(ax, x, y, values, width=.51, height=.40, highlight=(), numbers=True):
    for i, value in enumerate(values):
        rect(ax, x+i*width, y, width, height, str(value) if numbers else '',
             PALE if i in highlight else 'white', size=11)

def save(fig, name):
    # Export without slide title, prose, caption, or qualification inside the image.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boundary = fig.bbox
    for ax in fig.axes:
        for t in ax.texts:
            b = t.get_window_extent(renderer)
            assert b.x0 >= -1 and b.x1 <= boundary.x1+1, (name, t.get_text(), 'horizontal clipping')
            assert b.y0 >= -1 and b.y1 <= boundary.y1+1, (name, t.get_text(), 'vertical clipping')
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(DEST/f'{name}.{ext}', dpi=300, bbox_inches='tight', pad_inches=.035, facecolor='white')
    plt.close(fig)

# 1. Exact contiguous feature blocks, in the implemented concatenation order.
fig, ax = diagram(1.65)
groups = [('手牌・ドラ', 68), ('4席の公開情報', 284), ('相手の印', 3), ('残り牌', 34), ('枚数・場況', 21)]
assert sum(n for _, n in groups) == 410
for i, (name, size) in enumerate(groups):
    x = .12+i*1.98
    label(ax, x+.92, 1.91, name, 10)
    rect(ax, x, 1.11, 1.84, .48, str(size), PALE)
    if i < 4:
        label(ax, x+1.91, 1.35, '＋', 10)
ax.plot([.12, .12, 9.88, 9.88], [.91, .76, .76, .91], color=INK, lw=.8)
arrow(ax, (5, .74), (5, .40))
label(ax, 5, .20, '入力：410個', 11)
save(fig, '01_入力ベクトルの構成')

# 2. Standard forward path and count target encoding, with no teacher input edge.
fig, ax = diagram(3.0)
centers = [.60, 3.1, 5.6]
for x, count, title in zip(centers, (410, 256, 256), ('入力', '中間', '中間')):
    label(ax, x, 3.73, title, 10)
    for yy in (2.54, 2.97, 3.40):
        ax.add_patch(Circle((x, yy), .12, facecolor=PALE, edgecolor=INK, linewidth=.8))
    label(ax, x, 2.18, str(count), 11)
for left, right in zip(centers[:-1], centers[1:]):
    for a in (2.54, 2.97, 3.40):
        for b in (2.54, 2.97, 3.40):
            ax.plot([left+.14, right-.14], [a, b], color='#aaaaaa', linewidth=.55, zorder=0)
label(ax, 8.6, 3.73, '相手3人の枚数', 10)
rect(ax, 7.45, 2.56, 2.3, .78, '3×34×5', PALE)
arrow(ax, (5.8, 2.97), (7.38, 2.97))
label(ax, .65, 1.01, '正解', 10)
rect(ax, 1.23, .79, 1.04, .45, '2枚')
arrow(ax, (2.35, 1.01), (3.00, 1.01))
for i in range(5):
    label(ax, 3.13+(i+.5)*.64, 1.52, f'{i}枚', 9)
cells(ax, 3.13, .79, [0, 0, 1, 0, 0], .64, .45, highlight=(2,))
label(ax, 7.22, 1.01, '3×34×5', 10)
arrow(ax, (7.95, 1.01), (8.62, 1.01))
label(ax, 9.12, 1.01, '照合', 10)
arrow(ax, (8.6, 2.49), (9.12, 1.34))
save(fig, '02_モデルと正解の形')

# 3. The four neighbor counts used for a target five-man; raw counts are shown.
fig, ax = diagram(2.35)
tiles = ['一萬', '二萬', '三萬', '四萬', '五萬', '六萬', '七萬', '八萬', '九萬']
counts = [0, 0, 1, 2, 0, 1, 0, 0, 0]
x0, width = 1.02, .93
selected = (2, 3, 5, 6)
label(ax, .34, 2.05, '河', 11)
for i, tile in enumerate(tiles):
    x = x0+i*width
    label(ax, x+width/2, 2.70, tile, 10)
    rect(ax, x, 1.85, width, .48, str(counts[i]), PALE if i in selected else 'white')
    if i == 4:
        ax.plot([x+.12, x+width-.12], [2.47, 2.47], color=ORANGE, linewidth=2)
for j, source in enumerate(selected):
    arrow(ax, (x0+(source+.5)*width, 1.80), (3.08+(j+.5)*.75, 1.05))
cells(ax, 3.08, .52, [counts[i] for i in selected], .75, .47, highlight=range(4))
label(ax, 4.58, .18, '五萬の周辺入力', 10)
save(fig, '03_周辺牌の入力')

# 4. Replot the existing per-game means; do not recompute or reselection models.
turn_source = ROOT/'tenhou_data/reports/turn_accuracy_20261222/matching_tiles_simple.csv'
with turn_source.open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
assert [r['turn'] for r in rows] == [str(i) for i in range(17)]+['17+']
fig, ax = plt.subplots(figsize=(6.1, 3.65), layout='constrained')
for key, title, color, style, marker in (
    ('plain_matching_tiles', '標準モデル', ORANGE, '--', 's'),
    ('river_matching_tiles', '研究モデル', BLUE, '-', 'o')):
    ax.plot(range(18), [float(r[key]) for r in rows], label=title, color=color,
            ls=style, marker=marker, markersize=3.5, linewidth=1.55,
            markerfacecolor='white' if marker == 's' else color, clip_on=False)
ax.set(xlim=(0, 17), ylim=(4.5, 6.0), xlabel='相手の打牌回数', ylabel='平均一致枚数（枚）')
ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 17], ['0', '2', '4', '6', '8', '10', '12', '14', '17以上'])
ax.xaxis.set_minor_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(.25))
ax.grid(axis='y', color='#dddddd', lw=.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc='lower right', fontsize=10)
save(fig, '04_打牌回数と平均一致枚数')

# 5. Overall comparison, preserving zero baseline and original confidence limits.
source = ROOT/'tenhou_data/experiments/plain_river1000_20261222/results.json'
r = json.loads(source.read_text(encoding='utf-8'))
values = [r['models'][key]['matches']['value'] for key in ('plain', 'river')]
intervals = [r['models'][key]['matches']['ci95'] for key in ('plain', 'river')]
fig, ax = plt.subplots(figsize=(4.6, 3.6), layout='constrained')
ax.bar([0, 1], values, width=.5, color=[ORANGE, BLUE], alpha=.9)
ax.errorbar([0, 1], values,
            yerr=np.array([[v-lo for v, (lo, hi) in zip(values, intervals)],
                           [hi-v for v, (lo, hi) in zip(values, intervals)]]),
            fmt='none', ecolor=INK, capsize=4, linewidth=1)
for x, value in enumerate(values):
    ax.text(x, value+.16, f'{value:.3f}', ha='center', va='bottom', fontsize=11)
ax.set_xticks([0, 1], ['標準モデル', '研究モデル'])
ax.set(ylabel='平均一致枚数（枚）', ylim=(0, 6.25), xlim=(-.6, 1.6))
ax.yaxis.set_major_locator(MultipleLocator(1))
ax.grid(axis='y', color='#dddddd', lw=.6)
ax.set_axisbelow(True)
save(fig, '05_モデル別の平均一致枚数')

captions = '''# 図の説明（画像の外に置く文章）

図1　入力ベクトルの構成。左から実装上の順序に対応し、合計410項目。「4席の公開情報」は河・公開した組の牌・組数・立直・伏せ牌数。「相手の印」は旧入力形式の対象欄。「枚数・場況」は旧対象伏せ牌数1項目と、3人の伏せ牌数・残り山・場風・親・本場・供託・点数・一発・ダブル立直の20項目。箱幅は項目数に比例させていない。

図2　標準モデルの構造と教師の表し方。入力410項目から中間256・256を経て、相手3人×34種類×0～4枚の5分類を出力する。丸は各層の一部を省略して描いたもので、層の数値が実際の要素数。下段の2枚は教師の表現を示す説明例。正解を予測の入力へ渡す図ではない。

図3　五萬に対応する周辺4牌の河枚数。三萬・四萬・六萬・七萬の枚数を抽出する。図の河枚数は説明用の例で、実測の予測成功例ではない。モデル内部ではこの4項目を4で割って小さな共有処理へ渡す。字牌や色の境界をまたぐ隣接は作らない。

図4　相手の打牌回数ごとの平均一致枚数。保存済み最終200対局の事後集計。各対局内で平均してから、対局を等しい重みで平均し、3初期値の結果も平均する。0回は対象相手がまだ捨てていない状態で、必ずしも配牌直後ではない。17回以上は423手牌をまとめた値。横軸の各点は異なる局面群で、同じ手牌を追う推移ではない。副露による伏せ牌数の変化も含む。縦軸は4.5～6枚の拡大表示。

図5　モデル別の平均一致枚数。学習1,000対局・調整200対局・最終200対局（6,400局面、19,200相手手牌）。3初期値の評価平均で、誤差線は対局単位の95%区間。図4とは対局間の重み付けが異なる。研究側の改善は約0.070枚。手牌一致の改善であり、危険牌通知の精度や放銃減少の実証ではない。

各図はPNG（300dpi）・SVG・PDFを用意。図内には題名・長文説明・注意書きを入れていない。モデル・評価値・GUIは今回変更していない。
'''
(DEST/'図の説明.md').write_text(captions, encoding='utf-8')
with (DEST/'グラフの数値.csv').open('w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(['図', '区分', '打牌回数', '平均一致枚数', '95%下限', '95%上限'])
    for row in rows:
        for model, key in [('標準', 'plain_matching_tiles'), ('研究', 'river_matching_tiles')]:
            w.writerow([4, model, row['turn'], row[key], '', ''])
    for model, value, (lo, hi) in zip(['標準', '研究'], values, intervals):
        w.writerow([5, model, '', value, lo, hi])
metadata = dict(source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (source, turn_source)},
                figures=5, formats=['png', 'svg', 'pdf'], model_changed=False,
                evaluation_rerun=False, final_result_reselected=False)
(DEST/'作成記録.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
files = sorted(p for p in DEST.iterdir() if p.is_file())
for p in files:
    shutil.copy2(p, DELIVERY/p.name)
with zipfile.ZipFile(DELIVERY/'レジュメ用の図_修正版.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, p.name)
print('Created 5 compact figures in PNG/SVG/PDF, captions, data, and ZIP.')
print(str(DELIVERY))
