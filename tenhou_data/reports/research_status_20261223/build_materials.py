"""Reproducible, plain-language research handout and exportable figures."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
EXP = ROOT/'tenhou_data/experiments/plain_river1000_20261222'
PREV = ROOT/'tenhou_data/experiments/riichi_anchor1000_20261221'
sys.path.insert(0, str(ROOT))
from pifw_progress import progress_display

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def save(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

results = read(EXP/'results.json')
tile_names = [f'{n}{suit}' for suit in ('萬', '筒', '索') for n in range(1, 10)] + list('東南西北白發中')
names = []
for group in ('自分の手牌', 'ドラ表示牌'):
    names += [f'{group}・{tile}の枚数' for tile in tile_names]
for seat in range(4):
    who = '自分' if seat == 0 else f'相手{seat}'
    for group in ('河に残る牌', '公開した組の牌'):
        names += [f'{who}・{group}・{tile}の枚数' for tile in tile_names]
    names += [f'{who}・公開した組の数', f'{who}・立直したか', f'{who}・伏せ牌の枚数']
names += ['対象相手1の印', '対象相手2の印', '対象相手3の印']
names += [f'見えていない{tile}の残り枚数' for tile in tile_names]
names += ['相手1の伏せ牌枚数（旧形式の対象欄）']
names += [f'相手{seat}の伏せ牌枚数' for seat in range(1, 4)]
names += ['山の残り枚数', '場の風（東0・南1・西2・北3）', '親の相対位置', '本場', '供託']
names += [f'{who}の点数（千点単位）' for who in ('自分', '相手1', '相手2', '相手3')]
names += [f'{who}の一発状態' for who in ('自分', '相手1', '相手2', '相手3')]
names += [f'{who}のダブル立直状態' for who in ('自分', '相手1', '相手2', '相手3')]
assert len(names) == 410
x = np.load(PREV/'cache/train/x.npy', mmap_mode='r')
extra = np.load(PREV/'cache/train/extra.npy', mmap_mode='r')
y = np.load(PREV/'cache/train/y.npy', mmap_mode='r')
games = np.load(PREV/'cache/train/game.npy', mmap_mode='r')
vector = np.concatenate([x[0].astype(np.float32), extra[0, :20]])
teacher = np.asarray(y[0])
assert vector.shape == (410,) and teacher.shape == (3, 34)
assert np.array_equal(teacher.sum(-1), vector[390:393])
assert np.all(teacher.sum(0) <= vector[355:389])
game_id = read(PREV/'datasets.json')['train'][int(games[0])]['game_id']
onehot = np.eye(5, dtype=int)[teacher]
neighbors = []
for start in (139, 210, 281):
    neighbors.append([float(vector[start+i]) for i in (2, 3, 5, 6)])
save('入力教師データ実例.json', dict(
    explanation='実際の学習用キャッシュの先頭局面。正規化前の入力と、答え合わせ用の相手手牌。',
    source_game_id=game_id, cache_row=0, tile_order=tile_names,
    input_shape=[410], input_names=names, input_vector=vector.tolist(),
    teacher_shape=[3, 34], teacher_counts=teacher.tolist(),
    teacher_onehot_shape=[3, 34, 5], teacher_onehot=onehot.tolist(),
    example_five_man_neighbor_order=['3萬', '4萬', '6萬', '7萬'],
    example_five_man_neighbors_per_opponent=neighbors,
    output_shape=[3, 34, 5], classes=[0, 1, 2, 3, 4],
    teacher_used_as_prediction_input=False))
norm = read(EXP/'normalization.json')
with (OUT/'入力410項目一覧.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['番号（0始まり）', '入力の意味', '実例の値', '学習データの平均', '正規化の倍率'])
    for index, (name, value) in enumerate(zip(names, vector)):
        writer.writerow([index, name, float(value), norm['mean'][index], norm['scale'][index]])

# Verify retained model files and the already completed comparison records.
checks = {}
for config in ('plain', 'river'):
    for seed in (2026121301, 2026121302, 2026121303):
        directory = EXP/'models'/config/str(seed)
        complete = read(directory/'complete.json')
        checks[f'{config}_{seed}'] = dict(
            weights_sha256_match=sha(directory/'best.weights.h5') == complete['weights_sha256'],
            saved_model_exists=(directory/'saved_model/saved_model.pb').is_file(),
            epochs=complete['epochs'], best_epoch=complete['best_epoch'])
assert all(c['weights_sha256_match'] and c['saved_model_exists'] for c in checks.values())
complete = read(EXP/'completion.json')
assert sha(EXP/'results.json') == complete['results_sha256']
assert sha(EXP/'比較結果.md') == complete['report_sha256']
save('資料根拠の確認.json', dict(models=checks, results_hash_matches=True, report_hash_matches=True,
    sample_input_fields=410, teacher_shape=list(teacher.shape),
    teacher_tile_totals_match_public_sizes=True, training_executed_this_task=False))

font_path = Path('C:/Windows/Fonts/meiryo.ttc')
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font_path)).get_name()
else:
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'sans-serif']
plt.rcParams.update({'font.size': 14, 'svg.fonttype': 'none', 'axes.unicode_minus': False})
INK, MUTED, BLUE, TEAL = '#203341', '#566775', '#316b9d', '#267c74'
COLORS = ['#f0f2f4', '#e9f1fa', '#e3f0ec', '#fff1d8', '#ffe5c9', '#f9d6d6', '#ead9ed']
FIG = OUT/'figures'
FIG.mkdir(exist_ok=True)

def canvas(title, subtitle='', height=7):
    fig, ax = plt.subplots(figsize=(16, height))
    fig.patch.set_facecolor('white')
    ax.set(xlim=(0, 16), ylim=(0, height))
    ax.axis('off')
    ax.text(.35, height-.35, title, fontsize=23, weight='bold', va='top', color=INK)
    if subtitle:
        ax.text(.35, height-.95, subtitle, fontsize=13, va='top', color=MUTED)
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax

def box(ax, x, y, w, h, title, body='', fill='#eef3f7', size=16):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12',
                              facecolor=fill, edgecolor='#b9c6cf', linewidth=1))
    ax.text(x+.23, y+h-.24, title, color=INK, fontsize=size, weight='bold', va='top')
    if body:
        ax.text(x+.23, y+h-.80, body, color=INK, fontsize=14, linespacing=1.65, va='top')

def arrow(ax, x, y, x2, y2, color=BLUE, dashed=False):
    ax.add_patch(FancyArrowPatch((x, y), (x2, y2), arrowstyle='-|>', mutation_scale=18,
                                linewidth=1.7, color=color, linestyle='--' if dashed else '-'))

def export(fig, stem):
    fig.savefig(FIG/(stem+'.png'), dpi=250, facecolor='white')
    fig.savefig(FIG/(stem+'.svg'), facecolor='white')
    plt.close(fig)

fig, ax = canvas('相手の手牌を学ぶときに渡すもの', '今回、標準モデルと研究モデルを比べた実装の説明です。')
box(ax, .4, 2.5, 4.3, 2.9, '① 自分から分かる情報',
    '自分の手牌、全員の捨て牌\n鳴いて公開した牌、立直の有無\n残り牌・点数など → 410個の数値')
box(ax, 6.0, 2.5, 3.8, 2.9, '② 予測する仕組み',
    '見える情報の組み合わせから\n相手が何を持つかを学ぶ\n相手3人をまとめて予測', '#e3f0ec')
box(ax, 11.1, 2.5, 4.5, 2.9, '③ 相手の手牌の予測',
    '34種類それぞれについて\n「0・1・2・3・4枚」の見込み\n全体：3人 × 34種類 × 5通り')
arrow(ax, 4.8, 4.0, 5.9, 4.0)
arrow(ax, 9.9, 4.0, 11, 4.0)
box(ax, .4, .55, 5.2, 1.45, '学習するときだけ：正解の手牌',
    '実際の相手手牌と予測を比べ、間違いを直す', '#fff1d8', 15)
arrow(ax, 5.7, 2.05, 7.8, 2.4, TEAL, True)
ax.text(6.1, 1.3, '予測中は相手の実手牌を渡しません。\n正解は「学習」と「評価の答え合わせ」に使います。', fontsize=15, color=INK)
export(fig, '01_入力と教師データ')

fig, ax = canvas('「34個の数」と「5要素の印」は、役割が違います', '牌の順番：一～九萬、一～九筒、一～九索、東・南・西・北・白・發・中')
box(ax, .4, 3.5, 7.2, 1.95, '入力：牌の種類ごとに数える',
    '例：三萬を2枚、五萬を1枚捨てた\n→ [0, 0, 2, 0, 1, 0, …]　34種類分の枚数', '#e9f1fa')
box(ax, 8.2, 3.5, 7.4, 1.95, '教師：その牌を実際に何枚持っていたか',
    '例：相手が五萬を2枚持っていた\n→ 正解「2枚」を [0, 0, 1, 0, 0] にする', '#fff1d8')
ax.text(.6, 2.8, '今回の比較モデルは、捨て牌の1枚ごとに\n34個の印を並べる方式ではありません。', fontsize=17, color=INK, va='top')
ax.text(8.4, 2.8, '5つの位置は、左から 0・1・2・3・4枚。\n正解の位置だけを1にします。', fontsize=17, color=INK, va='top')
ax.text(.6, .65, '入力は410個の数値。出力と教師の分類は「3人 × 34種類 × 5通り」。\n「5ビットの入力が2つ」ではありません。旧方式の捨て牌履歴とは区別します。', fontsize=16, color=INK)
export(fig, '02_枚数とワンホットの違い')

fig, ax = canvas('本研究の工夫：五萬と、近くの萬子の捨て方を結び付ける', '標準モデルにも、全種類の捨て牌の枚数が入力されています。研究側は、その関係を分かりやすく渡します。')
for i, (name, count) in enumerate(zip(['三萬', '四萬', '五萬', '六萬', '七萬'], [1, 2, 0, 1, 0])):
    xx = 1.4+i*2.8
    box(ax, xx, 3.65, 2, 1.5, name, f'河に{count}枚', '#fff1d8' if i == 2 else '#e9f1fa', 20)
    if i != 2:
        arrow(ax, xx+1, 3.55, 8, 2.6)
box(ax, 4.5, 1.0, 7, 1.6, '五萬の予測へ、周辺4種類の枚数を渡す',
    '説明例：[三萬1枚、四萬2枚、六萬1枚、七萬0枚]', '#e3f0ec', 16)
ax.text(.6, .35, '例の数値は説明用です。萬・筒・索をまたぐ関係や、字牌の隣接は作りません。', fontsize=14, color=MUTED)
export(fig, '03_周辺牌を見る工夫')

fig, ax = canvas('画像は「手の完成までの近さ」を表す', '予測不能は最初の1段階だけ。立直以外は、候補手牌から求めた試験表示です。', height=8)
labels = [
    ('1　予測不能', 'まだ判断できません\n安全という意味ではない'),
    ('2　四向聴以上', '完成まで、まだ\n段階が残っています'),
    ('3　三向聴・推定', '手の形が\n整い始めています'),
    ('4　二向聴・推定', '完成に\n近づいています'),
    ('5　一向聴・推定', 'テンパイまで\n形をあと1段階進める'),
    ('6　テンパイの可能性', 'あと1枚で和了形になる\n候補の形です'),
    ('7　立直を確認', '立直は公開された事実\nテンパイを確認できます'),
]
for i, (title, body) in enumerate(labels):
    if i < 4:
        xx, yy = .4+i*3.9, 3.9
    else:
        xx, yy = 2.35+(i-4)*3.9, 1.1
    box(ax, xx, yy, 3.5, 2.3, title, body, COLORS[i], 15)
ax.text(.5, .42, '向聴数は必要ターン数ではありません。テンパイ形でも、役なし・フリテンではロンできません。', fontsize=15, color=INK)
export(fig, '04_進行度の7段階')

fig, ax = canvas('標準モデルと研究モデルの比較で、確認できた改善', '同じ学習1,000対局・調整200対局。別の最終200対局、6,400局面、相手19,200手牌で評価。')
for yy, config, title, color in [(4.45, 'plain', '標準モデル', '#9cabb8'), (3.15, 'river', '本研究モデル', TEAL)]:
    val = results['models'][config]['matches']['value']
    ax.text(.6, yy+.2, title, fontsize=17, color=INK)
    ax.barh(yy, val, height=.55, left=4, color=color)
    lo, hi = results['models'][config]['matches']['ci95']
    ax.errorbar(4+val, yy, xerr=[[val-lo], [hi-val]], fmt='none', ecolor=INK, capsize=5)
    ax.text(10.0, yy-.04, f'{val:.3f} 枚', fontsize=21, color=INK, va='center')
for value in (0, 2, 4, 6):
    xx = 4+value
    ax.text(xx, 2.45, str(value), fontsize=13, color=MUTED, ha='center')
ax.plot([4, 10], [2.8, 2.8], color='#9cabb8')
ax.text(6.9, 1.95, '相手手牌1組あたりの平均一致枚数', fontsize=14, ha='center', color=MUTED)
ax.text(.6, 1.25, '改善は +0.070枚／手牌。小幅ですが、3回の学習すべてで改善しました。', fontsize=19, color=TEAL)
ax.text(.6, .62, '図は3回の平均。横線は95%区間。危険牌の正確な通知や、放銃の減少を示す結果ではありません。', fontsize=14, color=INK)
export(fig, '05_手牌予測の比較結果')

stages = [progress_display(), *[progress_display([v]) for v in (4, 3, 2, 1, 0)], progress_display(riichi=True)]
save('画像と進行度の対応.json', stages)

report = '''# 研究の現状・入力データ・表示変更（2026年12月23日）

## 1．結論

標準モデルと本研究モデルは、作成・学習・最終評価まで完了している。「事前学習なしの通常の全結合モデル」を標準とする正式比較が存在する。古い資料の「工夫なし標準の比較値なし」は、その後の実験で解消された。

研究の最終目標は「今、この牌を捨てると相手にロンされ得るかを、プレイヤーに分かる形で示すこと」とする。手牌予測は、そのための基礎技術である。手牌の一致、手の進行度、役・フリテンを含めた危険牌判定を、それぞれ評価する必要がある。

## 2．何が完成し、何が未達か

|項目|確認できた状態|
|---|---|
|通常の標準モデル|学習済み・最終評価済み。事前学習なし|
|周辺牌の河情報を加えた研究モデル|学習済み・最終評価済み。事前学習なし|
|手牌予測の改善|同条件の比較で、小幅な改善を確認|
|危険牌の通知|別の未使用200対局で検証済みだが、精度目標に未到達|
|今回の7段階表示|候補手牌の向聴数を使った表示処理。各段階の的中性能は未評価|
|実際にあと何ターンで上がるか|予測対象として学習・評価したモデルは未作成|
|利用者の放銃率や失点の減少|未検証|

手牌予測の比較：`../../experiments/plain_river1000_20261222/`。
危険牌検証：`../../experiments/ron_compare_plain_river_20261222/`。

## 3．標準モデルと研究モデルの公平な比較

両方とも事前学習0対局。同じ学習1,000対局（31,961局面）・調整200対局で、初期値を変えて3回ずつ学習した。120周のうち、調整用で最良だった重みは全6モデルとも2周目。モデルと選択方法を固定した後、未使用200対局・6,400局面・19,200相手手牌で最終評価した。

|モデル|平均一致枚数|一致割合|
|---|---:|---:|
|標準・通常の全結合モデル|5.485365枚|44.7357%|
|研究・周辺牌の河情報を加えたモデル|5.554965枚|45.3033%|

差は+0.069601枚／相手手牌。一致割合は+0.5676ポイント。2比較を考慮した対局単位の同時95%区間は[+0.059462, +0.079740]枚。3つの初期値すべてでプラスだった。平均一致枚数で約1.27%の相対改善だが、改善量自体は小さい。

一致枚数は、牌の種類ごとに「予測枚数と実枚数の小さい方」を足した値。一致割合は、その合計を実際の伏せ牌枚数合計で割る。手牌全体が完全に当たった確率ではない。副露で伏せ牌が減るため、全例を13枚として割らない。

表は3回の評価値の平均であり、3モデルを混ぜた予測ではない。調整用で選んだ単一モデル（初期値2026121301）は標準5.474740枚、研究5.546823枚。単一モデルの結果を上の3回平均と混同しない。

共通構造は、入力410個→中間256個→中間256個→出力510個。研究側は周辺4枚数→16個→5個の共有処理を加える。標準の実効パラメータ302,078個、研究302,222個で、研究は144個多い。完全に同じ自由度の比較とは説明しない。公開残り枚数の上限と、予測手牌の枚数を合わせる処理は共通である。

**レジュメに使える説明：**
「本研究では、予測対象の牌と順子を作り得る周辺牌の捨てられ方を対応付けて学習させた。同一条件の評価では、通常のモデルに比べて相手手牌の平均一致枚数が5.485枚から5.555枚に改善した。一方、この改善が危険牌通知や放銃の減少につながるかは、別途検証する必要がある。」

## 4．予測モデルを使うメリット

人が一つずつ条件を書く方法に加え、捨て牌・副露・立直・自分の手牌などの組み合わせと、実際の相手手牌の関係を牌譜から学べる。さらに、相手の手牌について複数の可能性を持てるため、候補ごとの手の進行度やロン可能な牌を調べる基礎になる。

これは仕組みとしての利点であり、危険牌通知の改善が実証済みという意味ではない。今回実証できた利点は、公開情報の関係を渡しやすくすることで、手牌予測の一致が小幅に改善した点である。標準にも全種類の河枚数があるため、研究側だけが新しい情報を見ているわけではない。

## 5．入力ベクトル：何を、どの順に渡すか

赤五萬・赤五筒・赤五索は、通常の五萬・五筒・五索にまとめた34種類を使う。座席順は「自分、相手1、相手2、相手3」の相対順。入力は正規化前で410個の数値であり、全体がワンホットではない。

|番号（0始まり）|個数|内容|
|---|---:|---|
|0～33|34|自分の手牌：34種類ごとの枚数|
|34～67|34|ドラ表示牌：34種類ごとの枚数|
|68～138|71|自分の河34・公開した牌34・公開した組の数1・立直1・伏せ牌枚数1|
|139～209|71|相手1の同じ情報|
|210～280|71|相手2の同じ情報|
|281～351|71|相手3の同じ情報|
|352～354|3|旧形式の対象相手の印。この比較では[1,0,0]で、出力は3人分|
|355～388|34|見えていない牌の種類別残り枚数|
|389|1|旧形式の対象相手1の伏せ牌枚数|
|390～392|3|相手3人それぞれの伏せ牌枚数|
|393～397|5|山の残り枚数・場風・親の位置・本場・供託|
|398～401|4|4人の点数（千点単位）|
|402～405|4|4人の一発状態|
|406～409|4|4人のダブル立直状態|
|合計|410|基本390項目＋公開文脈20項目|

たとえば、自分の手牌の先頭9項目は一～九萬の所持枚数である。[2,0,1,0,0,0,0,0,0]なら一萬2枚、三萬1枚。河も同じ順で数える。河は現在そこに残る牌を数え、鳴かれた牌を公開した組と二重に数えない。見えていない残り枚数は4から可視牌枚数を引いた値で、山だけの枚数ではない。

モデル内部では、入力を「（値－学習データの平均）×正規化の倍率」に変換する。平均と倍率は学習用だけで計算し、調整用・最終評価用から求めない。

実際の学習局面1件の全410数値、相手3人の正解枚数、5要素の正解表現は `入力教師データ実例.json` に保存した。`入力410項目一覧.csv` には全項目の意味・実例値・正規化の平均と倍率を並べた。省略した概念図だけでなく、実際に渡した数値を確認できる。

## 6．教師データと出力

教師は、同じ局面で相手が実際に持っていた伏せ牌の種類別枚数。1局面につき3人×34種類＝102個の整数（0～4枚）である。副露済みの牌を伏せ牌の正解へ重ねて含めない。

学習時は、正解の枚数を5要素で表す。2枚なら[0,0,1,0,0]、0枚なら[1,0,0,0,0]。全体では3人×34種類×5通り＝510要素。出力も各牌の0～4枚それぞれの見込みであり、出力の5個は合計1になる確率であって、通常はワンホットではない。

入力Xの形は（局面数,410）、保存教師Yの形は（局面数,3,34）、学習中の正解表現と出力は（局面数,3,34,5）。相手の実手牌は教師・評価にだけ使い、公開入力だけを受け取る保存モデルの呼び出しに渡さない。今回の学習損失は枚数分類のみで、向聴・役・ロン・将来ターン数は直接の学習対象ではない。

## 7．先生の「34のワンホット」「5ビットが2つ」への回答

先生の意図を断定はできないが、入力表現と教師表現を混同していないか、図の箱や次元の意味が本当か、という確認だと考えられる。実装に照らした回答は次のとおり。

1. 旧 `discard_sequence` 方式には、捨て牌1枚を34要素のワンホットで表す処理がある。24枠を確保し、各枠にツモ切りかどうかの1要素を添えるため、1相手につき24×35要素。空き枠の34要素はすべて0。この履歴部分は今回の正式比較に使っていない。
2. 今回の正式比較は `counts` 方式。捨て牌を34種類ごとの「枚数」に集計する。三萬が2枚なら三萬の欄は2になり、ワンホットとは呼ばない。
3. 5要素のワンホットは、教師の0～4枚の5分類を表すためのもの。`train.py` の `tf.one_hot(y,5)` が該当する。「5ビットの入力が2つ」という構成ではない。「5要素」と書く方が正確である。
4. 研究側の基本経路と周辺経路は、どちらも最終的に5分類の点数を出して足し合わせる。しかし、これは二つの5ビット入力ではない。基本の出力510個を3×34×5に並べ直し、周辺経路の各5分類点数を加える構造である。

**先生への説明文：**
「今回の比較モデルでは、捨て牌は34種類ごとの枚数で入力しています。1枚ずつ34要素のワンホットにするのは旧履歴方式です。また、5要素のワンホットは相手がその牌を0～4枚のどれだけ持つかという正解を表し、入力に5ビットのワンホットが2つあるわけではありません。図を入力410項目、教師3×34個、出力3×34×5通りとして修正しました。」

## 8．画像の新しい意味

これまでの画像は手牌の一致率そのものではなく、推定向聴・立直・仮手牌内ロン割合などを混ぜた経験的な点数で切り替わっていた。表示中の点数を、実際の的中率として扱わない。

|画像|新しい状態|解釈|
|---|---|---|
|1|まだ判断できません|予測不能はこの1段階だけ。情報不足や計算対象外を含む|
|2|完成まで段階が残っています〈推定〉|四向聴以上|
|3|手の形が整い始めています〈推定〉|三向聴相当|
|4|完成に近づいています〈推定〉|二向聴相当|
|5|イーシャンテン相当〈推定〉|テンパイまで形をあと1段階進める|
|6|テンパイの可能性〈推定〉|候補の形はあと1枚で和了形。役・フリテンは別確認|
|7|立直を確認|公開情報で確認できるテンパイ|

立直は公開の事実を優先する。それ以外は既存の16組の候補の向聴数の中央値を使い、中央値が0.5など段階の境界にあるときは、完成から遠い方へ丸める。配牌直後、伏せ牌と公開した組を合わせて13枚相当でない処理中、公開打牌と候補が食い違って不確かさが増した場合などは画像1にする。更新中は古い推定を現在の推定として見せない。

これは表示方法の実装であり、7段階の分類精度を検証した成果ではない。推定テンパイと公開立直は区別する。現行の粗い候補生成では、立直者の候補が必ずテンパイになる保証もない。

向聴数は和了形にどれくらい近いかを示し、「あと何ターンで上がるか」は示さない。必要な牌を引けるまでの回数や役の成立は別問題である。「まだ完成まで時間がかかる」と断言する代わりに「完成まで段階が残る」と表現する。具体的な将来ターン数を出す場合は、到達時点や終局による観測中断を定義した教師と評価を別途作る。

## 9．危険牌について現在言えること

開発100対局で条件を選び、別の最終200対局で、各局面128組の候補を用いて合法ロン可能な牌を判定した。相手の実手牌と実フリテンは正解にだけ使った。

|比較対象|警告的中率|危険牌の捕捉率|警告数|的中|誤警告|見逃し|
|---|---:|---:|---:|---:|---:|---:|
|現行画面の手牌予測モデルを検証用処理へ接続|11.9%|7.7%|1,134|135|999|1,608|
|今回の研究モデルを同じ検証用処理へ接続|10.5%|6.7%|1,106|116|990|1,627|

研究モデルの的中率95%区間は[8.5%,12.4%]。目標の80%以上・警告100件以上には届いていない。点推定も現行側より低く、危険牌通知の改善を確認した結果ではない。

この危険牌検証の対照は「現行の色入れ替え学習＋補正モデル」であり、前の表の通常の標準モデルとは別物。標準と研究の手牌比較と、現行と研究の危険牌比較を同じ対照実験として説明しない。GUIと仮手牌数なども異なるため、GUI画面そのものの警告精度として転用しない。

今後は、研究の最終目標に合わせ、同じ標準・研究を同じ危険牌処理につなぎ、警告の的中・見逃し・誤警告を比較する。また、牌別の枚数の平均から候補を作る現方式では手の組み合わせが崩れやすいため、候補の形の整合と、進行度の推定性能を確認する必要がある。

## 10．レジュメ用の図

`figures/` に、PNG（貼付用）とSVG（拡大用）を保存した。

1. `01_入力と教師データ`：見える情報→予測→相手手牌、正解は学習時だけ。
2. `02_枚数とワンホットの違い`：34種類の枚数と、5要素の正解の違い。
3. `03_周辺牌を見る工夫`：五萬に三・四・六・七萬の河枚数を対応付ける。
4. `04_進行度の7段階`：新しい画像の意味。画面そのもののスクリーンショットではない。
5. `05_手牌予測の比較結果`：改善量を過大に見せない、0起点の比較。

図内の例示は説明用と明記し、実測の比較値と混ぜない。再作成は `python build_materials.py`。各図の説明文は `図の貼付文.md` にある。

## 11．実装と、画面で使われるモデルの区別

Python側の `pifw_live.py` に進行度の状態名・段階を追加し、候補牌の省略をやめて伏せ牌枚数と同じ枚数を保持する。Unity側は画像の切替をその進行度へ変更し、点数・牌ごとの保有割合・未検証の巡数表示を外す。既存の画像と音源を再利用する。7段階の性能が高いと検証されたわけではないため、詳細画面に試験表示と記載する。

現在の画面の既定モデルは `pifw_research_suit_base500_cal100` であり、今回評価した `plain_river1000_20261222` の研究モデルへ自動的に置き換わってはいない。最新モデルは410項目、既定画面モデルは別形式。GUIの公開文脈には点数・本場・一発などの必要項目を渡す追加対応が必要であり、欠けた項目を勝手に0で埋めて同じモデル入力と見なさない。

Unityの適用状況・確認範囲は `実装確認.json` と `gui_change.json` を参照。今回、段階の単体テスト3件と公開入力・表示の結合テスト3件が通り、選択済み標準・研究の保存モデルで入出力を確認した。Unityの既存プロジェクトと同じ参照設定で、変更後のソースを含むC#一式のコンパイルも成功し、Dドライブの使用中プロジェクトへ表示変更を適用した。実機のUnity画面での見た目や対局動作は未確認。今回、再学習や最終評価のやり直しは行っていない。

## 実装で確認した根拠

- `plain_river1000_20261222/network.py`：入力、周辺牌4項目、3×34×5の出力。
- 同 `train.py`：公開入力410項目、整数教師3×34、5分類への変換。
- 同 `study.py` と `history_joint2000/data.py`：基本390項目に公開20項目を連結。
- `pifw_tehai_yosoku.py`：基本入力の並び、旧捨て牌履歴の34要素＋ツモ切り印。
- 同実験の `results.json`・`completion.json`・6モデルの `complete.json`：比較結果と完了記録。
- `ron_compare_plain_river_20261222/検証結果.md`・`results.json`：危険牌通知の未達結果。

6モデルの重みファイルが完了記録のハッシュと一致し、保存モデルが存在すること、既存比較結果と報告書のハッシュが完了記録と一致することを今回確認した。詳細は `資料根拠の確認.json`。
'''
(OUT/'研究の現状とレジュメ用説明.md').write_text(report, encoding='utf-8')
captions = '''# 図の貼付文

図1　手牌予測モデルの入力と教師データ。自分の手牌と公開された情報を410個の数値として入力し、相手3人の牌の種類別所持枚数を予測する。相手の実手牌は学習と評価の答え合わせにだけ使う。

図2　牌の種類別枚数と、正解を表す5要素の違い。今回の入力では捨て牌を34種類の枚数に集計する。5要素の正解は、相手が各牌を0～4枚のどれだけ持っていたかを表す。

図3　予測対象の五萬と周辺牌の関係。標準にも全種類の河枚数は入力されている。本研究では、同色の±1・±2の牌の河枚数を対象牌に対応付け、共通の小さな処理で学習する。図の枚数は説明例。

図4　画像による進行度表示の対応。予測不能を1段階にまとめ、候補手牌の形の近さと、公開された立直を区別する。向聴数は実際に必要なターン数ではなく、各段階の推定性能は未評価。

図5　同条件で学習した標準モデルと研究モデルの平均一致枚数。別の最終200対局・6,400局面・19,200相手手牌を、初期値3回で評価した平均。横線は対局単位の95%区間。差は約0.070枚で、小幅な改善を確認した。危険牌通知の改善を表す図ではない。
'''
(OUT/'図の貼付文.md').write_text(captions, encoding='utf-8')
print('Created report, complete numerical sample, input list, and five PNG/SVG figures.')
