"""入れる要素→モデル→できること、の図を2枚描く（SVGとPNG）。"""
import subprocess
from pathlib import Path
OUT = Path(__file__).resolve().parent; W = 1180
GRAY, RIVER, NEW, PRED, WHITE = ('#f3f4f6', '#6b7280'), ('#e4f5ec', '#1f9d63'), ('#e4eefc', '#1f6fd6'), ('#fff6d9', '#a87400'), ('#ffffff', '#191919')   # 緑・青は精度のグラフの河考慮・本研究と同じ色
def box(x, y, w, h, text, c, size=20, bold=False):
    L = text.split('\n'); s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{c[0]}" stroke="{c[1]}" stroke-width="2"/>'
    for i, t in enumerate(L): s += f'<text x="{x + w / 2}" y="{y + h / 2 + (i - (len(L) - 1) / 2) * size * 1.4 + size * .36:.1f}" text-anchor="middle" font-size="{size}" font-weight="{700 if bold else 500}">{t}</text>'
    return s
def arrow(x1, y1, x2, y2, c='#191919'):
    k = c[1:]; return f'<defs><marker id="m{k}" markerUnits="userSpaceOnUse" markerWidth="14" markerHeight="14" refX="12" refY="6" orient="auto"><path d="M0,0 L12,6 L0,12 z" fill="{c}"/></marker></defs><line x1="{x1}" y1="{y1:.1f}" x2="{x2}" y2="{y2:.1f}" stroke="{c}" stroke-width="2.2" marker-end="url(#m{k})"/>'
def draw(name, rows, model, mid, last, legend):
    bh, gap, top = 72, 16, 62; n = len(rows); H = top + n * (bh + gap) + 50; body = n * (bh + gap) - gap; mh = 300; my = top + (body - mh) / 2
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="\'Yu Gothic\',Meiryo,\'Noto Sans CJK JP\',sans-serif" fill="#191919">', f'<rect width="{W}" height="{H}" fill="#fff"/>']
    s += [f'<text x="{x}" y="36" text-anchor="middle" font-size="22" font-weight="700">{t}</text>' for x, t in ((195, '入れる要素'), (625, 'モデル'), (1000, 'できること'))]
    for i, (t, c) in enumerate(rows): y = top + i * (bh + gap); s += [box(15, y, 360, bh, t, c), arrow(375, y + bh / 2, 520, my + mh * (i + .5) / n, c[1])]
    s += [box(520, my, 210, mh, model, WHITE, 26, True), box(840, my + 10, 320, 110, mid, PRED, 21), arrow(730, my + 65, 840, my + 65), arrow(1000, my + 120, 1000, my + 175), box(840, my + 175, 320, 115, last, PRED, 24, True)]
    x = 60
    for t, c in legend: s.append(f'<rect x="{x}" y="{H - 38}" width="26" height="20" rx="4" fill="{c[0]}" stroke="{c[1]}" stroke-width="2"/><text x="{x + 36}" y="{H - 21}" font-size="19" font-weight="500">{t}</text>'); x += 36 + 19 * len(t) + 50
    svg = OUT / f'{name}.svg'; svg.write_text('\n'.join(s + ['</svg>']), encoding='utf-8'); win = lambda p: subprocess.check_output(['wslpath', '-w', str(p)], text=True).strip(); png = OUT / f'{name}.png'; png.unlink(missing_ok=True)
    subprocess.run(['/mnt/c/Program Files/Google/Chrome/Application/chrome.exe', '--headless=new', '--disable-gpu', '--no-first-run', '--hide-scrollbars', '--force-device-scale-factor=2', f'--window-size={W},{H}', r'--user-data-dir=C:\Windows\Temp\lr_chrome_pdf', '--screenshot=' + win(png), 'file:' + win(svg).replace(chr(92), '/')], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=90); assert png.exists(); print(name)
draw('図_手牌予測の流れ', [('自分の手牌・ドラ表示牌', GRAY), ('全員の河・鳴き・リーチ', GRAY), ('残り枚数・点数・場風など', GRAY), ('±1・±2の河の枚数', RIVER), ('±1・±2の捨て方\n（終盤ほど強く）', NEW), ('序盤の字牌の捨て方\n（序盤ほど強く）', NEW)], '手牌予測\nモデル', '牌ごとの\n0～4枚の確率', '相手3人の\n手牌を予測', [('3モデル共通', GRAY), ('河考慮・本研究', RIVER), ('本研究のみ', NEW), ('予測結果', PRED)])
draw('図_危険牌表示の流れ', [('現物・スジ・残り枚数', GRAY), ('リーチ・鳴き・巡目', GRAY), ('±1・±2の河と捨て方', GRAY), ('手牌予測\n（牌ごとの0～4枚の確率）', PRED), ('相手のテンパイ確率', PRED)], '危険牌\nモデル', '牌ごとの\nロンされる確率', '10%以上の牌を\n危険牌として表示', [('盤面の情報', GRAY), ('予測結果', PRED)])
