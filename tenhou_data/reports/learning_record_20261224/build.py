"""本文.mdの{{ }}に結果ファイルの数値を入れ、学習記録_20261224.md と .pdf を作る。使い方：python -B build.py"""
import json, hashlib; from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parents[1] / 'experiments'; J = lambda p: json.loads((E / p).read_text()); S = ('2026121301', '2026121302', '2026121303')
hum, pmc, cut = J('three_stage_20261224/results.json'), J('ai_selfplay_20261224/work/pmc200_full/hand/results.json'), J('cut_compare_20261224/results.json')
sh, sp = J('state_danger_20261224/results.json'), J('ai_selfplay_20261224/work/pmc200_full/danger/results.json'); assert pmc['games'] == sp['games'] == 200
def tab(head, rows, left=1): return '\n'.join(['|' + '|'.join(head) + '|', '|' + '|'.join(['---'] * left + ['---:'] * (len(head) - left)) + '|'] + ['|' + '|'.join(map(str, r)) + '|' for r in rows])
P = lambda x, n=1: f'{100 * x:.{n}f}%'; D = lambda c, k, n=3: f"{c['value']:+.{n}f} [{c[k][0]:+.{n}f}, {c[k][1]:+.{n}f}]"; V = ('plain', 'river', 'new')
def hand(R): return tab(['局面', '標準', '河考慮', '本研究', '伏せ牌の平均'], [[k] + [f"{o['models'][v]['percent']:.1f}%（{o['models'][v]['match']:.3f}枚）" for v in V] + [f"{o['mean_size']:.2f}枚"] for k, o in R['parts'].items()])
def cis(R): return tab(['局面', '相手の手牌数', '河考慮−標準（枚）', '本研究−河考慮（枚）', '本研究−標準（枚）'], [[k, f"{o['hands']:,}"] + [D(o['contrasts'][c], 'ci') for c in ('river-plain', 'new-river', 'new-plain')] for k, o in R['parts'].items()])
T = {'HAND_HUMAN': hand(hum), 'HAND_PMC': hand(pmc) + '\n\n全体では、本研究と標準・河考慮の差は誤差の範囲（付録B）。', 'HAND_CI': cis(hum), 'PMC_CI': cis(pmc)}
def cutrow(k, o):
    m = o['models']; c = next(iter(o['contrasts'].values())); a, b = m.values(); return [k, f"{a['percent']:.1f}%（{a['match']:.3f}枚）", f"{b['percent']:.1f}%（{b['match']:.3f}枚）", D(c, 'ci')]
T['CUT'] = (E / 'cut_compare_20261224/比較結果.md').read_text().split('\n\n')[2]
st = lambda k: (sh['stages']['標準'][k], sh['stages']['新'][k], sp['stages']['標準'][k], sp['stages']['新'][k]); W = ['人間：標準', '人間：今のモデル', 'PMC：標準', 'PMC：今のモデル']
T['STATE'] = tab(['項目'] + W, [[n] + [P(x) for x in st(k)] for n, k in (('4段階の正解率', 'four'), ('常に「まだ遠い」と答えた場合', 'always_far'), ('5段階にした場合の正解率', 'five'), ('テンパイを見つけた割合', 'tenpai_found'), ('「テンパイの可能性が高い」と表示した割合', 'shown0'), ('「テンパイの可能性が高い」の的中', 'right0'), ('「あと1枚」と表示した割合', 'shown1'), ('「あと1枚」の的中', 'right1'), ('「まだ遠い」と表示した割合', 'shown2'), ('「まだ遠い」の的中', 'right2'))] + [['テンパイを当てる性能（AP）'] + [f"{r['state']['全体']['tenpai_ap'][v]:.3f}" for r in (sh, sp) for v in ('標準', '新')], ['対数損失（小さいほど良い）'] + [f"{r['state']['全体']['loss'][v]:.4f}" for r in (sh, sp) for v in ('標準', '新')]]) + '\n\n「標準」は、手牌予測・点数差・一発・ダブルリーチを使わない比較用のモデル。リーチした相手は含まない。'
T['STATE_DIFF'] = D(sh['state']['全体']['contrasts']['新-標準'], 'simultaneous95', 4)
a, b = sh['danger'], sp['danger']
T['DANGER'] = tab(['項目', '人間', 'PMC'], [['捨てられる牌', f"{a['tiles']:,}件", f"{b['tiles']:,}件"], ['危険な牌', f"{a['dangerous']:,}件（{P(a['dangerous'] / a['tiles'], 2)}）", f"{b['dangerous']:,}件（{P(b['dangerous'] / b['tiles'], 2)}）"], ['AP：標準'] + [f"{r['ap']['標準']:.3f}" for r in (a, b)], ['AP：今のモデル [95%区間]'] + [f"{r['ap']['新']:.3f} [{r['ci']['新'][0]:.3f}, {r['ci']['新'][1]:.3f}]" for r in (a, b)]])
T['LEVELS'] = tab(['対局', '基準', '表示した牌の的中', '危険な牌の発見', '表示が出る局面', '出るときの平均枚数'], [[n, f'{float(k) * 100:.0f}%以上' + ('（採用）' if k == '0.1' else ''), P(o['新']['precision']), P(o['新']['recall']), P(o['新']['decisions']), f"{o['新']['tiles']:.1f}枚"] for n, r in (('人間', a), ('PMC', b)) for k, o in r['levels'].items()], 2)
T['DANGER_DIFF'] = D(a['contrasts']['新-標準'], 'simultaneous95', 4)
sel = J('state_danger_20261224/selection.json'); T['PLATT'] = '、'.join(f"初期値{s}は {sel['platt'][s][0]:.4f}・{sel['platt'][s][1]:+.4f}" for s in S) + '。'
files = [(n, s, f'{d}/{s}') for n, d in (('標準', 'plain_river1000_20261222/models/plain'), ('河考慮', 'plain_river1000_20261222/models/river'), ('本研究', 'three_stage_20261224/models')) for s in S] + [(n + x, s, f'state_danger_20261224/models/{d}_{s}{h}') for n, d, hs in (('相手情報', 'state_score', (('', ''), ('（前半で学習）', '_half0'), ('（後半で学習）', '_half1'))), ('危険牌', 'danger_research', (('', ''),))) for x, h in hs for s in S]
rows = []; C = {}
for n, s, d in files:
    c = J(d + '/complete.json'); h = hashlib.sha256((E / d / 'best.weights.h5').read_bytes()).hexdigest(); assert h == c['weights_sha256'], d; rows.append([n, s, f'`{h[:16]}`']); C[n, s] = {x['epoch']: x.get('development', x.get('development_nll')) for x in c['history']}, c['best_epoch']
T['HASH'] = '重みはどれも `best.weights.h5`。先頭16文字を示す。\n\n' + tab(['モデル', '初期値', 'ハッシュ'], rows, 3)
def curve(ns, ep): return tab(['モデル', '初期値', '最良の周'] + [f'{e}周' for e in ep], [[n, s, C[n, s][1]] + [f'{C[n, s][0][e]:.4f}' if e in C[n, s][0] else '－' for e in ep] for n in ns for s in S], 2)
T['CURVE_HAND'] = curve(('標準', '河考慮', '本研究'), (1, 2, 3, 5, 10, 20, 60, 120)); T['CURVE_STATE'] = curve(('相手情報', '相手情報（前半で学習）', '相手情報（後半で学習）'), (1, 2, 3, 4, 5, 6, 10, 20)); T['CURVE_DANGER'] = curve(('危険牌',), (1, 2, 5, 10, 15, 18, 19, 20))
m = (H / '本文.md').read_text()
for k, v in T.items(): assert m.count('{{%s}}' % k) == 1, k; m = m.replace('{{%s}}' % k, v)
assert '{{' not in m; (H / '学習記録_20261224.md').write_text(m)
from markdown_it import MarkdownIt
css = '''@page{size:A4;margin:15mm 13mm 16mm}body{font:9.5pt/1.65 "Yu Gothic","Meiryo","Noto Sans CJK JP",sans-serif;color:#1b1f24}h1{font-size:18pt;line-height:1.35;border-bottom:2px solid #1f4e79;padding-bottom:6px}h2{font-size:13.5pt;color:#1f4e79;border-bottom:1px solid #b8c7d6;margin-top:22px;break-after:avoid}h3{font-size:11pt;margin-top:15px;break-after:avoid}table{break-inside:avoid;border-collapse:collapse;width:100%;margin:8px 0 12px;font-size:8.3pt;line-height:1.45}th,td{border:1px solid #b9c0c7;padding:3px 6px;vertical-align:top;overflow-wrap:anywhere}th{background:#e8eef4;font-weight:600}thead{display:table-header-group}tr{break-inside:avoid}code{font:8.3pt Consolas,monospace;background:#f1f3f5;padding:0 3px;overflow-wrap:anywhere}li{margin:2px 0}'''
(H / 'print.html').write_text(f'<!doctype html><html lang="ja"><meta charset="utf-8"><title>学習と検証の記録 2026-12-24</title><style>{css}</style><body>' + MarkdownIt().enable('table').render(m)); print('作成', len(m), '文字、ハッシュ照合', len(rows), '件')
import subprocess; win = lambda p: subprocess.check_output(['wslpath', '-w', str(p)], text=True).strip(); pdf = H / '学習記録_20261224.pdf'; pdf.unlink(missing_ok=True)
subprocess.run(['/mnt/c/Program Files/Google/Chrome/Application/chrome.exe', '--headless=new', '--disable-gpu', '--no-first-run', r'--user-data-dir=C:\Windows\Temp\lr_chrome_pdf', '--no-pdf-header-footer', '--print-to-pdf=' + win(pdf), 'file:' + win(H / 'print.html').replace(chr(92), '/')], stderr=subprocess.DEVNULL, timeout=90)
assert pdf.stat().st_size > 100000; (H / 'print.html').unlink(); print('PDFを作成')
