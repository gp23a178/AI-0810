"""巡目に応じた、捨て方の要素の強さ（リーチ・鳴きなし）。学習で使った式そのまま。"""
import subprocess
from pathlib import Path
OUT = Path(__file__).resolve().parent; W, H, L, R, T, B = 1000, 480, 90, 40, 70, 80; N = 17
near = [min(max((t - 4) / 8, 0), 1) for t in range(N + 1)]; honor = [1 - .7 * min(max((t - 6) / 7, 0), 1) for t in range(N + 1)]
X = lambda t: L + t * (W - L - R) / N; Y = lambda v: H - B - v / 1.05 * (H - T - B)
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="\'Yu Gothic\',Meiryo,\'Noto Sans CJK JP\',sans-serif" font-weight="500" fill="#191919">', f'<rect width="{W}" height="{H}" fill="#fff"/>']
for v in (0, .2, .4, .6, .8, 1): s += [f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e4e4e4"/>', f'<text x="{L - 12}" y="{Y(v) + 6:.1f}" text-anchor="end" font-size="18">{v:.1f}</text>']
s.append(f'<path d="M{L} {T - 8}V{H - B}H{W - R + 8}" fill="none" stroke="#191919" stroke-width="2"/>')
for t in range(N + 1): s.append(f'<text x="{X(t):.1f}" y="{H - B + 27}" text-anchor="middle" font-size="18">{t}</text>')
s += [f'<text x="{(L + W - R) / 2}" y="{H - 16}" text-anchor="middle" font-size="20">巡目</text>', f'<text transform="translate(26 {(T + H - B) / 2}) rotate(-90)" text-anchor="middle" font-size="20">強さ</text>']
for (name, v, c, dash), x in zip((('±1・±2の捨て方', near, '#1f6fd6', ''), ('序盤の字牌の捨て方', honor, '#8a4fc4', '10 6')), (330, 640)):
    s += [f'<polyline points="{" ".join(f"{X(t):.1f},{Y(k):.1f}" for t, k in enumerate(v))}" fill="none" stroke="{c}" stroke-width="3.2" stroke-dasharray="{dash}"/>'] + [f'<circle cx="{X(t):.1f}" cy="{Y(k):.1f}" r="4.6" fill="{c}"/>' for t, k in enumerate(v)] + [f'<line x1="{x}" x2="{x + 44}" y1="30" y2="30" stroke="{c}" stroke-width="3.2" stroke-dasharray="{dash}"/><text x="{x + 54}" y="37" font-size="20">{name}</text>']
svg = OUT / '図_巡目と強さ.svg'; svg.write_text('\n'.join(s + ['</svg>']), encoding='utf-8'); win = lambda p: subprocess.check_output(['wslpath', '-w', str(p)], text=True).strip(); png = svg.with_suffix('.png'); png.unlink(missing_ok=True)
subprocess.run(['/mnt/c/Program Files/Google/Chrome/Application/chrome.exe', '--headless=new', '--disable-gpu', '--no-first-run', '--hide-scrollbars', '--force-device-scale-factor=2', f'--window-size={W},{H}', r'--user-data-dir=C:\Windows\Temp\lr_chrome_pdf', '--screenshot=' + win(png), 'file:' + win(svg).replace(chr(92), '/')], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=90); assert png.exists()
