"""engineの記録を天鳳の牌譜と同じXMLに変換する。人間の牌譜と同じ採点コードを通すため。
使い方：python convert.py 記録フォルダ 出力zip。1手ごとに、変換した牌譜の手牌・河・鳴きがengineの盤面と一致するか確かめる。"""
import sys, json, re, zipfile, hashlib; from pathlib import Path; from collections import Counter
from check import load
YAKU = {'立直': 1, '一発': 2, '門前清自摸和': 0, '断么九': 8, '平和': 7, '一盃口': 9, '嶺上開花': 4, '搶槓': 3, '海底撈月': 5, '河底撈魚': 6, '東': 14, '白': 18, '發': 19, '中': 20, 'ダブル立直': 21, '七対子': 22, '混全帯么九': 23, '一気通貫': 24, '三色同順': 25, '三色同刻': 26, '三槓子': 27, '対々和': 28, '三暗刻': 29, '小三元': 30, '混老頭': 31, '二盃口': 32, '純全帯么九': 33, '混一色': 34, '清一色': 35, '字一色': 42, '緑一色': 43, '清老頭': 44}
def ext(s):
    s = s.rstrip('\n').split(' ')[-1]; n = ord(s[0]) - 48; out = []; i = 1
    for _ in range(n):
        neg = big = False; v = 0
        if s[i] == '-': neg = True; i += 1
        while s[i] < '0': v = v * 8 + ord(s[i]) - 33; i += 1
        v += ord(s[i]) - 48; i += 1; out.append(-v if neg else v)
    return out
def convert(f):
    r, S = load(f); X = [ext(s) for s in r['states']]; assert all(len(x) == 26 for x in X); made = Counter(); T = []; odd = Counter()
    def new(k): made[k] += 1; assert made[k] <= 4; return k * 4 + made[k] - 1
    H = [[new(k) for k in S[0][p][:13]] for p in range(4)]; R = [[] for _ in range(4)]; M = [[] for _ in range(4)]; last = [None] * 4; dora = [new(S[0][10][0])]
    T.append(f'<INIT seed="0,0,0,0,0,{dora[0]}" ten="250,250,250,250" oya="0" ' + ' '.join(f'hai{p}="{",".join(map(str, H[p]))}"' for p in range(4)) + '/>')
    def draw(p, k): i = new(k); H[p].append(i); last[p] = i; T.append(f'<{"TUVW"[p]}{i}/>')
    def pick(p, k, prefer=None):
        if prefer is not None and prefer // 4 == k: H[p].remove(prefer); return prefer
        i = next(i for i in H[p] if i // 4 == k and i != last[p]) if any(i // 4 == k and i != last[p] for i in H[p]) else next(i for i in H[p] if i // 4 == k); H[p].remove(i); return i
    draw(0, S[0][0][13]); src = None; reach = [0] * 4; win = None
    for n, (a, b) in enumerate(zip(S, S[1:])):
        final = n == len(S) - 2 and 'Win' in r['end']; bits = X[n + 1][14]
        for p in range(4):
            g = len(b[11 + p]) - len(a[11 + p])
            if g:                                                             # 鳴き
                gone = [q for q in range(4) if len(b[5 + q]) < len(a[5 + q])]; add = Counter(b[11 + p]) - Counter(a[11 + p])
                if g == 1:                                                    # 加槓
                    k = next(iter(add)); i = pick(p, k); j = next(j for j, m in enumerate(M[p]) if m[0] == 'pon' and m[1][0] // 4 == k); rel = M[p][j][2]; M[p][j] = ('kakan', [k * 4 + z for z in range(4)], rel); m = (k * 3 << 9) | ((i % 4) << 5) | 16 | rel
                elif g == 4 and not gone:                                      # 暗槓
                    k = next(iter(add)); [pick(p, k) for _ in range(4)]; M[p].append(('ankan', [k * 4 + z for z in range(4)], 0)); m = k * 4 << 8
                else:
                    q = gone[0]; c = R[q].pop(); assert src == (q, c); rel = (q - p) % 4; own = add - Counter([c // 4])
                    ids = sorted([pick(p, k) for k in own.elements()] + [c])
                    if g == 4: m = (c << 8) | rel; M[p].append(('daiminkan', ids, rel))
                    elif len(add) == 1: k = c // 4; free = next(z for z in range(4) if k * 4 + z not in ids); m = ((k * 3 + ids.index(c)) << 9) | (free << 5) | 8 | rel; M[p].append(('pon', ids, rel))
                    else: assert rel == 3; k = ids[0] // 4; m = ((((k // 9) * 7 + k % 9) * 3 + ids.index(c)) << 10) | sum((ids[z] % 4) << (3 + 2 * z) for z in range(3)) | 4 | rel; M[p].append(('chi', ids, rel))
                last[p] = None; T.append(f'<N who="{p}" m="{m}"/>'); odd[M[p][-1][0] if g != 1 else 'kakan'] += 1
        for p in range(4):
            if len(b[5 + p]) > len(a[5 + p]):                                # 打牌
                i = pick(p, b[5 + p][-1], last[p]); R[p].append(i); last[p] = None; src = (p, i); T.append(f'<{"DEFG"[p]}{i}/>')
            if bits >> p & 1 and not reach[p]:                                # engineは打牌の後にリーチを決める。牌譜では打牌の直前に宣言する
                assert src[0] == p; reach[p] = 1; j = max(z for z, t in enumerate(T) if re.fullmatch(rf'<{"DEFG"[p]}\d+/>', t)); T.insert(j, f'<REACH who="{p}" step="1"/>'); T.insert(j + 2, f'<REACH who="{p}" ten="" step="2"/>'); odd['reach'] += 1
        for k in b[10][len(a[10]):]: i = new(k); dora.append(i); T.append(f'<DORA hai="{i}"/>')
        if len(b[4]) < len(a[4]) or len(b[9]) < len(a[9]):                 # ツモ・カンの後の補充（ドラの追加だけなら引かない）
            p = [p for p in range(4) if len(b[p]) > len(H[p])]; assert len(p) == 1 and len(b[p[0]]) == len(H[p[0]]) + 1; draw(p[0], b[p[0]][-1])
        if final:
            w = int(r['end'][r['end'].index('P_Win') - 1]) - 1; lost = [q for q in range(4) if len(b[5 + q]) < len(a[5 + q])]; log = Path(f).with_suffix('.log').read_text(); y = re.findall(r'^ {2}(\S+) +\d+翻', log[log.rindex('上がりそうなプレイヤの得点'):], re.M) if '上がりそうなプレイヤの得点' in log else []; codes = sorted({YAKU[v] if v != "役牌" else 10 + w for v in y if 'ドラ' not in v})
            if lost: q = lost[0]; i = R[q].pop(); assert src == (q, i); H[w].append(i)
            else: q = w; i = last[w]
            win = dict(who=w, source=q, yaku=codes, names=y); T.append(f'<AGARI who="{w}" fromWho="{q}" hai="{",".join(map(str, sorted(H[w])))}" machi="{i}" m="{",".join(re.findall(chr(34) + "(.*?)" + chr(34), " ".join(re.sub("who=.*? ", "", t) for t in [])))}" yaku="{",".join(f"{c},1" for c in codes)}"/>')
        for p in range(4): assert Counter(i // 4 for i in H[p]) == Counter(b[p]) and [i // 4 for i in R[p]] == b[5 + p] and sorted(i // 4 for m in M[p] for i in m[1]) == sorted(b[11 + p]), (str(f), n, p)
    # 和了者の鳴きは、その局で最後に残った形で書く
    if win:
        ms = []
        for t in T:
            z = re.fullmatch(r'<N who="(\d)" m="(\d+)"/>', t)
            if z and int(z[1]) == win['who']:
                m = int(z[2])
                if m & 4 == 0 and m & 24 == 16: ms = [x for x in ms if not (x & 4 == 0 and x & 24 == 8 and (x >> 9) // 3 == (m >> 9) // 3)]
                ms.append(m)
        T[-1] = re.sub(r' m="[^"]*"', f' m="{",".join(map(str, ms))}"', T[-1])
    else: T.append('<RYUUKYOKU/>')
    return '<mjloggm ver="2.3"><GO type="9" lobby="0"/>' + ''.join(T) + '</mjloggm>', win, odd
if __name__ == '__main__':
    sys.path[:0] = ['..', '../history_joint2000', '../../..']; from common import SEED; G = []; total = Counter(); yaku = Counter(); wins = []
    with zipfile.ZipFile(sys.argv[2], 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(Path(sys.argv[1]).glob('round_*.json')):
            x, w, o = convert(f); total.update(o); x = x.encode(); z.writestr(f.stem + '.xml', x); views = {}; i = 0
            while len(views) < 4:                                            # 4人それぞれの視点を1回ずつ使う
                g = f'{f.stem}_{i}'; views.setdefault(int.from_bytes(hashlib.sha256(f'{SEED}:{g}'.encode()).digest()[:8], 'big') % 4, g); i += 1
            G.append(dict(round=f.stem, views=[dict(game_id=views[v], source_zip=str(Path(sys.argv[2]).resolve()), member=f.stem + '.xml', xml_sha256=hashlib.sha256(x).hexdigest()) for v in range(4)], win=w))
            if w: yaku.update(w['names']); wins.append('ツモ' if w['who'] == w['source'] else 'ロン')
    json.dump(G, open(sys.argv[2] + '.json', 'w'), ensure_ascii=False, indent=1); print(len(G), '局を変換。全手で盤面が一致', dict(total), Counter(wins), dict(yaku))
