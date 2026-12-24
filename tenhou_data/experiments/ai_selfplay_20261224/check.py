"""記録の確認：136枚の保存、打牌ごとの手出し／ツモ切り、鳴き・リーチ・和了の機会。使い方：python check.py フォルダ"""
import json, sys, re, os
from collections import Counter
from pathlib import Path
sys.path.insert(0, '/home/p-user/WSL/AI-0810')
HON = ['tn', 'nn', 'sy', 'pe', 'hk', 'ht', 'ty']
def parse(s):
    z = s.split(' ')[:15]; return [[HON.index(q) + 27 if q in HON else 'mps'.index(q[1]) * 9 + int(q[0]) - 1 for q in re.findall('..', a)] for a in z]
def shanten(h, melds):                                  # 一般形・七対子・国士。0＝テンパイ、-1＝和了
    c = [0] * 34
    for t in h: c[t] += 1
    best = 8
    def rec(i, m, d, p):
        nonlocal best
        while i < 34 and not c[i]: i += 1
        if i == 34: best = min(best, 8 - 2 * m - min(d, 4 - m) - p); return
        if m < 4:
            if c[i] >= 3: c[i] -= 3; rec(i, m + 1, d, p); c[i] += 3
            if i < 27 and i % 9 < 7 and c[i + 1] and c[i + 2]:
                for k in (0, 1, 2): c[i + k] -= 1
                rec(i, m + 1, d, p)
                for k in (0, 1, 2): c[i + k] += 1
        if c[i] >= 2:
            c[i] -= 2
            if not p: rec(i, m, d, 1)
            if m + d < 4: rec(i, m, d + 1, p)
            c[i] += 2
        if i < 27 and m + d < 4:
            for k in (1, 2):
                if i % 9 + k < 9 and c[i + k]: c[i] -= 1; c[i + k] -= 1; rec(i, m, d + 1, p); c[i] += 1; c[i + k] += 1
        x = c[i]; c[i] = 0; rec(i + 1, m, d, p); c[i] = x
    rec(0, melds, 0, 0)
    if not melds:
        pairs = sum(x >= 2 for x in c); best = min(best, 6 - pairs + max(0, 7 - sum(x > 0 for x in c)))
        y = [c[t] for t in range(34) if t >= 27 or t % 9 in (0, 8)]; best = min(best, 13 - sum(x > 0 for x in y) - any(x >= 2 for x in y))
    return best
def load(f):
    """全盤面を読む。鳴いた牌は書き出しでは1mに化けるため、鳴きだけは画面用の記録から読み、手牌・山・河は両方が一致することを確かめる。"""
    f = Path(f); r = json.loads(f.read_text()); log = re.sub(r'\x1b\[[0-9;]*m', '', f.with_suffix('.log').read_text()); B = [b.split('\n=')[0] for b in log.split('Input:showboard')[1:]]; S = [parse(s) for s in r['states']]
    assert len(B) == len(S)
    for s, b in zip(S, B):
        z = {int(m[1]) - 1: parse(m[2].replace('*', '').replace(',', '') + ' ')[0] for m in re.finditer(r'^p(\d+),(.*)$', b, re.M)}
        assert all(s[k] == z.get(k, []) for k in range(11)) and all(len(s[k]) == len(z.get(k, [])) for k in range(11, 15))
        for k in range(11, 15): s[k] = z.get(k, [])
    return r, S
if __name__ == '__main__':
    for f in sorted(Path(sys.argv[1]).glob('round_*.json')):
        r, S = load(f); bad = 0; te = ts = calls = odd = 0; drawn = {0: S[0][0][-1]}; first = Counter(S[0][4]) ; minsh = [9] * 4
        for s in S: bad += sorted(sum(s, [])) != sorted(list(range(34)) * 4)
        for a, b, (pn, _) in zip(S, S[1:], r['moves']):
            for p in range(4):
                if len(b[5 + p]) > len(a[5 + p]):               # 打牌
                    t = b[5 + p][-1]; odd += p != pn - 1 or Counter(a[p]) - Counter([t]) != Counter(b[p]) or b[5 + p][:-1] != a[5 + p]
                    if p in drawn: ts += drawn[p] == t; te += drawn[p] != t
                    else: te += 1                                 # 鳴いた直後は必ず手出し
                    drawn.pop(p, None); minsh[p] = min(minsh[p], shanten(b[p], len(b[11 + p]) // 3))
                if len(b[11 + p]) > len(a[11 + p]): calls += 1; drawn.pop(p, None)
            if len(b[9]) < len(a[9]):                               # カンの後に王牌から引いた牌
                g = [p for p in range(4) if len(b[p]) % 3 == 2]; odd += len(g) != 1
                if g: drawn[g[0]] = b[g[0]][-1]
            if len(b[4]) < len(a[4]):
                g = [p for p in range(4) if len(b[p]) % 3 == 2]; odd += len(g) != 1 or len(a[4]) - len(b[4]) != 1
                if g: drawn[g[0]] = a[4][-1]; odd += b[g[0]][-1] != a[4][-1]
        log = f.with_suffix('.log').read_text(); w = lambda k: len(re.findall(k, log)); end = S[-1]
        print(f.name, r['end'], '枚数の不一致', bad, '判定できない動き', odd, '打牌', te + ts, '手出し', te, 'ツモ切り', ts, '鳴き', calls, '山の残り', len(end[4]), 'リーチの機会', w('立直可能'), 'リーチ中', w('立直中'), 'ツモの機会', w('ツモ可能'), 'ロンの機会', w('ロン可能'), '最小シャンテン', minsh)
