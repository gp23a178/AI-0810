import pickle, sys, json, numpy as np
A = pickle.load(open(sys.argv[1], 'rb')); B = pickle.load(open(sys.argv[2], 'rb')); suit = lambda t: t // 9 if t < 27 else 3
def tiles(ms): return [t + i if a == 'chi' else t for a, t in ms for i in range(3)]
def honitsu(k):
    def f(ms, d, c):
        if len(ms) < 2: return False
        s = {suit(t) for t in tiles(ms)} - {3}
        if len(s) > 1: return False
        if not s: return False                                  # 字牌だけの鳴きは色が分からない
        return sum(suit(t) == next(iter(s)) for t in d) <= k
    return f
def toitoi(ms, d, c): return len(ms) >= 2 and all(a != 'chi' for a, _ in ms)
def tanyao(ms, d, c): return len(ms) >= 2 and all(t < 27 and 0 < t % 9 < 8 for t in tiles(ms))
def off_h(ms, c): s = next(iter({suit(t) for t in tiles(ms)} - {3})); return sum(n for t, n in enumerate(c) if suit(t) not in (3, s))
def off_t(ms, c): return sum(n for t, n in enumerate(c) if t >= 27 or t % 9 in (0, 8))
def off_p(ms, c): v = sorted(c, reverse=True); k = 4 - len(ms); return sum(max(0, 3 - x) for x in v[:k]) + max(0, 2 - v[k])
HIT = {'染め手': {34, 35, 42, 43}, '対々和': {28, 42, 44}, 'タンヤオ': {8}}; OFF = {'染め手': off_h, '対々和': off_p, 'タンヤオ': off_t}
def measure(R, name, f):
    rows = []                                                    # [game, 出た, 和了, 出たとき和了で的中, 出て最後も出ていて和了, その的中, 鳴き和了でその役, うち事前に出た, 鳴き2回以上の和了, そのうちその役, 1枚以内, 打牌数, 不一致枚数]
    for r in R:
        w = dict(r['win'])
        for p in range(4):
            L = r['log'][p]
            if not L: continue
            first = next((x for x in L if f(*x)), None); win = p in w; hit = win and bool(HIT[name] & set(w[p])); last = f(*L[-1]); two = len(L[-1][0]) >= 2; o = OFF[name](first[0], first[2]) if first else 0
            rows.append([r['game'], first is not None, first is not None and win, first is not None and hit, last and win, last and hit, hit, hit and first is not None, two and win, two and hit, first is not None and o <= 1, len(first[1]) if first else 0, first is not None and o <= 2])
    return np.array(rows, float)
if __name__ == '__main__':
    out = {}; print('前半：染め手の境目（その色を捨てた枚数 k 以下）')
    for k in (0, 1, 2, 3, 4, 99): z = measure(A, '染め手', honitsu(k)); s = z.sum(0); print(k, '表示', int(s[1]), '出た人の和了', int(s[2]), '的中', round(s[3] / s[2], 3), '最後も表示の的中', round(s[5] / s[4], 3), '見つけた割合', round(s[7] / s[6], 3))
    K = int(sys.argv[3]) if len(sys.argv) > 3 else None
    if K is None: sys.exit()
    rng = np.random.default_rng(0); players = 4 * len(B)
    for n, f in (('染め手', honitsu(K)), ('対々和', toitoi), ('タンヤオ', tanyao)):
        z = measure(B, n, f); g = z[:, 0].astype(int); g -= g.min(); G = g.max() + 1; S = np.stack([np.bincount(g, z[:, j], G) for j in range(z.shape[1])], 1); s = S.sum(0); W = rng.multinomial(G, np.ones(G) / G, 2000) @ S; ci = lambda a, b: np.round(np.percentile(W[:, a] / W[:, b], [2.5, 97.5]), 3).tolist()
        out[n] = dict(shown=int(s[1]), shown_rate=s[1] / players, wins=int(s[2]), hit=s[3] / s[2], hit_ci=ci(3, 2), last_wins=int(s[4]), last_hit=s[5] / s[4], last_ci=ci(5, 4), yaku_wins=int(s[6]), found=s[7] / s[6], found_ci=ci(7, 6), base=s[9] / s[8], win_rate=s[2] / s[1], within1=s[10] / s[1], within2=s[12] / s[1], turn=s[11] / s[1]); print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[n].items()})
    y = [0, 0, 0]
    for r in B:
        w = dict(r['win'])
        for p in range(4):
            L = r['log'][p]
            if not L: continue
            v = {31: 18, 32: 19, 33: 20}; own = 27 + (p - r['oya']) % 4; rd = 27 + r['wind']; need = set()
            for a, t in L[-1][0]:
                if a != 'chi' and t >= 27:
                    if t in v: need.add(v[t])
                    if t == own: need.add(10 + own - 27)
                    if t == rd: need.add(14 + rd - 27)
            y[0] += bool(need)
            if need and p in w: y[1] += 1; y[2] += need <= set(w[p]) or any(q >= 37 and q <= 51 for q in w[p])
    out['役牌'] = dict(shown=y[0], shown_rate=y[0] / players, wins=y[1], hit=y[2] / y[1]); print('役牌', out['役牌']); json.dump(dict(rounds=len(B), k=K, yaku=out), open('results.json', 'w'), ensure_ascii=False, indent=1)
