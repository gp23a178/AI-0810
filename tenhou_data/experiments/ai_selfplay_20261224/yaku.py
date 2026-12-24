"""狙っている役：人間の確認と同じ関数・条件で数える。python yaku.py 変換zip 出力json"""
import sys, json, pickle, zipfile, numpy as np; from pathlib import Path
Y = Path(__file__).resolve().parents[2] / 'reports/yaku_check_20261224'; sys.path.insert(0, str(Y)); from extract_rounds import rounds
z = zipfile.ZipFile(sys.argv[1]); R = []
for i, n in enumerate(sorted(z.namelist())):
    for c in rounds(z.read(n)): c.pop('hand'); c.pop('melds'); c.pop('disc'); c['game'] = i; R.append(c)
p = Path(sys.argv[1] + '.pkl'); pickle.dump(R, open(p, 'wb')); out = sys.argv[2]; sys.argv[1:] = [str(p), str(p)]; from analyze import *
H = honitsu(0); rng = np.random.default_rng(0); O = {}
for label, n, f in (('タンヤオ', 'タンヤオ', tanyao), ('染め手（厳しい条件）', '染め手', lambda ms, d, c: (len(d) >= 9 or len(ms) >= 3) and H(ms, d, c)), ('対々和（表示しない）', '対々和', toitoi)):
    m = measure(R, n, f); s = m.sum(0); O[label] = dict(shown=int(s[1]), shown_rate=s[1] / (4 * len(R)), wins=int(s[2]), right=int(s[3]), yaku_wins=int(s[6]), found=int(s[7]))
sh = w = r = 0
for c in R:
    win = dict(c['win'])
    for q in range(4):                                       # 親の東は、engineでは場風として1回だけ数えられる
        if not c['log'][q]: continue
        need = set()
        for a, t in c['log'][q][-1][0]:
            if a != 'chi' and t >= 27: need |= ({t - 13} if t >= 31 else set()) | ({10 + (t - 27)} if t == 27 + (q - c['oya']) % 4 and t != 27 else set()) | ({14} if t == 27 else set())
        if need: sh += 1; w += q in win; r += q in win and need <= set(win[q])
O['役牌：完成'] = dict(shown=sh, shown_rate=sh / (4 * len(R)), wins=w, right=r); json.dump(dict(rounds=len(R), wins=sum(len(c['win']) for c in R), yaku=O), open(out, 'w'), ensure_ascii=False, indent=1)
for k, v in O.items(): print(k, v)
