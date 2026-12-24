import pickle, sys; sys.argv.append(sys.argv[1]); from analyze import *; import json
A = pickle.load(open(sys.argv[1], 'rb')); H = honitsu(0)
R = json.load(open('results.json')); rng = np.random.default_rng(0)
for lab, D in (('前半', A), ('後半', pickle.load(open(sys.argv[2], 'rb')))):
    for name, f in (('染め手（厳しい条件）', lambda ms, d, c: (len(d) >= 9 or len(ms) >= 3) and H(ms, d, c)),):
        z = measure(D, '染め手', f); s = z.sum(0); g = z[:, 0].astype(int); g -= g.min(); G = g.max() + 1; Q = np.stack([np.bincount(g, z[:, j], G) for j in (2, 3, 6, 7)], 1); W = rng.multinomial(G, np.ones(G) / G, 2000) @ Q; o = dict(shown=int(s[1]), shown_rate=float(s[1] / (4 * len(D))), wins=int(s[2]), hit=float(s[3] / s[2]), hit_ci=np.percentile(W[:, 1] / W[:, 0], [2.5, 97.5]).tolist(), found=float(s[7] / s[6]), within1=float(s[10] / s[1]), within2=float(s[12] / s[1])); print(lab, name, o)
R['yaku'][name] = o; json.dump(R, open('results.json', 'w'), ensure_ascii=False, indent=1)
