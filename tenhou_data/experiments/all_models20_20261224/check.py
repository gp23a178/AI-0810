"""学習前の確認：入力の区別、公開情報だけか、情報を消した版が本当に見ていないか。"""
from core import *
import sys, time, tempfile
which = sys.argv[1]
if which == 'hand':
    import hand, tensorflow as tf
    a = hand.load('hand_development'); ix = slice(0, 64); rng = np.random.default_rng(0)
    for c in ('standard', 'old', 'research', 'nocut'):
        m = hand.make(c, 1)
        for v in m.trainable_variables: v.assign_add(tf.random.normal(v.shape, stddev=.02, seed=1))
        g, t, s = hand.pack(a, ix, c); p = m((g, t, s)).numpy(); assert np.allclose(np.exp(p).sum(-1), 1, atol=1e-5)
        b = dict(a); w = np.asarray(a['timing'][ix]); f = w.copy(); f[..., 0::2], f[..., 1::2] = w[..., 1::2], w[..., 0::2]    # 手出しとツモ切りを入れ替える
        b['timing'] = f; q = m(hand.pack(b, ix, c)).numpy(); same = np.allclose(p, q, atol=1e-5); assert same == (c == 'nocut'), c
        print(c, 'パラメータ', m.count_params(), '手出し・ツモ切りの入れ替えで', '変わらない' if same else '変わる')
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d: hand.train('research', 1, epochs=1, limit=6400, out=Path(d))
if which == 'state':
    d = HERE / 'cache/development'; g = read(RON / 'development_complete.json')['games'][0]; z = np.load(RON / 'data/development' / (g + '.npz')); n = len(z['x']); sf = np.load(d / 'sf.npy')[:n].astype(float); cols = read(HERE / 'cache/cut_columns.json')
    for r in range(n):                                            # 1局面ずつ素朴に数え直す
        for o in range(3):
            order = 0; hand_cuts = []; ri = False; after = 0
            for who, act, tile, flag, *_ in z['events'][r]:
                if act == 10 and who != o + 1: ri = True
                if act == 3 and who == o + 1: hand_cuts.append(not flag & 1); after += ri and not flag & 1
            e = [sum(hand_cuts), sum(hand_cuts) / max(1, len(hand_cuts))] + [float(len(hand_cuts) > k and hand_cuts[-1 - k]) for k in range(3)] + [after]
            assert np.allclose(sf[r, o, cols[:6]], e, atol=2e-3), (r, o, sf[r, o, cols[:6]], e)
    y = np.load(d / 'shanten.npy'); use = np.load(d / 'x.npy')[:, [208, 279, 350]] == 0
    print('手出しの数え方は一致。リーチしていない相手の割合 0/1/2/3以上', np.round(np.bincount(np.minimum(y, 3)[use]) / use.sum(), 3))
if which == 'danger':
    from danger import *
    for role in ('development',):
        d = HERE / 'cache' / role; n = len(np.load(d / 'x.npy', mmap_mode='r')); made = []
        for f in ('hand_research_0', 'tenpai_research_0', 'hand_nocut_0', 'tenpai_nocut_0', 'hand_old_0'):
            v = np.random.default_rng(1).random((n, 3, 34, 5) if 'hand' in f else (n, 3)).astype(np.float16); np.save(d / f'{f}.npy', v); made.append(d / f'{f}.npy')
        try:
            D = Data(role, 'research', 0); ids = np.arange(100, 164); x = D.f.get(100, 164); u = D.use[ids]; R = D.rows(ids, x, u); i, o, k = np.nonzero(u); w = len(NAMES)
            for q in range(0, len(i), 97):
                e = []
                for off in (-3, 0, 3, -2, -1, 1, 2):
                    z = k[q] + off; ok = off == 0 or (k[q] < 27 and 0 <= z < 27 and z // 9 == k[q] // 9); e.append(D.t[ids[i[q]], o[q], z] / 2 if ok else np.zeros(8))
                assert np.allclose(R[q, w:w + 56], np.concatenate(e)); assert np.allclose(R[q, w + 56:w + 61], D.h[ids[i[q]], o[q], k[q]]); assert np.isclose(R[q, -1], D.p[ids[i[q]], o[q]])
            for c in ('standard', 'oldhand', 'research', 'score', 'nocut'): print(c, '使う列', int(mask(c).sum()), '/', len(mask(c)))
            m = network('research', R.shape[1], 1); s = time.time(); predict(m, D); print('予測', round(time.time() - s, 1), '秒 列の対応は一致')
        finally:
            for p in made: p.unlink()
