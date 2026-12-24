import pickle, sys; sys.argv.append(sys.argv[1]); from analyze import *
A = pickle.load(open(sys.argv[1], 'rb')); H = honitsu(0)
for n, f in (('染め手', H), ('対々和', toitoi), ('タンヤオ', tanyao)):
    for m, q in ((2, 0), (2, 6), (2, 9), (2, 12), (3, 0), (3, 9)):
        z = measure(A, n, lambda ms, d, c: len(ms) >= m and len(d) >= q and f(ms, d, c)).sum(0); print(n, f'鳴き{m}回以上・打牌{q}以上', '出た人', int(z[1]), '和了', int(z[2]), '的中', round(z[3] / z[2], 3), '見つけた', round(z[7] / z[6], 3))
