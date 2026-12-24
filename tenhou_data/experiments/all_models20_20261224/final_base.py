"""危険牌の共通特徴量を最終評価の対局で作る（前回と同じ計算）。"""
from core import *
sys.path.insert(0, str(RON)); from features import features
d = HERE / 'cache/final'; a = {k: np.load(d / f'{k}.npy') for k in ('x', 'events')}; full = []
for g in read(HERE / 'final_complete.json')['games']:
    with np.load(HERE / 'data/final' / (g + '.npz')) as z: full.append(z['extra'])
extra = np.concatenate(full); out = []
for i in range(0, len(extra), 1000):
    f, names = features(a['x'][i:i + 1000], extra[i:i + 1000], a['events'][i:i + 1000], np.zeros((len(extra[i:i + 1000]), 3, 34, 5), np.float32)); out.append(f)
assert names == read(RON / 'cache/columns.json'); write(d / '../final_f.npy', np.concatenate(out)); print('final', len(extra))
