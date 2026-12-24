"""今の本研究モデル（three_stage）の手牌予測を、相手情報・危険牌用の対局で計算。python hand_new.py train development"""
import sys, os; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'three_stage_20261224'))
from new_model import *
A = HERE.parent / 'all_models20_20261224'; RON = HERE.parent / 'ron_direct4000_20261223'
def link(role):
    d = HERE / 'cache' / role; d.mkdir(parents=True, exist_ok=True)
    for f in (A / 'cache' / role).glob('*.npy'):
        if not f.name.startswith(('hand_', 'tenpai_')) and not (d / f.name).exists(): os.symlink(f, d / f.name)
    c = HERE / 'cache/cut_columns.json'
    if not c.exists(): os.symlink(A / 'cache/cut_columns.json', c)
def run(role):
    if role != 'final': link(role)
    d = HERE / 'cache' / role; a = {k: np.load(d / f'{k}.npy', mmap_mode='r') for k in ('x', 'extra', 'timing', 'state')}; src = HERE if role == 'final' else RON; H = []; n = 0
    for g in json.load(open(src / f'{role}_complete.json'))['games']:
        with np.load(src / 'data' / role / f'{g}.npz') as z: x, e, v = z['x'], z['extra'], z['events']
        assert np.array_equal(x, a['x'][n:n + len(x)]); H.append(honor_features(x, e, v).astype(np.float32)); n += len(x)
    assert n == len(a['x']); a['honor'] = np.concatenate(H); a['g'] = None
    frozen = json.load(open(OUT / 'protocol.json'))['models']
    def batch(i): return np.concatenate([a['x'][i].astype(np.float32), a['extra'][i][:, :20]], 1), np.asarray(a['timing'][i]), np.asarray(a['state'][i]), a['honor'][i]
    for s in SEEDS:
        t = d / f'hand_research_{s}.npy'
        if t.exists(): continue
        w = OUT / f'models/{s}/best.weights.h5'; assert sha(w) == frozen[str(s)]; m = make(s); m(batch(slice(0, 2))); m.load_weights(w); f = tf.function(lambda q: tf.exp(m(q)), input_signature=[SPEC])
        p = np.concatenate([f(batch(slice(i, i + 512))).numpy().astype(np.float16) for i in range(0, n, 512)])
        with open(str(t) + '.tmp', 'wb') as h: np.save(h, p)
        os.replace(str(t) + '.tmp', t); print(role, s, p.shape, flush=True)
if __name__ == '__main__':
    for r in sys.argv[1:]: run(r)
