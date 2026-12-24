"""固定後に、最終評価400対局の公開入力と正解を作る。"""
from core import *
import concurrent.futures, multiprocessing
sys.path.insert(0, str(EXP / 'history_joint2000')); sys.path.insert(0, str(ROOT))
def one(g):
    p = HERE / 'data/final' / (g['game_id'] + '.npz')
    if p.exists(): return g['game_id'], None
    from data import extract
    try: a, _ = extract(g, 32, False)
    except Exception as e: return g['game_id'], repr(e)[:300]
    t = p.with_suffix('.partial')
    with t.open('wb') as f: np.savez_compressed(f, **a); f.flush(); os.fsync(f.fileno())
    os.replace(t, p); return g['game_id'], None
if __name__ == '__main__':
    sel = read(HERE / 'selection.json')
    for k, v in sel['models'].items(): assert sha(HERE / f'models/{k}/best.weights.h5') == v['weights']
    (HERE / 'data/final').mkdir(parents=True, exist_ok=True); games = read(HERE / 'datasets.json')['final']
    with concurrent.futures.ProcessPoolExecutor(3, mp_context=multiprocessing.get_context('spawn')) as pool: r = list(pool.map(one, games, chunksize=4))
    bad = {g: e for g, e in r if e}; save(HERE / 'final_complete.json', dict(errors=bad, games=[g for g, e in r if not e])); print('読み取り不能', bad, '使える対局', len(r) - len(bad))
