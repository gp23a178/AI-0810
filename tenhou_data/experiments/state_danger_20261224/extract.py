import sys; sys.path.insert(0, '../all_models20_20261224'); sys.path.insert(0, '../history_joint2000'); sys.path.insert(0, '../../..')
import core, os, numpy as np, concurrent.futures, multiprocessing; from pathlib import Path
def one(g):
    p = Path('data/final') / (g['game_id'] + '.npz')
    if p.exists(): return None
    from data import extract
    try: a, _ = extract(g, 32, False)
    except Exception as e: return g['game_id'], repr(e)[:200]
    t = p.with_suffix('.partial')
    with t.open('wb') as f: np.savez_compressed(f, **a)
    os.replace(t, p)
if __name__ == '__main__':
    Path('data/final').mkdir(parents=True, exist_ok=True); assert Path('selection.json').exists(); G = core.read('datasets.json')['final']
    with concurrent.futures.ProcessPoolExecutor(3, mp_context=multiprocessing.get_context('spawn')) as ex: bad = [r for r in ex.map(one, G, chunksize=4) if r]
    b = {r[0] for r in bad}; core.save('final_complete.json', dict(errors=bad, games=[g['game_id'] for g in G if g['game_id'] not in b])); print('対局', 400 - len(b), '読み取り不能', bad)
