import sys, json, numpy as np; from pathlib import Path
bad = []; n = 0; move = '--move' in sys.argv
for g in json.load(open('datasets.json'))['final']:
    p = Path('data/final') / (g['game_id'] + '.npz')
    try:
        with np.load(p) as z: [z[k] for k in z.files]; n += len(z['x'])
    except Exception:
        bad.append(p)
        if move: Path('data/broken').mkdir(exist_ok=True); p.rename(Path('data/broken') / p.name)
print('局面', n, '壊れた', len(bad)); sys.exit(bool(bad) and not move)
