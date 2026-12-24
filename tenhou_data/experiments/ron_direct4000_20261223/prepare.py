"""Freeze an unused-game split, then build public inputs and private legal-ron labels."""
import concurrent.futures, csv, multiprocessing, os, random, sys, time
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
OLD = OUT.parent / 'history_joint2000'
for p in (OLD, ROOT):
    sys.path.insert(0, str(p))
import pifw_ron_compare_plain_river as M
from common import read, save, sha
SEED = 2026122301
SIZES = dict(train=4000, development=400, final=400)
POINTS = 32

PROTOCOL = dict(
    seed=SEED, sizes=SIZES, points=POINTS, model_seeds=[2026122301, 2026122302, 2026122303],
    label='Any of the 3 opponents can legally ron this discard now (yaku and all furiten included). Oracle v4.',
    unit='one legally discardable tile kind at one own decision',
    variants=dict(
        S='sampling reference: river1000 hand model, 128 joint hands, legal ron frequency',
        R='logistic on simple known rules only',
        A='direct model, without the river counts at +-1/+-2',
        B='A + target opponent river at +-1/+-2 (research feature)',
        C='B + research hand model count probabilities'),
    primary='final average precision (AP) of any-opponent legal ron',
    contrasts=[['A', 'S'], ['B', 'A'], ['C', 'B']],
    interval='paired whole-game bootstrap 2000; Bonferroni simultaneous 95% over the 3 contrasts',
    training='same architecture, initial seeds, order; at most 12 epochs, best development log loss kept',
    selection='displayed variant = lowest mean development log loss among A/B/C, before final is extracted',
    calibration='Platt scaling on development only',
    display_levels={'注意': 0.05, '危険': 0.10, '特に危険': 0.20},
    hard_rule='tiles that opponent discarded or passed (furiten) are zero for that opponent',
    production_changed=False)


def select():
    if (OUT / 'datasets.json').exists():
        return read(OUT / 'datasets.json')
    import pifw_ron_arrow_audit as audit
    inventory = read(M.INVENTORY)['games']
    used, hashes, evidence = M.historical_usage(OUT)
    hashes.update(g['xml_sha256'] for g in inventory if g['game_id'].lower() in used)
    unresolved = used - {g['game_id'].lower() for g in inventory}
    with (ROOT / 'tenhou_data/converted/after/logs_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['game_id'].lower() in unresolved:
                unresolved.discard(row['game_id'].lower())
                hashes.add(audit.digest(audit.xml_bytes(M.normalized_game(row))))
    unique = {}
    for g in inventory:
        if (g['game_id'].lower() in used or g['xml_sha256'] in hashes
                or g['starting_rank_code'] not in (18, 19) or int(g['go_type']) & 20):
            continue
        unique.setdefault(g['xml_sha256'], M.normalized_game(g))
    chosen = random.Random(SEED).sample(list(unique.values()), sum(SIZES.values()))
    assert len({g['game_id'] for g in chosen}) == len(chosen)
    split, start = {}, 0
    for role, n in SIZES.items():
        split[role] = chosen[start:start + n]
        start += n
    save(OUT / 'exclusions.json', dict(game_ids=sorted(used), xml_hashes=sorted(hashes),
                                       unresolved=len(unresolved), evidence=evidence))
    save(OUT / 'protocol.json', dict(PROTOCOL, fresh_pool=len(unique), used_games=len(used)))
    save(OUT / 'datasets.json', split)
    print('fresh pool', len(unique), 'used', len(used), 'unresolved', len(unresolved), flush=True)
    return split


def one(job):
    role, game = job
    path = OUT / 'data' / role / (game['game_id'] + '.npz')
    if path.exists():
        return game['game_id'], None
    from data import extract
    try:
        a, meta = extract(game, POINTS, role != 'train')
    except Exception as error:
        return game['game_id'], repr(error)[:300]
    if role != 'train':
        # Keep public requests only: strip labels before writing the sampling input.
        save(path.with_suffix('.json'), [dict(request=r['request'], candidates=r['candidates'])
                                         for r in meta['records']])
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **a); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    return game['game_id'], None


def build(role):
    split = select()
    if role == 'final':
        assert (OUT / 'selection.json').exists(), 'final is locked until selection is frozen'
    (OUT / 'data' / role).mkdir(parents=True, exist_ok=True)
    errors, start = {}, time.time()
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get('WORKERS', 8)), mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [(role, g) for g in split[role]]
        for i, (gid, error) in enumerate(pool.map(one, jobs, chunksize=4), 1):
            if error:
                errors[gid] = error
            if i % 400 == 0:
                print(role, i, len(jobs), 'errors', len(errors), round(time.time() - start), 's', flush=True)
    save(OUT / f'{role}_complete.json', dict(errors=errors, games=[g['game_id'] for g in split[role] if g['game_id'] not in errors]))


if __name__ == '__main__':
    for role in sys.argv[1:]:
        select() if role == 'select' else build(role)
