"""Chronological public inputs and private labels, streamed from archive XML."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET

from common import ROOT, OUT, SEED, EVENTS, TRAIN_POINTS, EVAL_POINTS, read, save, sha, baseline_hashes, require_baseline
import numpy as np
import pifw_ron_arrow_audit as audit
import paifu_csv_henkan as converter
from pifw_tehai_yosoku import encode_observation, SCHEMA, feature_names
from pifw_danger_calibrate import tenhou_tiles, RED_BASE
from oracle import RecordedRonOracle, LABEL_VERSION

# Static extra fields are public. No private furiten state is included.
EXTRA_NAMES = ([f'concealed_size_{i}' for i in range(3)] + ['wall_left', 'round_wind', 'dealer_relative',
               'honba', 'kyotaku'] + [f'score_{i}' for i in range(4)] +
               [f'ippatsu_{i}' for i in range(4)] + [f'double_riichi_{i}' for i in range(4)] +
               [f'passed_{p}_{t}' for p in range(3) for t in range(1, 35)] +
               [f'discarded_{p}_{t}' for p in range(3) for t in range(1, 35)])
EXTRA = len(EXTRA_NAMES)

def select():
    import pifw_moderu_seisei as training
    if (OUT/'datasets.json').exists():
        require_baseline(); print('Selection already frozen', flush=True); return
    used = set()
    evidence = []
    for base in (ROOT/'tenhou_data/experiments', ROOT/'tenhou_data/models'):
        for p in base.rglob('*.json'):
            if OUT in p.parents:
                continue
            ids = set(audit.ID_RE.findall(p.read_text(encoding='utf-8', errors='replace')))
            if ids:
                used.update(ids); evidence.append([str(p.relative_to(ROOT)), len(ids)])
    for p in (ROOT/'tenhou_data').rglob('*.done.json'):
        used.update(audit.ID_RE.findall(str(p)))
        used.update(audit.ID_RE.findall(p.read_text(encoding='utf-8', errors='replace')))
    directory = ROOT/'tenhou_data/converted/after'
    with (directory/'selected_players.csv').open(encoding='utf-8-sig', newline='') as f:
        players = list(csv.DictReader(f))
    by_name = {p['player']: p for p in players}
    # Payload duplicate exclusion includes every recorded historical game.
    payloads, seen = set(), set()
    with (directory/'logs_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['game_id'] not in used or row['game_id'] in seen or row['source_player'] not in by_name:
                continue
            game = {**row, 'source_zip': str(ROOT/'tenhou_data/archives'/Path(by_name[row['source_player']]['zip_filename']).name)}
            try:
                payloads.add(audit.digest(audit.xml_bytes(game)))
                seen.add(row['game_id'])
            except (ValueError, KeyError):
                continue
    selected = training.high_dan_games(directory, players, used, 3000, SEED, per_player_limit=300)
    ranked = {18: [], 19: []}
    for game in selected:
        xml = audit.xml_bytes(game)
        root = ET.fromstring(xml)
        go = int(next(root.iter('GO')).get('type'))
        h = audit.digest(xml)
        if h in payloads or go & (16|4):
            continue
        payloads.add(h)
        ranked[game['starting_rank_code']].append({**game, 'xml_sha256': h, 'go_type': go})
    splits = {'train': [], 'development': [], 'calibration': [], 'threshold': [], 'final': []}
    for rank, games in ranked.items():
        random.Random(SEED+rank).shuffle(games)
        if len(games) < 1350:
            raise RuntimeError(f'Not enough duplicate-free games of rank {rank}: {len(games)}')
        offset = 0
        for role, n in [('train', 1000), ('development', 100), ('calibration', 50), ('threshold', 50), ('final', 150)]:
            splits[role].extend(games[offset:offset+n]); offset += n
    for role, games in splits.items():
        random.Random(f'{SEED}:{role}').shuffle(games)
    save(OUT/'datasets.json', {**splits, 'seed': SEED, 'baseline_hashes': baseline_hashes(),
        'excluded_ids': sorted(used), 'prior_payloads_checked': len(seen), 'exclusion_evidence': evidence})
    print('Selected', {r: len(g) for r, g in splits.items()}, 'excluded', len(used), flush=True)


def static_extra(row, request, observer):
    obs, public = request['observation'], request['public_context']
    seats = [(observer+i)%4 for i in range(4)]
    opponents = seats[1:]
    values = [obs['concealed_sizes'][p] for p in opponents]
    values += [public['wall_left'], public['round_wind'], (public['dealer']-observer)%4, row['honba'], row['kyotaku']]
    values += [row[f'p{p}_score']/1000 for p in seats]
    values += [row[f'p{p}_ippatsu'] for p in seats]
    values += [row[f'p{p}_double_riichi'] for p in seats]
    values += [int(t in public['passed'][p]) for p in opponents for t in range(1, 35)]
    values += [int(t in public['discard_history'][p]) for p in opponents for t in range(1, 35)]
    assert len(values) == EXTRA
    return values


def event_update(row, previous, events, observer):
    action, actor = row['action'], row['actor']
    relative = (actor-observer)%4 if actor >= 0 else 4
    turn = min(24, sum(bool(row[f'p{actor}_disc_{n}']) for n in range(1, 25))) if actor >= 0 else 0
    tile = RED_BASE.get(abs(row['target_tile']), abs(row['target_tile']))
    flag = int(abs(row['target_tile']) >= 35)*2
    if action == 0:
        events.clear(); events.append([4, 12, 0, 0, 4, 0])
    elif action == 1:
        # Other players' draws are explicitly UNKNOWN, including red status.
        events.append([relative, 2, tile if actor == observer else 0, flag if actor == observer else 0, 4, turn])
    elif action == 2:
        events.append([relative, 3, tile, flag+row['tsumogiri'], 4, turn])
    elif action == 3:
        for slot in range(1, 5):
            prefix = f'p{actor}_meld{slot}'
            keys = [f'{prefix}_type']+[f'{prefix}_tile{n}' for n in range(1, 5)]
            if row[keys[0]] and (previous is None or any(row[k] != previous[k] for k in keys)):
                source = (actor+row[f'{prefix}_from_rel']-observer)%4
                for n in range(1, 5):
                    t = row[f'{prefix}_tile{n}']
                    if t:
                        events.append([relative, 4+row[keys[0]], RED_BASE.get(t, t), int(t >= 35)*2, source, turn])
    elif action == 4:
        events.append([relative, 10, 0, row[f'p{actor}_ippatsu'], 4, turn])
    elif action == 5:
        events.append([4, 11, tile, flag, 4, 0])


def extract(game, points, include_requests=False):
    """Reuse the independently tested chronological ron oracle, with isolated hooks."""
    from mahjong.shanten import Shanten
    original_snapshots = converter.snapshots
    original_request = audit.request_from_row
    original_oracle = audit.Oracle
    original_seed, original_points = audit.SEED, audit.POINTS
    audit.SEED, audit.POINTS = SEED, points
    observer = int.from_bytes(hashlib.sha256(f'{SEED}:{game["game_id"]}'.encode()).digest()[:8], 'big')%4
    events, captured, previous, active_oracle = [], {}, None, None
    def snapshots(root, reference=False):
        nonlocal previous, active_oracle
        for row in original_snapshots(root, reference=reference):
            if row['action'] == 0: active_oracle = None
            if row['action'] == 3 and active_oracle is not None:
                active_oracle.public_meld(row, previous)
            event_update(row, previous, events, observer)
            previous = row
            yield row
    def request(row, oracle, viewer):
        nonlocal active_oracle
        active_oracle = oracle
        req = original_request(row, oracle, viewer)
        obs = req['observation']
        if (row['state_index'] not in captured and row['actor'] == viewer and row['action'] in (1, 3)
                and obs['concealed_sizes'][viewer]+3*obs['meld_counts'][viewer] == 14):
            rows, seats, remaining, sizes = encode_observation(obs, 'counts', SCHEMA)
            private = []
            labels = []
            for p in range(4):
                kinds = Counter(tenhou_tiles(lambda t, p=p: row[f'p{p}_hand_{t}']))
                private.append(tuple((t-1)*4+j for t, n in kinds.items() for j in range(n)))
                labels.append(audit.count34(private[-1]))
            contexts = oracle.contexts(req)
            ron = oracle.legal(private, contexts, frozenset(range(1, 35)), oracle.rinshan[viewer])
            y = np.asarray([labels[p] for p in seats], np.uint8)
            shanten = np.asarray([min(6, Shanten.calculate_shanten(tuple(y[i].tolist()),
                use_chiitoitsu=obs['meld_counts'][p] == 0, use_kokushi=obs['meld_counts'][p] == 0)) for i, p in enumerate(seats)], np.uint8)
            legal = np.asarray([[int(t in ron[p]) for t in range(1, 35)] for p in seats], np.uint8)
            history = np.zeros((EVENTS, 6), np.uint8)
            prefix = events[-EVENTS:]
            history[:len(prefix)] = prefix
            captured[row['state_index']] = dict(x=np.asarray(rows[0], np.uint8),
                extra=np.asarray(static_extra(row, req, viewer), np.float32), events=history,
                y=y, shanten=shanten, ron=legal, length=len(events))
        return req
    converter.snapshots, audit.request_from_row, audit.Oracle = snapshots, request, RecordedRonOracle
    try:
        positions, counts = audit.replay(game)
    finally:
        converter.snapshots, audit.request_from_row, audit.Oracle = original_snapshots, original_request, original_oracle
        audit.SEED, audit.POINTS = original_seed, original_points
    arrays = {name: [] for name in ('x', 'extra', 'events', 'y', 'shanten', 'ron', 'union', 'candidates', 'state_index')}
    sidecar = []
    maximum = 0
    for p in positions:
        c = captured[p['state_index']]
        mask = np.asarray([int(t in p['candidates']) for t in range(1, 35)], np.uint8)
        union = c['ron'].max(0)
        assert {t for t in p['candidates'] if union[t-1]} == set(p['truth'])
        assert np.array_equal(c['y'].sum(1), c['extra'][:3])
        assert np.all(c['y'].sum(0) <= c['x'][-35:-1])
        for name in ('x', 'extra', 'events', 'y', 'shanten', 'ron'):
            arrays[name].append(c[name])
        arrays['union'].append(union); arrays['candidates'].append(mask)
        arrays['state_index'].append(p['state_index']); maximum = max(maximum, c['length'])
        if include_requests:
            sidecar.append(p)
    result = {k: np.asarray(v, np.uint32 if k == 'state_index' else np.float32 if k == 'extra' else np.uint8) for k, v in arrays.items()}
    return result, {'game_id': game['game_id'], 'positions': len(positions), 'counts': counts,
                    'max_events': maximum, 'truncated_positions': sum(captured[p['state_index']]['length'] > EVENTS for p in positions),
                    'xml_sha256': game.get('xml_sha256'), 'observer': observer, 'records': sidecar, 'label_version': LABEL_VERSION}


def prepare(role):
    import fcntl
    directory = OUT/'data'/role; directory.mkdir(parents=True, exist_ok=True)
    with (directory/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return prepare_locked(role)


def prepare_locked(role):
    require_baseline()
    if role == 'final' and not (OUT/'model_selection.json').exists():
        raise RuntimeError('Final data is locked until model selection/calibration is frozen')
    games = read(OUT/'datasets.json')[role]
    directory = OUT/'data'/role
    directory.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing
    index, failures = [], []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(prepare_game, role, game): game['game_id'] for game in games}
        for i, future in enumerate(as_completed(futures)):
            try:
                index.append(future.result())
            except Exception as error:
                failures.append({'game_id': futures[future], 'error': repr(error)})
                print('preparation error', role, failures[-1], flush=True)
            if (i+1)%25 == 0 or i+1 == len(games):
                print('data', role, i+1, '/', len(games), 'positions', sum(g['positions'] for g in index), flush=True)
    if failures:
        save(directory/'failures.json', failures)
        raise RuntimeError(f'{len(failures)} preparation errors; no completion marker written')
    by_id = {g['game_id']: g for g in index}
    index = [by_id[g['game_id']] for g in games]
    save(directory/'complete.json', {'role': role, 'games': index, 'positions': sum(g['positions'] for g in index),
        'label_version': LABEL_VERSION,
        'extra_names': EXTRA_NAMES, 'event_fields': ['observer_relative_seat', 'action', 'tile_or_unknown', 'public_flags', 'meld_source_relative', 'discard_turn']})


def prepare_game(role, game):
    path = OUT/'data'/role/(game['game_id']+'.npz')
    meta = path.with_suffix('.json')
    if path.exists() and meta.exists() and read(meta).get('label_version') == 2:
        # Revision3 changes only houtei on a rinshan discard at wall_left==0.
        # If no selected decision is at wall_left==0, every saved label is
        # provably unchanged; successful recorded-ron checks also remain valid.
        with np.load(path) as previous:
            unaffected = bool(np.all(previous['extra'][:, 3] != 0))
        if unaffected and not read(meta)['counts'].get('offturn_call_furiten_preserved', 0):
            info = read(meta); info['label_version'] = LABEL_VERSION
            info['label_upgrade'] = 'v2->v4: no last-wall decisions or retained call furiten; arrays unchanged'
            save(meta, info)
    if path.exists() and meta.exists() and read(meta).get('label_version') == 3:
        info = read(meta)
        if not info['counts'].get('offturn_call_furiten_preserved', 0):
            info['label_version'] = LABEL_VERSION
            info['label_upgrade'] = 'v3->v4: no retained call furiten; arrays unchanged'
            save(meta, info)
    if not path.exists() or not meta.exists() or read(meta).get('label_version') != LABEL_VERSION:
        arrays, info = extract(game, TRAIN_POINTS if role == 'train' else EVAL_POINTS, role != 'train')
        tmp = path.with_suffix('.partial.npz')
        with tmp.open('wb') as f:
            np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        info['npz_sha256'] = sha(path)
        save(meta, info)
    info = read(meta)
    assert sha(path) == info['npz_sha256'] and info['xml_sha256'] == game['xml_sha256']
    return {k: info[k] for k in ('game_id', 'positions', 'npz_sha256', 'max_events', 'truncated_positions')}


def statistics():
    total = np.zeros(390+EXTRA, np.float64)
    squares = total.copy(); n = 0
    for i, g in enumerate(read(OUT/'data/train/complete.json')['games']):
        with np.load(OUT/'data/train'/(g['game_id']+'.npz')) as d:
            a = np.concatenate([d['x'], d['extra']], 1).astype(np.float64)
            total += a.sum(0); squares += (a*a).sum(0); n += len(a)
        if i == 499:
            write_statistics(total, squares, n, 'normalization500.json')
    write_statistics(total, squares, n, 'normalization.json')


def write_statistics(total, squares, n, filename):
    mean = total/n; var = np.maximum(squares/n-mean*mean, 1e-4)
    # Suits are exchangeable; use exactly symmetric normalization for augmentation.
    perms, _ = color_maps()
    moments = var+mean*mean
    aug_mean = mean[perms].mean(0)
    aug_var = np.maximum(moments[perms].mean(0)-aug_mean*aug_mean, 1e-4)
    save(OUT/filename, dict(mean=aug_mean.tolist(), variance=aug_var.tolist(), rows=n,
                                      source='train only; suit-symmetric moments'))


def color_maps():
    import itertools
    names = feature_names('counts')
    index_maps, tile_maps = [], []
    for perm in itertools.permutations(range(3)):
        tile = np.r_[np.concatenate([np.arange(s*9, (s+1)*9) for s in perm]), np.arange(27, 34)]
        ix = np.arange(390+EXTRA)
        for group in ['own', 'dora']+[f'seat{s}_{g}' for s in range(4) for g in ('river', 'meld')]+['remaining']:
            start = names.index(group+'_1'); ix[start:start+34] = start+tile
        for group in ('passed', 'discarded'):
            for p in range(3):
                start = 390+EXTRA_NAMES.index(f'{group}_{p}_1'); ix[start:start+34] = start+tile
        index_maps.append(ix); tile_maps.append(tile)
    return np.asarray(index_maps, np.int32), np.asarray(tile_maps, np.int32)


if __name__ == '__main__':
    if sys.argv[1] == 'select': select()
    elif sys.argv[1] == 'statistics': statistics()
    else: prepare(sys.argv[1])
