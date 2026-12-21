"""Audit archives and prepare a new game-level 80/20 split. Does not train."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SEED = 2026121701
SAMPLE_GAMES = 500
ID_RE = re.compile(r'20\d{6}(?:\d{2})?gm-[0-9a-fA-F]{4}-[0-9a-fA-F]{4,}-[0-9a-fA-F]{8}')
HASH_RE = re.compile(r'\b[0-9a-f]{64}\b')
UN_RE = re.compile(rb'<UN\b[^>]*>')
GO_RE = re.compile(rb'<GO\b[^>]*>')


def save(path, obj):
    temp = path.with_suffix(path.suffix + '.part')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'datasets.json').exists():
        raise RuntimeError('Existing split is frozen; refusing to overwrite it.')
    prior_ids, prior_hashes, prior_files = set(), set(), []
    # Conservatively treat appearances in old selection/exclusion records as
    # prior use too. Inventory itself is not a use of labels for model selection.
    for base in (ROOT / 'tenhou_data/experiments', ROOT / 'tenhou_data/models', ROOT / 'tenhou_data/audits/2026-12-04'):
        if not base.exists():
            continue
        for p in base.rglob('*'):
            if not p.is_file() or OUT in p.parents or p.suffix.lower() not in {'.json', '.jsonl', '.csv', '.txt', '.md'}:
                continue
            if p.stat().st_size > 50 * 1024 * 1024:
                raise RuntimeError(f'Historical text record too large to silently skip: {p}')
            text = p.read_text(encoding='utf-8-sig', errors='replace')
            ids = set(ID_RE.findall(text)) | set(ID_RE.findall(str(p)))
            hashes = set(HASH_RE.findall(text))
            if ids or hashes:
                prior_ids.update(ids)
                prior_hashes.update(hashes)
                prior_files.append(dict(path=str(p.relative_to(ROOT)), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    print('history_checked', dict(ids=len(prior_ids), possible_hashes=len(prior_hashes), records=len(prior_files)), flush=True)

    manifest_path = ROOT / 'tenhou_data/download_manifest.csv'
    sources = list(csv.DictReader(manifest_path.open(encoding='utf-8-sig')))
    source_hashes, stats, candidates, invalid = {}, Counter(), [], []
    for source in sorted(sources, key=lambda r: int(re.search(r'_n(\d+)', r['zip_filename']).group(1))):
        zp = ROOT / source['local_path']
        archive_hash = hashlib.sha256(zp.read_bytes()).hexdigest()
        if archive_hash != source['sha256']:
            raise RuntimeError(f'Archive hash differs from manifest: {zp}')
        source_hashes[source['zip_filename']] = archive_hash
        with ZipFile(zp) as z:
            for info in z.infolist():
                if info.is_dir() or not info.filename.lower().endswith('.mjlog'):
                    continue
                stats['members'] += 1
                match = ID_RE.search(info.filename)
                if not match:
                    raise RuntimeError(f'Missing game ID: {info.filename}')
                gid = match.group().lower()
                try:
                    raw = z.read(info)
                    xml = gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
                    if not xml.strip():
                        stats['empty_members'] += 1
                        continue
                    digest = hashlib.sha256(xml).hexdigest()
                    if gid in prior_ids:
                        # Backfill XML hashes even if previous records only kept
                        # an ID. This catches identical XML under a different ID.
                        prior_hashes.add(digest)
                    um = next((m for m in UN_RE.finditer(xml) if b'dan=' in m.group()), None)
                    gm = GO_RE.search(xml)
                    if um is None or gm is None:
                        raise ValueError('Missing UN/dan or GO')
                    un, go = ET.fromstring(um.group()), ET.fromstring(gm.group())
                    ranks = [int(x) for x in un.get('dan', '').split(',')]
                    if len(ranks) != 4 or int(go.get('type', '0')) & 16:
                        stats['non_four_player'] += 1
                        continue
                    names = [unquote(un.get(f'n{i}', '')) for i in range(4)]
                    named = [i for i, n in enumerate(names) if n == source['player']]
                    tw = re.search(r'[&?]tw=([0-3])', info.filename)
                    seat = named[0] if len(named) == 1 else int(tw.group(1)) if tw else None
                    if seat is None:
                        raise ValueError('Representative seat unknown')
                    rank = ranks[seat]
                    if rank not in (18, 19):
                        continue
                    stats['rank18_19_members'] += 1
                    root = ET.fromstring(xml)
                    inits = [e for e in root if e.tag == 'INIT']
                    if not inits or not any('owari' in e.attrib for e in root if e.tag in ('AGARI', 'RYUUKYOKU')):
                        raise ValueError('Game is unfinished or has no INIT')
                    for init in inits:
                        hands = [[int(v) for v in init.get(f'hai{i}', '').split(',') if v] for i in range(4)]
                        tiles = [v for hand in hands for v in hand]
                        if any(len(hand) != 13 for hand in hands) or any(v < 0 or v >= 136 for v in tiles) or len(set(tiles)) != len(tiles):
                            raise ValueError('Invalid or duplicated initial concealed tiles')
                    candidates.append(dict(game_id=gid, game_date=f'{gid[:4]}-{gid[4:6]}-{gid[6:8]}', source_player=source['player'], representative_name=names[seat], representative_seat=seat, source_zip=str(zp), member=info.filename, starting_rank_code=rank, other_rank_codes=[r for i, r in enumerate(ranks) if i != seat], go_type=int(go.get('type')), xml_sha256=digest, rounds=len(inits)))
                except Exception as exc:
                    invalid.append(dict(game_id=gid, source_zip=source['zip_filename'], member=info.filename, error=repr(exc)))
        print('archive_checked', source['zip_filename'], dict(stats), 'invalid', len(invalid), flush=True)

    # A connected component is one independent match if either its game ID or
    # nonempty XML hash matches. Do not remove an old ID before joining it.
    parent = list(range(len(candidates)))
    by_id, by_hash = {}, {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    for i, g in enumerate(candidates):
        for lookup, key in ((by_id, g['game_id']), (by_hash, g['xml_sha256'])):
            if key in lookup:
                union(i, lookup[key])
            else:
                lookup[key] = i
    groups = {}
    for i, g in enumerate(candidates):
        groups.setdefault(find(i), []).append(g)
    fresh, removed_old = [], []
    for copies in groups.values():
        if any(g['game_id'] in prior_ids or g['xml_sha256'] in prior_hashes for g in copies):
            removed_old.append(copies[0])
        else:
            fresh.append(copies[0])
    fresh.sort(key=lambda g: (g['game_id'], g['xml_sha256']))
    rng = random.Random(SEED)
    chosen = rng.sample(fresh, SAMPLE_GAMES)
    rng.shuffle(chosen)
    ntrain = SAMPLE_GAMES * 4 // 5
    train, test = chosen[:ntrain], chosen[ntrain:]
    assert not ({g['game_id'] for g in train} & {g['game_id'] for g in test})
    assert not ({g['xml_sha256'] for g in train} & {g['xml_sha256'] for g in test})
    assert all(g['game_id'] not in prior_ids and g['xml_sha256'] not in prior_hashes for g in chosen)
    save(OUT / 'datasets.json', dict(seed=SEED, sampling='uniform sample without replacement from de-duplicated fresh rank18/19 pool; no co-player rank filter', train=train, test=test, ratio=[0.8, 0.2], labels_materialized=False, training_executed=False, model_count_pending_clarification=True))
    summary = dict(created_at=datetime.now().astimezone().isoformat(), status='prepared_only_waiting_for_training_scope_clarification', elapsed_seconds=time.monotonic()-started, source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(), archive_sha256=source_hashes, previous_record_count=len(prior_files), previous_ids=len(prior_ids), previous_content_hash_candidates=len(prior_hashes), counters=dict(stats), structurally_valid_rank_members=len(candidates), valid_independent_rank_games=len(groups), duplicate_rank_copies=len(candidates)-len(groups), excluded_prior_independent_games=len(removed_old), fresh_independent_games=len(fresh), invalid=invalid, train_games=len(train), test_games=len(test), train_rank_counts=dict(Counter(g['starting_rank_code'] for g in train)), test_rank_counts=dict(Counter(g['starting_rank_code'] for g in test)), train_source_counts=dict(Counter(g['source_player'] for g in train)), test_source_counts=dict(Counter(g['source_player'] for g in test)), limitations=['Structural audit checks XML/initial tiles/completed match; event-by-event replay verification is still required before materializing training states.', 'Past-use exclusion is conservative: IDs mentioned in excluded/candidate records are also withheld.', 'Prior use missing from saved records cannot be certified absent.'])
    save(OUT / 'preparation.json', summary)
    save(OUT / 'history_evidence.json', dict(files=prior_files, excluded_ids=sorted(prior_ids)))
    # Keep unselected inventory outside experiments so later prior-use scanners
    # do not mistake all available games for already-used experimental data.
    save(ROOT / 'tenhou_data/audits/rank_pool_inventory_20261217.json', dict(games=fresh, purpose='inventory, not previously used training or evaluation labels'))
    print('PREPARED', {k:v for k,v in summary.items() if k not in ('archive_sha256','invalid','train_source_counts','test_source_counts')}, flush=True)


if __name__ == '__main__':
    main()
