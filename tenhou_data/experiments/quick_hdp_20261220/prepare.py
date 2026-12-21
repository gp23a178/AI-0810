"""Fresh game split and public-only inputs for the bounded H/D/P study."""
import concurrent.futures
from datetime import datetime, timezone
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time
from zipfile import ZipFile

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
OLD = OUT.parent / 'history_joint2000'
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(ROOT))
from common import save, read, sha, baseline_hashes

SEED = 2026122001
START = datetime.fromisoformat('2026-12-19T22:09:51.128553+00:00').timestamp()
DEADLINE = START + 3600
ID_RE = re.compile(r'20\d{6}(?:\d{2})?gm-[0-9a-fA-F]{4}-[0-9a-fA-F]{4,}-[0-9a-fA-F]{8}')
HASH_RE = re.compile(r'\b[0-9a-f]{64}\b')


def status(stage, **extra):
    info = dict(stage=stage, time=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=time.time()-START, remaining_seconds=DEADLINE-time.time(), **extra)
    save(OUT/'status.json', info)
    print(json.dumps(info, ensure_ascii=False), flush=True)


def select():
    if (OUT/'datasets.json').exists():
        return read(OUT/'datasets.json')
    ids, hashes, evidence = set(), set(), []
    for base in (ROOT/'tenhou_data/experiments', ROOT/'tenhou_data/models', ROOT/'tenhou_data/audits/2026-12-04'):
        if not base.exists(): continue
        for p in base.rglob('*'):
            if not p.is_file() or OUT in p.parents or p.suffix.lower() not in {'.json','.jsonl','.csv','.txt','.md'}:
                continue
            if p.stat().st_size > 50*1024**2: raise RuntimeError(f'Oversized history: {p}')
            text = p.read_text(encoding='utf-8-sig', errors='replace')
            found = set(ID_RE.findall(text)) | set(ID_RE.findall(str(p)))
            hs = set(HASH_RE.findall(text))
            if found or hs:
                ids.update(x.lower() for x in found); hashes.update(hs)
                evidence.append(dict(path=str(p.relative_to(ROOT)), sha256=sha(p)))
    pool_path = ROOT/'tenhou_data/audits/rank_pool_inventory_20261217.json'
    inventory = read(pool_path)['games']
    fresh = [g for g in inventory if g['game_id'] not in ids and g['xml_sha256'] not in hashes]
    assert len({g['game_id'] for g in fresh}) == len(fresh)
    assert len({g['xml_sha256'] for g in fresh}) == len(fresh)
    rng = random.Random(SEED)
    chosen = rng.sample(fresh, 250); rng.shuffle(chosen)
    split = dict(seed=SEED, train=chosen[:100], development=chosen[100:200], final=chosen[200:],
                 fresh_pool_games=len(fresh), inventory_games=len(inventory), previous_ids=len(ids),
                 inventory_sha256=sha(pool_path), historical_records=len(evidence),
                 baseline_hashes=baseline_hashes(), final_labels_opened=False,
                 limitations=['Exclusion certifies saved usage history, not undocumented past use.',
                              'Outer 80/20: 100 update + 100 development / 50 final; only 100 update weights.'])
    save(OUT/'datasets.json', split)
    save(OUT/'history_evidence.json', dict(files=evidence, prior_ids=sorted(ids), prior_hashes=sorted(hashes)))
    status('split_frozen', fresh_games=len(fresh), train=100, development=100, final=50)
    return split


def extract_one(role, game):
    if role == 'final': assert (OUT/'selection_frozen.json').exists()
    from data import extract
    from oracle import LABEL_VERSION
    directory=OUT/'data'/role; directory.mkdir(parents=True, exist_ok=True)
    path=directory/(game['game_id']+'.npz'); meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        info=read(meta); assert sha(path)==info['npz_sha256']; return info
    with ZipFile(game['source_zip']) as z:
        raw=z.read(game['member'])
    xml=gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
    assert hashlib.sha256(xml).hexdigest()==game['xml_sha256']
    tick=time.monotonic()
    a, info=extract(game, 32, False)
    assert len(a['x'])>0 and len(a['x'])<=32
    assert np.array_equal(a['y'].sum(-1),a['extra'][:,:3])
    assert np.all(a['y'].sum(1)<=a['x'][:,-35:-1])
    assert np.all(a['events'][:,:,2][(a['events'][:,:,1]==2)&(a['events'][:,:,0]!=0)]==0)
    # One-hot ordered river slots; only public discard events enter this array.
    river=np.zeros((len(a['x']),4,24,36),np.float32)
    for i, evs in enumerate(a['events']):
        for actor, action, tile, flags, source, turn in evs:
            if action==3 and actor<4 and 1<=tile<=34 and 1<=turn<=24:
                river[i,actor,turn-1,tile-1]=1.
                river[i,actor,turn-1,34]=int(flags)&1
                river[i,actor,turn-1,35]=(int(flags)>>1)&1
    a['features']=np.concatenate([a['x'].astype(np.float32),a['extra'],river.reshape(len(river),-1)],axis=1)
    # Inputs and targets remain named separately. No private fields enter features.
    del a['events']
    with path.open('wb') as f:
        np.savez_compressed(f,**a); f.flush(); os.fsync(f.fileno())
    info.update(npz_sha256=sha(path),seconds=time.monotonic()-tick,label_version=LABEL_VERSION,
                input_fields=['x','extra','public_discard_slots_4x24x36'], features=int(a['features'].shape[1]))
    save(meta,info)
    return info


def prepare_role(role, games):
    with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(extract_one,role,g):g for g in games}; completed={}
        for i,f in enumerate(concurrent.futures.as_completed(futures),1):
            try: info=f.result()
            except Exception as exc:
                save(OUT/'extraction_error.json',dict(role=role,game=futures[f],error=repr(exc))); raise
            completed[info['game_id']]=info
            if i%20==0 or i==len(games): status('extracting',role=role,games=i,total=len(games))
    index=[completed[g['game_id']] for g in games]
    save(OUT/'data'/role/'complete.json',dict(games=index,positions=sum(g['positions'] for g in index)))
    return index


def load_role(role):
    split=read(OUT/'datasets.json'); parts={}; groups=[]
    for i,g in enumerate(split[role]):
        p=OUT/'data'/role/(g['game_id']+'.npz')
        assert sha(p)==read(p.with_suffix('.json'))['npz_sha256']
        with np.load(p) as d:
            for k in d.files: parts.setdefault(k,[]).append(d[k])
            groups.extend([i]*len(d['x']))
    a={k:np.concatenate(v) for k,v in parts.items()}; a['game']=np.asarray(groups,np.int32)
    return a


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'execution.json').exists():
        save(OUT/'execution.json',dict(start_timestamp=START,deadline_timestamp=DEADLINE,
             report_reserve_seconds=300,production_changes=False))
    split=select()
    for role in sys.argv[1:] or ['train','development']:
        prepare_role(role,split[role])
