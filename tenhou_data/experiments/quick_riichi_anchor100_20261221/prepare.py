"""Freeze a fresh final50, reuse audited common update/development100."""
import concurrent.futures,gzip,hashlib,multiprocessing,os,random,re,sys,time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from common_new import OUT,ROOT,OLD,START,DEADLINE,SEED,legacy,read,save,sha,status,baseline_hashes

def select():
    if (OUT/'datasets.json').exists(): return read(OUT/'datasets.json')
    ids=set();hashes=set();records=[]
    regex=re.compile(r'20\d{6}(?:\d{2})?gm-[0-9a-fA-F]{4}-[0-9a-fA-F]{4,}-[0-9a-fA-F]{8}')
    hr=re.compile(r'\b[0-9a-f]{64}\b')
    for base in (ROOT/'tenhou_data/experiments',ROOT/'tenhou_data/models',ROOT/'tenhou_data/audits/2026-12-04'):
        if not base.exists():continue
        for p in base.rglob('*'):
            if not p.is_file() or OUT in p.parents or p.suffix.lower() not in {'.json','.jsonl','.txt','.md','.csv'}:continue
            if p.stat().st_size>50*1024**2:raise RuntimeError(f'Oversized history: {p}')
            text=p.read_text(encoding='utf-8-sig',errors='replace'); found=set(regex.findall(text))|set(regex.findall(str(p)));hs=set(hr.findall(text))
            if found or hs:
                ids.update(x.lower() for x in found);hashes.update(hs);records.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)))
    pool=ROOT/'tenhou_data/audits/rank_pool_inventory_20261217.json'; inventory=read(pool)['games']
    fresh=[g for g in inventory if g['game_id'] not in ids and g['xml_sha256'] not in hashes]
    chosen=random.Random(SEED).sample(fresh,50)
    origin=read(OLD/'datasets.json')
    split=dict(seed=SEED,train=origin['calibration'],development=origin['threshold'],final=chosen,
         fresh_independent_games=len(fresh),previous_ids=len(ids),history_records=len(records),
         reuse='same100 update/calibration and100 development/threshold as prior CNN studies; prior final sets not reused',
         baseline_hashes=baseline_hashes(),inventory_sha256=sha(pool),final_labels_opened_at_selection=False,
         source_dataset_sha256=sha(OLD/'datasets.json'))
    assert len(split['train'])==100 and len(split['development'])==100
    for a,b in [('train','development'),('train','final'),('development','final')]:
        assert not {g['game_id'] for g in split[a]}&{g['game_id'] for g in split[b]}
        assert not {g['xml_sha256'] for g in split[a]}&{g['xml_sha256'] for g in split[b]}
    save(OUT/'datasets.json',split);save(OUT/'history_evidence.json',dict(files=records,excluded_ids=sorted(ids),possible_xml_hashes=sorted(hashes)))
    status('split_frozen',fresh=len(fresh),train=100,development=100,final=50)
    return split

def cache(role,data):
    old=legacy();features=old.features(data)
    with (OUT/f'{role}_features.npz').open('wb') as f:np.savez_compressed(f,**features);f.flush();os.fsync(f.fileno())
    with (OUT/f'{role}_public.npz').open('wb') as f:np.savez_compressed(f,**{k:data[k] for k in ('x','extra','events','y','game')});f.flush();os.fsync(f.fileno())
    assert np.all(np.take_along_axis(features['prior'],data['y'][...,None],axis=-1)>-1e8)
    status('cached',role=role,positions=len(data['x']),features=features['t'].shape[-1])

def final_one(game):
    assert (OUT/'models_frozen.json').exists()
    from data import extract
    path=OUT/'final_data'/(game['game_id']+'.npz');path.parent.mkdir(exist_ok=True)
    if path.exists() and path.with_suffix('.json').exists():
        meta=read(path.with_suffix('.json'));assert sha(path)==meta['npz_sha256'];return meta
    with ZipFile(game['source_zip']) as z:raw=z.read(game['member'])
    xml=gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
    assert hashlib.sha256(xml).hexdigest()==game['xml_sha256']
    a,meta=extract(game,32,False)
    assert 0<len(a['x'])<=32
    assert np.array_equal(a['y'].sum(-1),a['extra'][:,:3])
    assert np.all(a['y'].sum(1)<=a['x'][:,-35:-1])
    assert np.all(a['events'][:,:,2][(a['events'][:,:,1]==2)&(a['events'][:,:,0]!=0)]==0)
    with path.open('wb') as f:np.savez_compressed(f,**a);f.flush();os.fsync(f.fileno())
    meta['npz_sha256']=sha(path);save(path.with_suffix('.json'),meta);return meta

def final():
    split=read(OUT/'datasets.json')
    with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        results=list(pool.map(final_one,split['final']))
    save(OUT/'final_index.json',dict(games=results,positions=sum(x['positions'] for x in results)))
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    from evaluate import public_forward,temperature
    body=tf.saved_model.load(str(OLD/'models/history_joint/saved_model'))
    temp=read(OLD/'probability_calibration.json')['history_joint']['count_temperature']
    chunks={k:[] for k in ('x','extra','events','y','base')};group=[]
    for gi,g in enumerate(split['final']):
        with np.load(OUT/'final_data'/(g['game_id']+'.npz')) as d:
            n=len(d['x'])
            for k in ('x','extra','events','y'):chunks[k].append(d[k])
            p=public_forward(body,'history_joint',d['x'].astype(np.float32),d['extra'],d['events'])['p']
            chunks['base'].append(temperature(p,temp));group.extend([gi]*n)
        if (gi+1)%10==0:status('final_base',games=gi+1,total=50)
    a={k:np.concatenate(v) for k,v in chunks.items()};a['game']=np.asarray(group)
    cache('final',a)
    save(OUT/'final_prepared.json',dict(timestamp=time.time(),positions=len(group),games=50))

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'execution.json').exists():save(OUT/'execution.json',dict(start_timestamp=START,deadline_timestamp=DEADLINE,report_reserve_seconds=420))
    if len(sys.argv)>1 and sys.argv[1]=='final':final()
    else:
        select();m=legacy()
        for role,oldrole in [('train','calibration'),('development','threshold')]:
            if (OUT/f'{role}_features.npz').exists():continue
            a,index=m.quick.load_existing(oldrole)
            cache(role,a);save(OUT/f'{role}_index.json',dict(games=index,positions=len(a['x']),selection_seed=m.quick.SEED))
        save(OUT/'preparation_complete.json',dict(timestamp=time.time(),source='audited legacy data and frozen public-only probabilities'))
