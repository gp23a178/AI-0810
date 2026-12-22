import concurrent.futures,gzip,hashlib,multiprocessing,os,random,re,sys,time
from zipfile import ZipFile
from study import *
def select():
 if (OUT/'datasets.json').exists():return read(OUT/'datasets.json')
 ids=set();hashes=set();records=[]
 regex=re.compile(r'20\d{6}(?:\d{2})?gm-[0-9a-fA-F]{4}-[0-9a-fA-F]{4,}-[0-9a-fA-F]{8}')
 hr=re.compile(r'\b[0-9a-f]{64}\b')
 for base in (ROOT/'tenhou_data/experiments',ROOT/'tenhou_data/models',ROOT/'tenhou_data/audits/2026-12-04'):
  if not base.exists():continue
  for p in base.rglob('*'):
   if not p.is_file() or OUT in p.parents or p.suffix.lower() not in {'.json','.jsonl','.txt','.md','.csv'}:continue
   assert p.stat().st_size<=50*1024**2,str(p)
   txt=p.read_text(encoding='utf-8-sig',errors='replace')
   found=set(regex.findall(txt))|set(regex.findall(str(p)));hs=set(hr.findall(txt))
   if found or hs:
    ids.update(x.lower() for x in found);hashes.update(hs);records.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)))
 pool=ROOT/'tenhou_data/audits/rank_pool_inventory_20261217.json'
 inventory=read(pool)['games']
 fresh=[g for g in inventory if g['game_id'].lower() not in ids and g['xml_sha256'] not in hashes]
 # Inventory can include multiple representatives of identical XML; deduplicate before random sampling.
 unique={}
 for g in fresh:unique.setdefault(g['xml_sha256'],g)
 chosen=random.Random(SEED).sample(list(unique.values()),200)
 assert len({g['game_id'] for g in chosen})==len({g['xml_sha256'] for g in chosen})==200
 origin=read(PREV/'datasets.json')
 split=dict(seed=SEED,train=origin['train'],development=origin['development'],final=chosen,
  fresh_independent_games=len(unique),previous_ids=len(ids),history_records=len(records),
  baseline_hashes=baseline_hashes(),inventory_sha256=sha(pool),final_labels_opened_at_selection=False)
 save(OUT/'history_evidence.json',dict(files=records,excluded_ids=sorted(ids),possible_xml_hashes=sorted(hashes)))
 split['same_training_manifest_sha256']=sha(PREV/'datasets.json')
 save(OUT/'datasets.json',split);status('split_frozen',fresh=len(unique),train=1000,development=200,final=200)
 return split
def extract_one(item):
 role,g=item
 if role=='final':assert (OUT/'models_frozen.json').exists()
 from data import extract
 path=OUT/'raw'/role/(g['game_id']+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists() and path.with_suffix('.json').exists():
  meta=read(path.with_suffix('.json'));assert sha(path)==meta['npz_sha256'];return meta
 with ZipFile(g['source_zip']) as z:raw=z.read(g['member'])
 xml=gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
 assert hashlib.sha256(xml).hexdigest()==g['xml_sha256']
 a,meta=extract(g,32,False)
 assert 0<len(a['x'])<=32
 assert np.array_equal(a['y'].sum(-1),a['extra'][:,:3])
 assert np.all(a['y'].sum(1)<=a['x'][:,-35:-1])
 assert np.all(a['events'][:,:,2][(a['events'][:,:,1]==2)&(a['events'][:,:,0]!=0)]==0)
 with path.open('wb') as f:np.savez_compressed(f,**a);f.flush();os.fsync(f.fileno())
 meta['npz_sha256']=sha(path);save(path.with_suffix('.json'),meta)
 return meta
def raw(role):
 split=select();games=split[role]
 with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
  results=[]
  for i,m in enumerate(pool.map(extract_one,[(role,g) for g in games])):
   results.append(m)
   if (i+1)%25==0:status('raw_extract',role=role,games=i+1,total=len(games))
 save(OUT/f'{role}_index.json',dict(games=results,positions=sum(g['positions'] for g in results)))

if __name__=='__main__':
 if sys.argv[1]=='select':select()
 else:raw('final')
