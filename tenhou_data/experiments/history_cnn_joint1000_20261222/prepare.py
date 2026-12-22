import concurrent.futures,gzip,hashlib,multiprocessing,os,random,re,sys,time
from zipfile import ZipFile
from joint_common import *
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
def cache(role):
 if (OUT/f'{role}_prepared.json').exists():return
 if role=='final':assert (OUT/'models_frozen.json').exists()
 import tensorflow as tf
 tf.config.threading.set_intra_op_parallelism_threads(3);tf.config.threading.set_inter_op_parallelism_threads(2)
 from evaluate import public_forward,temperature
 from anchor_features import aggregate,self_test
 self_test()
 split=select();games=split[role];index=read(OUT/f'{role}_index.json');n=index['positions']
 directory=OUT/'cache'/role;directory.mkdir(parents=True,exist_ok=True)
 specs={'t':((n,3,34,155),'float32'),'prior':((n,3,34,5),'float32'),'base':((n,3,34,5),'float32'),
 'y':((n,3,34),'uint8'),'x':((n,390),'uint8'),'extra':((n,224),'float32'),
 'events':((n,256,6),'uint8'),'game':((n,),'int32'),'known':((n,3),'bool')}
 statepath=directory/'progress.json'
 state=read(statepath) if statepath.exists() else dict(games=0,positions=0)
 maps={k:np.lib.format.open_memmap(directory/(k+'.npy'),mode='r+' if statepath.exists() else 'w+',dtype=dtype,shape=shape)
       for k,(shape,dtype) in specs.items()}
 body=tf.saved_model.load(str(OLD/'models/history_joint/saved_model'))
 temp=read(OLD/'probability_calibration.json')['history_joint']['count_temperature'];old=legacy()
 for gi in range(state['games'],len(games)):
  with np.load(OUT/'raw'/role/(games[gi]['game_id']+'.npz')) as z:a={k:z[k] for k in ('x','extra','events','y')}
  count=len(a['x']);start=state['positions'];end=start+count
  a['base']=temperature(public_forward(body,'history_joint',a['x'].astype(np.float32),a['extra'],a['events'])['p'],temp)
  f=old.features(a);new,known=aggregate(a['events'])
  assert f['t'].shape[-1]==140 and new.shape[-1]==15
  assert np.all(np.take_along_axis(f['prior'],a['y'][...,None],axis=-1)>-1e8)
  if gi==0:
   fake=dict(a,y=np.zeros_like(a['y']));f2=old.features(fake)
   assert all(np.array_equal(f[k],f2[k]) for k in f),'Label leakage in features'
  maps['t'][start:end,:,:,:140]=f['t'];maps['t'][start:end,:,:,140:]=new
  for k in ('prior','base'):maps[k][start:end]=f[k]
  for k in ('x','extra','events','y'):maps[k][start:end]=a[k]
  maps['game'][start:end]=gi;maps['known'][start:end]=known
  for arr in maps.values():arr.flush()
  state=dict(games=gi+1,positions=end);save(statepath,state)
  if (gi+1)%25==0:status('public_features',role=role,games=gi+1,total=len(games))
 assert state['positions']==n
 for k in maps:fsync(directory/(k+'.npy'))
 save(OUT/f'{role}_prepared.json',dict(timestamp=time.time(),games=len(games),positions=n,
  files={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=sha(directory/(k+'.npy'))) for k,v in maps.items()},
  label_invariance_checked=True,hidden_draws_masked=True))
 status('prepared',role=role,games=len(games),positions=n)
if __name__=='__main__':
 role=sys.argv[2] if len(sys.argv)>2 else None
 if sys.argv[1]=='select':select()
 elif sys.argv[1]=='raw':raw(role)
 elif sys.argv[1]=='cache':cache(role)
