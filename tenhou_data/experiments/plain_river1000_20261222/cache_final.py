from study import *
assert (OUT/'models_frozen.json').exists()
if not (OUT/'final_prepared.json').exists():
 ds=read(OUT/'datasets.json');chunks={k:[] for k in ('x','extra','events','y')};group=[]
 for i,g in enumerate(ds['final']):
  with np.load(OUT/'raw/final'/(g['game_id']+'.npz')) as z:
   for k in chunks:chunks[k].append(z[k])
   group.extend([i]*len(z['x']))
 target=OUT/'cache/final';target.mkdir(parents=True,exist_ok=True)
 a={k:np.concatenate(v) for k,v in chunks.items()};a['game']=np.array(group,np.int32)
 for k,v in a.items():
  with (target/(k+'.npy')).open('wb') as f:np.save(f,v);f.flush();os.fsync(f.fileno())
 save(OUT/'final_prepared.json',dict(games=200,positions=len(group),files={k:sha(target/(k+'.npy')) for k in a}))
 status('final_prepared',positions=len(group))
