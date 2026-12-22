import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from study_common import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
def score(key):
 target=OUT/'scores'/(key+'.npz');target.parent.mkdir(exist_ok=True);meta=target.with_suffix('.json')
 if target.exists() and meta.exists():assert sha(target)==read(meta)['sha256'];return
 frozen=read(OUT/'models_frozen.json')
 for name,h in frozen['sources'].items():assert sha(OUT/name)==h,'Frozen evaluation source changed'
 a=arrays('final');n=len(a['y']);ng=len(read(OUT/'datasets.json')['final'])
 start=time.monotonic()
 if key=='base':p=np.asarray(a['base'])
 else:
  old=key=='reference_oldcnn';width=140 if old else 155
  directory=Path(read(OUT/'protocol.json')['old_reference']['path']) if old else OUT/'models'/key.rsplit('_',1)[0]/key.rsplit('_',1)[1]
  fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
  chunks=[]
  for i in range(0,n,256):
   f=features(a,slice(i,i+256));f['t']=f['t'][...,:width]
   chunks.append(fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy())
  p=np.concatenate(chunks)
 predict_seconds=time.monotonic()-start
 assert np.all(np.isfinite(p)) and np.allclose(p.sum(-1),1,atol=2e-6)
 assert np.all(p[a['prior']<=-1e8]==0)
 old=legacy()
 h,rows,strata=old.evaluate_one(p,a,a['game'],ng)
 match=np.minimum(h,a['y']).sum(-1);exact=(h==a['y']).all(-1);sizes=a['extra'][:,:3]
 known=np.zeros((ng,4),float);confusion=np.zeros((5,5),np.int64)
 for gi in range(ng):
  mask=(a['game']==gi)[:,None]&a['known']
  known[gi]=[match[mask].sum(),mask.sum(),sizes[mask].sum(),exact[mask].sum()]
 np.add.at(confusion,(a['y'].ravel(),h.ravel()),1)
 # Timings include allocation and all metrics; inference is also recorded separately.
 with target.open('wb') as f:np.savez_compressed(f,p=p,hands=h,game_metrics=rows,stratum_metrics=strata,known_anchor_metrics=known,confusion=confusion);f.flush();os.fsync(f.fileno())
 info=dict(model=key,sha256=sha(target),positions=n,opponent_hands=n*3,games=ng,inference_seconds=predict_seconds,
  total_scoring_seconds=time.monotonic()-start,matches=float(rows[:,0].sum()/rows[:,1].sum()),
  exact_size=True,shared_supply=True,zero_for_impossible_count=True)
 save(meta,info);status('scored',**info)
if __name__=='__main__':score(sys.argv[1])
