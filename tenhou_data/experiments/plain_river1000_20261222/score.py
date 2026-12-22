import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from study import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
key=sys.argv[1];c,s=key.rsplit('_',1);target=OUT/'scores'/(key+'.npz');target.parent.mkdir(exist_ok=True)
if not target.with_suffix('.json').exists():
 frozen=read(OUT/'models_frozen.json')
 for n,h in frozen['sources'].items():assert sha(OUT/n)==h,n
 a=data('final');a['events']=np.load(OUT/'cache/final/events.npy',mmap_mode='r')
 fn=tf.saved_model.load(str(OUT/'models'/c/s/'saved_model')).signatures['serving_default']
 t=time.monotonic();p=np.concatenate([fn(public_features=tf.constant(a['g'][i:i+256]))['count_probabilities'].numpy() for i in range(0,len(a['g']),256)])
 assert np.isfinite(p).all() and np.allclose(p.sum(-1),1,atol=1e-6)
 inference=time.monotonic()-t
 h,rows,strata=legacy().evaluate_one(p,a,a['game'],200)
 confusion=np.zeros((200,5,5),np.int64)
 for gi in range(200):
  use=a['game']==gi;np.add.at(confusion[gi],(a['y'][use].ravel(),h[use].ravel()),1)
 with target.open('wb') as f:np.savez_compressed(f,p=p,hands=h,game_metrics=rows,stratum_metrics=strata,confusion=confusion);f.flush();os.fsync(f.fileno())
 info=dict(sha256=sha(target),matches=float(rows[:,0].sum()/rows[:,1].sum()),positions=len(p),inference_seconds=inference,total_seconds=time.monotonic()-t)
 save(target.with_suffix('.json'),info);status('scored',model=key,**info)
