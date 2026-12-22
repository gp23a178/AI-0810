import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from joint_common import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(3);tf.config.threading.set_inter_op_parallelism_threads(1)
def main(key):
 target=OUT/'scores'/(key+'.npz');target.parent.mkdir(exist_ok=True);meta=target.with_suffix('.json')
 if target.exists() and meta.exists():assert sha(target)==read(meta)['sha256'];return
 frozen=read(OUT/'models_frozen.json')
 for name,h in frozen['sources'].items():assert sha(OUT/name)==h,('Frozen source changed',name)
 a=arrays('final');n=len(a['y']);ng=len(read(OUT/'datasets.json')['final']);start=time.monotonic()
 config,seed=key.rsplit('_',1)
 if config=='initial':
  fn=tf.saved_model.load(str(PREV/'models/control'/seed/'saved_model')).signatures['serving_default']
  p=np.empty((n,3,34,5),np.float32)
  for i in range(0,n,256):
   f=batch(a,slice(i,i+256))
   p[i:i+256]=fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
 else:
  fn=tf.saved_model.load(str(OUT/'models'/config/seed/'saved_model')).signatures['serving_default']
  p=np.empty((n,3,34,5),np.float32);order=np.argsort((a['events'][:,:,1]!=0).sum(1),kind='stable')
  for startbatch in range(0,n,32):
   ix=order[startbatch:startbatch+32];f=batch(a,ix)
   p[ix]=fn(features=tf.constant(f['x']),public_state=tf.constant(f['extra']),events=tf.constant(f['events']),
    public_tile_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']))['count_probabilities'].numpy()
 predict_seconds=time.monotonic()-start
 assert np.all(np.isfinite(p)) and np.allclose(p.sum(-1),1,atol=3e-6)
 assert np.all(p[a['prior']<=-1e8]==0)
 old=legacy();h,rows,strata=old.evaluate_one(p,a,a['game'],ng)
 matches=np.minimum(h,a['y']).sum(-1);exact=(h==a['y']).all(-1);sizes=a['extra'][:,:3]
 known=np.zeros((ng,4),float);confusion=np.zeros((ng,5,5),np.int64)
 for gi in range(ng):
  use=a['game']==gi;mask=use[:,None]&a['known']
  known[gi]=[matches[mask].sum(),mask.sum(),sizes[mask].sum(),exact[mask].sum()]
  np.add.at(confusion[gi],(a['y'][use].ravel(),h[use].ravel()),1)
 with target.open('wb') as f:np.savez_compressed(f,p=p,hands=h,game_metrics=rows,stratum_metrics=strata,known_anchor_metrics=known,confusion=confusion);f.flush();os.fsync(f.fileno())
 info=dict(model=key,sha256=sha(target),positions=n,opponent_hands=n*3,games=ng,
  inference_seconds=predict_seconds,total_scoring_seconds=time.monotonic()-start,
  matches=float(rows[:,0].sum()/rows[:,1].sum()),exact_size=True,shared_supply=True,zero_for_impossible_count=True)
 save(meta,info);status('scored',**info)
if __name__=='__main__':main(sys.argv[1])
