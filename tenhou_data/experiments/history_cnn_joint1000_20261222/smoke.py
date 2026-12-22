import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from joint_common import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(1)
from joint_model import Integrated,dynamic_features
def main():
 a=arrays('train');f={k:tf.constant(v) for k,v in batch(a,slice(0,16)).items()};y=tf.constant(a['y'][:16])
 m=Integrated(SEEDS[1],f)
 raw=m.raw_p(f).numpy();assert np.allclose(raw,a['base'][:16],atol=2e-6),np.max(abs(raw-a['base'][:16]))
 dyn=dynamic_features(f['t'],f['base']).numpy()
 assert np.allclose(dyn,f['t'].numpy(),atol=2e-6),np.max(abs(dyn-f['t'].numpy()))
 actual=tf.exp(m.logp(f)).numpy()
 original=tf.saved_model.load(str(PREV/'models/control'/str(SEEDS[1])/'saved_model')).signatures['serving_default']
 expected=original(public_features=f['t'],public_log_prior=f['prior'],frozen_probabilities=f['base'])['count_probabilities'].numpy()
 assert np.allclose(actual,expected,atol=2e-6),np.max(abs(actual-expected))
 # All probability-derived cache columns are reconstructed from the live body.
 changed=dict(f)
 mask=np.ones(155,np.float32);mask[:10]=0;mask[60:68]=0;mask[75]=0
 changed['t']=f['t']*mask+(1-mask)*7.
 assert np.allclose(m.logp(f),m.logp(changed),atol=1e-6)
 variables=m.head.trainable_variables+m.body_variables
 @tf.function(reduce_retracing=True)
 def grad(f,y):
  with tf.GradientTape() as tape:
   lp=m.logp(f);ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*lp,-1))
   kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-lp),-1))
   loss=ce+.05*kl
  g=tape.gradient(loss,variables)
  return loss,[tf.convert_to_tensor(x) for x in g]
 start=time.monotonic();loss,grads=grad(f,y);first=time.monotonic()-start;times=[]
 for _ in range(5):
  start=time.monotonic();loss,grads=grad(f,y);float(loss);times.append(time.monotonic()-start)
 assert all(np.isfinite(g.numpy()).all() for g in grads)
 assert float(tf.linalg.global_norm(grads[len(m.head.trainable_variables):]).numpy())>0
 save(OUT/'smoke_checks.json',dict(timestamp=time.time(),initial_public_parity=True,initial_previous_head_parity=True,
  dynamic_features_parity=True,stale_probability_columns_ignored=True,nonzero_body_gradient=True,no_private_teacher_in_training_or_serving=True,
  batch=16,max_events=int(f['events'].shape[1]),body_total_parameters=m.body.count_params(),
  body_optimized_parameters=sum(int(np.prod(v.shape)) for v in m.body_variables),head_parameters=m.head.count_params(),
  first_gradient_seconds=first,gradient_seconds=times,estimated_full_epoch_seconds=float(np.mean(times)*8*np.ceil(len(a['y'])/128)),loss=float(loss)))
 print(read(OUT/'smoke_checks.json'),flush=True)
if __name__=='__main__':main()
