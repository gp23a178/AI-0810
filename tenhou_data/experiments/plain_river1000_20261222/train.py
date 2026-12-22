import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from study import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
from network import make
import hashlib,math,fcntl
def checkpoint(m,o):
 def vv(vs):return tf.train.Checkpoint(**{f'v{i:04}':v if isinstance(v,tf.Variable) else v.value for i,v in enumerate(vs)})
 return tf.train.Checkpoint(model=vv(m.variables),optimizer=vv(o.variables))
def fit(c,s):
 d=OUT/'models'/c/str(s);d.mkdir(parents=True,exist_ok=True)
 if (d/'complete.json').exists():return
 assert not (OUT/'models_frozen.json').exists()
 a=data('train');v=data('development');tf.keras.backend.clear_session();m=make(c,s);m(a['g'][:8])
 initial=hashlib.sha256(b''.join(w.numpy().tobytes() for w in m.variables)).hexdigest()
 opt=tf.keras.optimizers.AdamW(.001,weight_decay=.0001);opt.build(m.trainable_variables)
 ck=checkpoint(m,opt);manager=tf.train.CheckpointManager(ck,str(d/'checkpoints'),max_to_keep=2)
 @tf.function(input_signature=[tf.TensorSpec([None,410],tf.float32),tf.TensorSpec([None,3,34],tf.uint8)])
 def step(g,y):
  with tf.GradientTape() as tape:
   lp=m(g,training=True);loss=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*lp,-1))
  grad=tape.gradient(loss,m.trainable_variables);grad,_=tf.clip_by_global_norm(grad,1.);opt.apply_gradients(zip(grad,m.trainable_variables));return loss
 @tf.function(input_signature=[tf.TensorSpec([None,410],tf.float32)])
 def pred(g):return m(g,training=False)
 statepath=d/'state.json'
 state=read(statepath) if statepath.exists() else dict(epoch=0,best=None,best_epoch=0,history=[],seconds=0.,initial=initial)
 if state['epoch']:ck.restore(state['checkpoint']).assert_consumed();assert state['initial']==initial
 start=time.monotonic();prior=state['seconds']
 for epoch in range(state['epoch'],120):
  tick=time.monotonic();factor=.05+.95*.5*(1+math.cos(math.pi*epoch/119));opt.learning_rate.assign(.001*factor)
  order=np.random.default_rng(s+epoch).permutation(len(a['y']));loss=0.
  for i in range(0,len(order),128):
   ix=order[i:i+128];loss+=float(step(a['g'][ix],np.asarray(a['y'][ix])))*len(ix)
  total=0.;cells=0
  for i in range(0,len(v['y']),256):
   lp=pred(v['g'][i:i+256]).numpy();y=v['y'][i:i+256];total-=np.take_along_axis(lp,y[...,None],-1).sum(dtype=np.float64);cells+=y.size
  score=float(total/cells);assert math.isfinite(score) and math.isfinite(loss)
  if state['best'] is None or score<state['best']:
   state['best']=score;state['best_epoch']=epoch+1;m.save_weights(d/'new.weights.h5');fsync(d/'new.weights.h5');os.replace(d/'new.weights.h5',d/'best.weights.h5')
  state['epoch']=epoch+1;state['history'].append(dict(epoch=epoch+1,train_nll=loss/len(order),development_nll=score,lr=float(opt.learning_rate.numpy()),seconds=time.monotonic()-tick))
  state['checkpoint']=manager.save(checkpoint_number=epoch+1);state['seconds']=prior+time.monotonic()-start;save(statepath,state)
  if (epoch+1)%5==0:status('epoch',config=c,seed=s,epoch=epoch+1,nll=score,best=state['best'],seconds=state['history'][-1]['seconds'])
 m.load_weights(d/'best.weights.h5')
 if c=='plain':
  assert np.all(m.local_out(m.local_hidden(tf.zeros([2,3,34,4]))).numpy()==0),'Plain branch must be exactly inactive'
 module=tf.Module();module.export_variables=[w.value for w in m.variables]
 @tf.function(input_signature=[tf.TensorSpec([None,410],tf.float32,name='public_features')])
 def infer(g):return {'count_probabilities':tf.exp(m(g,training=False))}
 tf.saved_model.save(module,str(d/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
 for p in (d/'saved_model').rglob('*'):
  if p.is_file():fsync(p)
 fn=tf.saved_model.load(str(d/'saved_model')).signatures['serving_default']
 actual=fn(public_features=tf.constant(a['g'][:8]))['count_probabilities'].numpy()
 assert np.allclose(actual,tf.exp(m(a['g'][:8])).numpy(),atol=1e-6)
 info=dict(config=c,seed=s,initial=initial,parameters=m.count_params(),epochs=120,best_epoch=state['best_epoch'],development_nll=state['best'],training_seconds=state['seconds'],history=state['history'],weights_sha256=sha(d/'best.weights.h5'),export_parity=True,pretrained_games=0,pretrained_weights_loaded=False)
 save(d/'complete.json',info);status('trained',config=c,seed=s,best_epoch=state['best_epoch'],nll=state['best'])
def main():
 c=sys.argv[1]
 with (OUT/f'train_{c}.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for s in SEEDS:fit(c,s)
if __name__=='__main__':main()
