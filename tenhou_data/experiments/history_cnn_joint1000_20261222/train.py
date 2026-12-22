import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from joint_common import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(1)
from joint_model import Integrated
import math,fcntl
SPEC={k:tf.TensorSpec([None]+shape,dtype) for k,shape,dtype in [
 ('x',[390],tf.float32),('extra',[224],tf.float32),('events',[None,6],tf.uint8),
 ('t',[3,34,155],tf.float32),('prior',[3,34,5],tf.float32),('base',[3,34,5],tf.float32)]}
def checkpoint_for(m,headopt,bodyopt):
 def vv(vs):return tf.train.Checkpoint(**{f'v{i:04}':v if isinstance(v,tf.Variable) else v.value for i,v in enumerate(vs)})
 return tf.train.Checkpoint(body=vv(m.body.variables),head=vv(m.head.variables),
  head_optimizer=vv(headopt.variables),body_optimizer=vv(bodyopt.variables))
def save_weights(m,d):
 for key,model in [('body',m.body),('head',m.head)]:
  path=d/(key+'.best.weights.h5');tmp=d/(key+'.new.weights.h5')
  model.save_weights(tmp);fsync(tmp);os.replace(tmp,path)
def load_weights(m,d):
 m.body.load_weights(d/'body.best.weights.h5');m.head.load_weights(d/'head.best.weights.h5')
def nll(p,a):
 return float(-np.log(np.maximum(np.take_along_axis(p,a['y'][...,None],-1)[...,0],1e-30)).mean(dtype=np.float64))
def fit(config,seed):
 d=OUT/'models'/config/str(seed);d.mkdir(parents=True,exist_ok=True)
 if (d/'complete.json').exists():
  info=read(d/'complete.json')
  for k in ('body','head'):assert sha(d/(k+'.best.weights.h5'))==info[k+'_weights_sha256']
  return
 assert not (OUT/'models_frozen.json').exists()
 a=arrays('train');dev=arrays('development')
 sample={k:tf.constant(v) for k,v in batch(a,slice(0,8)).items()}
 tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
 m=Integrated(seed,sample);initial=m.weight_hashes();joint=config=='joint'
 hv=list(m.head.trainable_variables);bv=list(m.body_variables) if joint else []
 ho=tf.keras.optimizers.AdamW(.0001,weight_decay=.0001);ho.build(hv)
 bo=tf.keras.optimizers.AdamW(.00001,weight_decay=.0001);bo.build(bv)
 ck=checkpoint_for(m,ho,bo);manager=tf.train.CheckpointManager(ck,str(d/'checkpoints'),max_to_keep=2)
 @tf.function(input_signature=[SPEC,tf.TensorSpec([None,3,34],tf.uint8)])
 def gradients(f,y):
  with tf.GradientTape() as tape:
   lp=m.logp(f,cached=not joint)
   ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*lp,-1))
   kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-lp),-1))
   loss=ce+.05*kl
  grads=tape.gradient(loss,hv+bv)
  return loss,[tf.convert_to_tensor(g) for g in grads]
 @tf.function(reduce_retracing=True)
 def apply(gs):
  g,_=tf.clip_by_global_norm(gs[:len(hv)],1.);ho.apply_gradients(zip(g,hv))
  if joint:
   bg,_=tf.clip_by_global_norm(gs[len(hv):],1.);bo.apply_gradients(zip(bg,bv))
 @tf.function(input_signature=[SPEC])
 def forward(f):return m.logp(f,cached=not joint)
 def validate():
  total=0.;cells=0
  # Sorted evaluation improves padding costs and retains every example.
  lengths=(dev['events'][:,:,1]!=0).sum(1);ixs=np.argsort(lengths,kind='stable')
  for start in range(0,len(ixs),32 if joint else 256):
   ix=ixs[start:start+(32 if joint else 256)]
   lp=forward(batch(dev,ix)).numpy();y=dev['y'][ix]
   total-=np.take_along_axis(lp,y[...,None],-1).sum(dtype=np.float64);cells+=y.size
  return float(total/cells)
 statepath=d/'state.json'
 if statepath.exists():
  state=read(statepath);ck.restore(state['checkpoint']).assert_consumed()
  assert state['initial']==initial
 else:
  before=validate();save_weights(m,d)
  state=dict(epoch=0,best_epoch=0,best_nll=before,history=[],completed_epoch_seconds=0.,initial=initial)
  state['checkpoint']=manager.save(checkpoint_number=0);save(statepath,state)
 start=time.monotonic();prior_seconds=state['completed_epoch_seconds']
 lengths=(a['events'][:,:,1]!=0).sum(1)
 for epoch in range(state['epoch'],20):
  tick=time.monotonic();factor=.1+.9*.5*(1+math.cos(math.pi*epoch/19))
  ho.learning_rate.assign(.0001*factor);bo.learning_rate.assign(.00001*factor)
  order=np.random.default_rng(seed+epoch+20261222).permutation(len(a['y']));loss_sum=0.;seen=0
  for bi in range(0,len(order),128):
   ix=order[bi:bi+128];ix=ix[np.argsort(lengths[ix],kind='stable')]
   accumulated=None
   for j in range(0,len(ix),16):
    micro=ix[j:j+16];f=batch(a,micro);loss,gs=gradients(f,np.asarray(a['y'][micro]))
    ratio=len(micro)/len(ix);gs=[g*ratio for g in gs]
    accumulated=gs if accumulated is None else [u+v for u,v in zip(accumulated,gs)]
    loss_sum+=float(loss)*len(micro);seen+=len(micro)
   apply(accumulated)
   if joint and (bi//128+1)%50==0:status('training_batches',config=config,seed=seed,epoch=epoch+1,batches=bi//128+1,total=math.ceil(len(order)/128))
  assert seen==len(a['y'])
  score=validate();assert math.isfinite(score) and math.isfinite(loss_sum)
  if score<state['best_nll']:
   state['best_nll']=score;state['best_epoch']=epoch+1;save_weights(m,d)
  state['epoch']=epoch+1
  state['history'].append(dict(epoch=epoch+1,train_loss=loss_sum/seen,development_nll=score,head_lr=float(ho.learning_rate.numpy()),body_lr=float(bo.learning_rate.numpy()),epoch_seconds=time.monotonic()-tick))
  state['checkpoint']=manager.save(checkpoint_number=epoch+1);state['completed_epoch_seconds']=prior_seconds+time.monotonic()-start
  save(statepath,state);status('epoch',config=config,seed=seed,epoch=epoch+1,development_nll=score,best=state['best_nll'],best_epoch=state['best_epoch'],seconds=time.monotonic()-tick)
 load_weights(m,d);after=m.weight_hashes()
 assert (after['body']!=initial['body']) if joint and state['best_epoch']>0 else (after['body']==initial['body'])
 # Unified public-only export always recomputes body probabilities. Frozen cached/live parity checked here.
 module=tf.Module();module.export_variables=[v.value for v in m.body.variables+m.head.variables]
 @tf.function(input_signature=[tf.TensorSpec([None,390],tf.float32,name='features'),tf.TensorSpec([None,224],tf.float32,name='public_state'),
  tf.TensorSpec([None,None,6],tf.uint8,name='events'),tf.TensorSpec([None,3,34,155],tf.float32,name='public_tile_features'),tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior')])
 def infer(x,extra,events,t,prior):
  f=dict(x=x,extra=extra,events=events,t=t,prior=prior)
  return {'count_probabilities':tf.exp(m.logp(f,cached=False))}
 tf.saved_model.save(module,str(d/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
 for p in (d/'saved_model').rglob('*'):
  if p.is_file():fsync(p)
 fn=tf.saved_model.load(str(d/'saved_model')).signatures['serving_default']
 p=fn(features=sample['x'],public_state=sample['extra'],events=sample['events'],public_tile_features=sample['t'],public_log_prior=sample['prior'])['count_probabilities'].numpy()
 assert np.allclose(p,tf.exp(m.logp(sample,cached=not joint)).numpy(),atol=3e-6)
 assert np.all(p[sample['prior'].numpy()<=-1e8]==0)
 info=dict(config=config,seed=seed,epochs=state['epoch'],best_epoch=state['best_epoch'],development_nll=state['best_nll'],
  initial=initial,final=after,history=state['history'],training_seconds=state['completed_epoch_seconds'],
  body_weights_sha256=sha(d/'body.best.weights.h5'),head_weights_sha256=sha(d/'head.best.weights.h5'),
  export_parity=True,frozen_body_unchanged=(after['body']==initial['body']),input_only_public=True,
  head_parameters=m.head.count_params(),body_parameters=m.body.count_params(),body_optimized_parameters=sum(int(np.prod(v.shape)) for v in bv),
  initialization='previous1000 control seed-specific best; same original body')
 save(d/'complete.json',info);status('trained',config=config,seed=seed,epoch=state['epoch'],best_epoch=state['best_epoch'],development_nll=state['best_nll'])
def main():
 config=sys.argv[1];assert config in CONFIGS
 with (OUT/f'train_{config}.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for seed in SEEDS:fit(config,seed)
if __name__=='__main__':main()
