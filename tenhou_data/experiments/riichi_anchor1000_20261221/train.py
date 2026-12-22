import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from study_common import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
from anchor_model import make_model
import hashlib,math,fcntl
def ckpt(model,opt):
 def vv(vs):return tf.train.Checkpoint(**{f'v{i:04}':v if isinstance(v,tf.Variable) else v.value for i,v in enumerate(vs)})
 return tf.train.Checkpoint(model_variables=vv(model.variables),optimizer_variables=vv(opt.variables))
def fit(config,seed):
 directory=OUT/'models'/config/str(seed);directory.mkdir(parents=True,exist_ok=True)
 if (directory/'complete.json').exists():
  info=read(directory/'complete.json');assert sha(directory/'best.weights.h5')==info['weights_sha256'];return
 assert not (OUT/'models_frozen.json').exists()
 train=arrays('train');dev=arrays('development')
 sample={k:tf.constant(v) for k,v in features(train,slice(0,8)).items()}
 tf.keras.backend.clear_session();model=make_model(config,seed,sample)
 initial=hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest()
 opt=tf.keras.optimizers.AdamW(.0005,weight_decay=.0001);opt.build(model.trainable_variables)
 checkpoint=ckpt(model,opt);manager=tf.train.CheckpointManager(checkpoint,str(directory/'checkpoints'),max_to_keep=2)
 stpath=directory/'state.json'
 state=read(stpath) if stpath.exists() else dict(epoch=0,best_nll=None,best_epoch=0,bad=0,history=[],completed_epoch_seconds=0.)
 if state['epoch']:
  checkpoint.restore(state['checkpoint']).assert_consumed()
 start=time.monotonic();prior_seconds=state['completed_epoch_seconds']
 @tf.function(input_signature=[{'t':tf.TensorSpec([None,3,34,155],tf.float32),'prior':tf.TensorSpec([None,3,34,5],tf.float32),'base':tf.TensorSpec([None,3,34,5],tf.float32)},tf.TensorSpec([None,3,34],tf.uint8)])
 def step(f,y):
  with tf.GradientTape() as tape:
   lp=model(f);ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*lp,-1))
   kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-lp),-1))
   loss=ce+.05*kl
  grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.)
  opt.apply_gradients(zip(grads,model.trainable_variables));return loss
 @tf.function(reduce_retracing=True)
 def forward(f):return model(f)
 for epoch in range(state['epoch'],80):
  if epoch>=25 and state['bad']>=12:break
  before=time.monotonic();order=np.random.default_rng(seed+epoch).permutation(len(train['y']))
  losses=[];weights=[]
  for i in range(0,len(order),128):
   ix=order[i:i+128]
   loss=float(step(features(train,ix),np.asarray(train['y'][ix])).numpy());assert math.isfinite(loss)
   losses.append(loss);weights.append(len(ix))
  total=0.;cells=0
  for i in range(0,len(dev['y']),256):
   lp=forward(features(dev,slice(i,i+256))).numpy();y=dev['y'][i:i+256]
   total-=np.take_along_axis(lp,y[...,None],-1).sum(dtype=np.float64);cells+=y.size
  nll=float(total/cells);assert math.isfinite(nll)
  oldbest=state['best_nll']
  if oldbest is None or nll<oldbest:
   model.save_weights(directory/'new.weights.h5');fsync(directory/'new.weights.h5')
   os.replace(directory/'new.weights.h5',directory/'best.weights.h5')
   state['best_nll']=nll;state['best_epoch']=epoch+1
  state['bad']=0 if oldbest is None or nll<oldbest-1e-5 else state['bad']+1
  if state['bad']>0 and state['bad']%5==0:opt.learning_rate.assign(max(float(opt.learning_rate.numpy())*.5,1e-5))
  state['epoch']=epoch+1
  state['history'].append(dict(epoch=epoch+1,train_loss=float(np.average(losses,weights=weights)),development_nll=nll,learning_rate=float(opt.learning_rate.numpy()),epoch_seconds=time.monotonic()-before))
  state['checkpoint']=manager.save(checkpoint_number=epoch+1)
  state['completed_epoch_seconds']=prior_seconds+time.monotonic()-start
  state['initial_weights_sha256']=initial
  save(stpath,state)
  status('epoch',config=config,seed=seed,epoch=epoch+1,nll=nll,best=state['best_nll'],bad=state['bad'],seconds=time.monotonic()-before)
 model.load_weights(directory/'best.weights.h5')
 module=tf.Module();module.export_variables=[v.value for v in model.variables]
 @tf.function(input_signature=[tf.TensorSpec([None,3,34,155],tf.float32,name='public_features'),tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities')])
 def infer(t,prior,base):return {'count_probabilities':tf.exp(model(dict(t=t,prior=prior,base=base)))}
 tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
 for p in directory.rglob('*'):
  if p.is_file():fsync(p)
 fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
 p=fn(public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'])['count_probabilities'].numpy()
 assert np.allclose(p,tf.exp(model(sample)).numpy(),atol=1e-6)
 assert np.all(p[train['prior'][:8]<=-1e8]==0)
 # The original standard branch must ignore the 15 additional columns exactly.
 if config=='control':
  changed=dict(sample);changed['t']=tf.concat([sample['t'][...,:140],tf.ones_like(sample['t'][...,140:])*13.],-1)
  assert np.array_equal(model(sample).numpy(),model(changed).numpy())
 info=dict(config=config,seed=seed,parameters=model.count_params(),training_games=1000,
  training_positions=len(train['y']),development_positions=len(dev['y']),frozen_backbone_games=2000,
  epochs=state['epoch'],best_epoch=state['best_epoch'],development_nll=state['best_nll'],
  training_seconds=state['completed_epoch_seconds'],history=state['history'],initial_weights_sha256=initial,
  weights_sha256=sha(directory/'best.weights.h5'),export_parity=True,standard_extra_invariance=config=='control',
  effective_feature_count=151 if config=='anchor' else 136,nominal_input_features=155)
 save(directory/'complete.json',info);status('trained',**{k:info[k] for k in ('config','seed','epochs','best_epoch','development_nll','training_seconds')})
def main():
 config=sys.argv[1];assert config in CONFIGS
 with (OUT/f'train_{config}.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for seed in SEEDS:fit(config,seed)
if __name__=='__main__':main()
