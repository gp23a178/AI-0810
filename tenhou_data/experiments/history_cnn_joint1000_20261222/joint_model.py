from joint_common import *
import tensorflow as tf
TEMPERATURE=read(OLD/'probability_calibration.json')['history_joint']['count_temperature']
def make_body(sample):
 norm=read(OLD/'normalization.json');old=module('joint_original_architecture',OLD/'models.py')
 body=old.ResearchModel('history_joint',norm['mean'],norm['variance'],width=64,blocks=2)
 # Dummy zeros only instantiate unused pretrained decoder variables; never private input.
 body(dict(x=sample['x'],extra=sample['extra'],events=sample['events'],teacher=tf.zeros([tf.shape(sample['x'])[0],3,34],tf.uint8)),training=False)
 body.load_weights(OLD/'models/history_joint/best.weights.h5')
 return body
def dynamic_features(t,p):
 kinds=np.arange(34)[:,None];off=np.array([-2,-1,1,2])[None];ix=kinds+off
 valid=(kinds<27)&(ix>=0)&(ix<27)&(ix//9==kinds//9)
 ix=tf.constant(np.clip(ix,0,33),tf.int32);valid=tf.constant(valid[None,None],tf.float32)
 expected=tf.reduce_sum(p*tf.cast(tf.range(5),tf.float32),-1)
 en=tf.gather(expected,ix,axis=2)*valid/4.
 presence=tf.gather(1-p[...,0],ix,axis=2)*valid
 return tf.concat([p,tf.math.log(tf.maximum(p,1e-8))/12.,t[...,10:60],en,presence,
                   t[...,68:75],tf.reduce_sum(p[...,2:],-1,keepdims=True),t[...,76:]],-1)
def calibrated(p):
 lp=tf.where(p>0,tf.math.log(tf.maximum(p,1e-30))/TEMPERATURE,tf.constant(-1e9))
 return tf.nn.softmax(lp,-1)
class Integrated:
 def __init__(self,seed,sample):
  self.body=make_body(sample)
  r=module('joint_rank_architecture',OUT.parent/'quick_rank_cnn100/rank_models.py')
  active=np.r_[legacy().parent.feature_mask('full_joint'),np.zeros(15,np.float32)]
  self.head=r.make_model('rank_cnn24',seed,active)
  self.head({k:sample[k] for k in ('t','prior','base')})
  self.head.load_weights(PREV/'models/control'/str(seed)/'best.weights.h5')
  assert self.head.count_params()==4613
  self.body_variables=[]
  for name in ('static1','static2','embeddings','position','blocks','event_norm','combine','marginal'):
   item=getattr(self.body,name)
   for layer in (item if isinstance(item,list) else [item]):self.body_variables.extend(layer.trainable_variables)
  assert len({id(v) for v in self.body_variables})==len(self.body_variables)
 def raw_p(self,f):
  out=self.body(dict(x=f['x'],extra=f['extra'],events=f['events']),training=False)
  return calibrated(out['probabilities'])
 def logp(self,f,cached=False):
  p=f['base'] if cached else self.raw_p(f)
  return self.head(dict(t=dynamic_features(f['t'],p),prior=f['prior'],base=p))
 def weight_hashes(self):
  import hashlib
  return dict(body=hashlib.sha256(b''.join(v.numpy().tobytes() for v in self.body.variables)).hexdigest(),
              head=hashlib.sha256(b''.join(v.numpy().tobytes() for v in self.head.variables)).hexdigest())
