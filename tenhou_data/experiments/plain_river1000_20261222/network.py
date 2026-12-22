import tensorflow as tf
import numpy as np
from study import *
def make(config,seed):
 tf.keras.utils.set_random_seed(seed);norm=read(OUT/'normalization.json')
 kinds=np.arange(34)[:,None];near=kinds+np.array([-2,-1,1,2])[None]
 valid=(kinds<27)&(near>=0)&(near<27)&(near//9==kinds//9)
 indices=np.array([start+np.clip(near,0,33) for start in (139,210,281)])
 class Model(tf.keras.Model):
  def __init__(self):
   super().__init__(name='count_mlp')
   self.a=tf.keras.layers.Dense(256,activation='gelu');self.d1=tf.keras.layers.Dropout(.1)
   self.b=tf.keras.layers.Dense(256,activation='gelu');self.d2=tf.keras.layers.Dropout(.1)
   self.out=tf.keras.layers.Dense(510)
   self.local_hidden=tf.keras.layers.Dense(16,activation='gelu',use_bias=False)
   self.local_out=tf.keras.layers.Dense(5,use_bias=False,kernel_initializer='zeros')
  def call(self,g,training=False):
   h=(g-tf.constant(norm['mean'],tf.float32))*tf.constant(norm['scale'],tf.float32)
   h=self.d1(self.a(h),training=training);h=self.d2(self.b(h),training=training)
   logits=tf.reshape(self.out(h),[-1,3,34,5])
   local=tf.gather(g,tf.constant(indices,tf.int32),axis=1)/4.*tf.constant(valid[None,None],tf.float32)
   if config=='plain':local=tf.zeros_like(local)
   delta=self.local_out(self.local_hidden(local));logits=logits+delta
   r=g[:,355:389][:,None,:,None];size=g[:,390:393][:,:,None,None];k=tf.cast(tf.range(5),tf.float32)[None,None,None]
   total=tf.reduce_sum(r,axis=2,keepdims=True)
   allowed=(k<=r)&(k<=size)&(size-k<=total-r)&(size>=0)
   return tf.nn.log_softmax(tf.where(allowed,logits,tf.constant(-1e9)),-1)
 return Model()
