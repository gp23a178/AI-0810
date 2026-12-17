"""Same C count head; global D or query-dependent E six-bin river weights."""
import numpy as np
import tensorflow as tf
from history import RIVER_INDICES
PARAMETERS=4725

def feature_mask(config):
    assert config in ('D','E')
    mask=np.zeros(140,np.float32);mask[:40]=1;mask[52:56]=1;mask[73]=1
    return mask

def make_model(config,seed):
    assert config in ('D','E');tf.keras.utils.set_random_seed(seed)
    active=tf.constant(feature_mask(config));qmask=tf.constant(np.array([1,0,0,0,0,0,0,0] if config=='D' else [1]*8,np.float32))
    projection=tf.one_hot(RIVER_INDICES,140,dtype=tf.float32)
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='river_history_'+config)
            self.hidden=tf.keras.layers.Dense(32,activation='gelu')
            self.output_layer=tf.keras.layers.Dense(5,kernel_initializer='zeros',bias_initializer='zeros')
            self.history_kernel=self.add_weight(name='history_kernel',shape=(8,6),initializer='zeros')
        def attention(self,q):
            logits=2*tf.tanh(tf.einsum('notq,qb->notb',q*qmask,self.history_kernel))
            return tf.nn.softmax(logits,-1)*6
        def call(self,f):
            scale=tf.reduce_sum(f['h']*self.attention(f['q'])[...,None,:],-1)
            t=f['t']*active;river=tf.gather(t,RIVER_INDICES,axis=-1)
            t=t+tf.einsum('notk,kf->notf',river*(scale-1),projection)
            delta=2*tf.tanh(self.output_layer(self.hidden(t)))
            logits=tf.math.log(tf.maximum(f['base'],1e-30))+delta
            return tf.nn.log_softmax(tf.where(f['prior']>-1e8,logits,tf.constant(-1e9)),-1)
    return Model()
