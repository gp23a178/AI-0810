"""Matched pointwise count correction: none, center river, center plus four neighbors."""
import numpy as np
import tensorflow as tf

PARAMETERS=4677
def feature_mask(config):
    assert config in ('A','B','C')
    active=np.zeros(140,np.float32);active[:40]=1
    if config in ('B','C'):active[73]=1
    if config=='C':active[52:56]=1
    return active

def make_model(config,seed):
    tf.keras.utils.set_random_seed(seed);active=tf.constant(feature_mask(config))
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='river_neighborhood_'+config)
            self.hidden=tf.keras.layers.Dense(32,activation='gelu')
            self.output_layer=tf.keras.layers.Dense(5,kernel_initializer='zeros',bias_initializer='zeros')
        def call(self,f):
            delta=2*tf.tanh(self.output_layer(self.hidden(f['t']*active)))
            logits=tf.math.log(tf.maximum(f['base'],1e-30))+delta
            return tf.nn.log_softmax(tf.where(f['prior']>-1e8,logits,tf.constant(-1e9)),-1)
    return Model()
