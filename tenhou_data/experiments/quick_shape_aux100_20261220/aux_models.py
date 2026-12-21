"""Identical hand architecture; only auxiliary loss switches differ."""
import importlib.util
from pathlib import Path
import numpy as np
import tensorflow as tf
spec=importlib.util.spec_from_file_location('shape_common_relations',Path(__file__).resolve().parent.parent/'quick_local_global100_20261220/relations.py')
rel=importlib.util.module_from_spec(spec);spec.loader.exec_module(rel)
CONFIGS=('hand','progress','shape','both')
PARAMETERS=5428
def make_model(seed,active):
    tf.keras.utils.set_random_seed(seed)
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='whole_hand_auxiliary')
            self.hidden=tf.keras.layers.Dense(24,activation='gelu')
            self.relations=rel.Relations('local')
            self.channel=tf.keras.layers.Dense(24,activation='gelu')
            self.output_layer=tf.keras.layers.Dense(5,kernel_initializer='zeros',bias_initializer='zeros')
            self.aux=[tf.keras.layers.Dense(c,kernel_initializer='zeros',bias_initializer='zeros',name=n) for c,n in zip((7,7,5,4),('shanten','pair_kinds','triplet_kinds','quad_kinds'))]
        def call(self,f):
            h=self.channel(self.relations(self.hidden(f['t']*active)))
            logits=tf.math.log(tf.maximum(f['base'],1e-30))+2*tf.tanh(self.output_layer(h))
            hand=tf.nn.log_softmax(tf.where(f['prior']>-1e8,logits,tf.constant(-1e9)),-1)
            pooled=tf.concat([tf.reduce_mean(h,axis=2),tf.reduce_max(h,axis=2)],-1)
            return (hand,)+tuple(tf.nn.log_softmax(layer(pooled),-1) for layer in self.aux)
    return Model()
