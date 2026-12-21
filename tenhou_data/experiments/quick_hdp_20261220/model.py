"""Identical public-input MLP; H/D/P differ only in supervised loss terms."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf


class HDPModel(tf.keras.Model):
    def __init__(self,mean,scale):
        super().__init__(name='hdp_public_mlp')
        self.center=tf.constant(mean,tf.float32)
        self.scale=tf.constant(scale,tf.float32)
        self.hidden1=tf.keras.layers.Dense(128,activation='relu',name='shared128')
        self.dropout=tf.keras.layers.Dropout(.1,name='shared_dropout',seed=101)
        self.hidden2=tf.keras.layers.Dense(64,activation='relu',name='shared64')
        self.count_head=tf.keras.layers.Dense(510,name='counts')
        self.shanten_head=tf.keras.layers.Dense(21,name='shanten')
        self.ron_head=tf.keras.layers.Dense(102,name='opponent_ron',bias_initializer=tf.keras.initializers.Constant(-4.))
        self.union_head=tf.keras.layers.Dense(34,name='union_ron',bias_initializer=tf.keras.initializers.Constant(-4.))

    def call(self,features,training=False):
        h=(features-self.center)*self.scale
        h=self.hidden2(self.dropout(self.hidden1(h),training=training))
        count=tf.reshape(self.count_head(h),[-1,3,34,5])
        remaining=features[:,355:389]
        sizes=features[:,390:393]
        copies=tf.range(5,dtype=tf.float32)[None,None,None,:]
        possible=(copies<=remaining[:,None,:,None])&(copies<=sizes[:,:,None,None])
        count=tf.where(possible,count,tf.constant(-1e9,tf.float32))
        return dict(count_logits=count,shanten_logits=tf.reshape(self.shanten_head(h),[-1,3,7]),
                    ron_logits=tf.reshape(self.ron_head(h),[-1,3,34]),union_logits=self.union_head(h))


def loss_parts(out,truth,variant):
    hand=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.cast(truth['y'],tf.int32),logits=out['count_logits']))
    progress=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.cast(truth['shanten'],tf.int32),logits=out['shanten_logits']))
    mask=tf.cast(truth['candidates'],tf.float32)
    ron=tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.cast(truth['ron'],tf.float32),logits=out['ron_logits'])*mask[:,None,:])/tf.maximum(1.,3*tf.reduce_sum(mask))
    union=tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.cast(truth['union'],tf.float32),logits=out['union_logits'])*mask)/tf.maximum(1.,tf.reduce_sum(mask))
    legal=.5*(ron+union)
    total=hand if variant=='H' else progress+legal+(.1*hand if variant=='P' else 0.)
    return dict(total=total,hand=hand,progress=progress,legal=legal)


def infer(model,features):
    out=model(tf.constant(features,np.float32),training=False)
    return dict(count=tf.nn.softmax(out['count_logits'],-1).numpy(),
                shanten=tf.nn.softmax(out['shanten_logits'],-1).numpy(),
                ron=tf.nn.sigmoid(out['ron_logits']).numpy(),
                union=tf.nn.sigmoid(out['union_logits']).numpy())
