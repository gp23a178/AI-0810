"""Independent candidate networks; no production predictor or GUI integration."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
from features import WIDTH,NAMES,COLOR_FEATURE_INDICES,COLOR_TILE_INDICES
from prepare import CANDIDATES
from pifw_count_distribution import TileCountDistribution
from pifw_probability_calibration import FiveClassCalibration
from pifw_context_calibration import PublicContextSignals
from pifw_tehai_yosoku import feature_names

@tf.keras.utils.register_keras_serializable(package='PIFWResearch')
class CumulativeAuxiliaryLoss(tf.keras.losses.Loss):
    def __init__(self,weight=.2,reduction='sum_over_batch_size',name='cumulative_auxiliary_loss'):
        super().__init__(name=name,reduction=reduction);self.weight=weight
    def call(self,truth,p):
        truth=tf.cast(truth,tf.int32)
        ce=tf.keras.losses.sparse_categorical_crossentropy(truth,p)
        q=tf.reverse(tf.cumsum(tf.reverse(p[:,:,1:],[-1]),axis=-1),[-1])
        t=tf.cast(truth[:,:,None]>=tf.range(1,5)[None,None,:],p.dtype)
        q=tf.clip_by_value(q,tf.keras.backend.epsilon(),1-tf.keras.backend.epsilon())
        binary=-tf.reduce_mean(t*tf.math.log(q)+(1-t)*tf.math.log1p(-q),axis=-1)
        return ce+self.weight*binary
    def get_config(self):return {**super().get_config(),'weight':self.weight}

def build_base(name,mean,variance):
    recipe=CANDIDATES[name];tf.keras.utils.set_random_seed(42)
    inputs=tf.keras.Input((WIDTH,),name='features');counts=inputs[:,:390]
    mu=np.asarray(mean[:390]);var=np.asarray(variance[:390])
    if name=='suit':
        ix=COLOR_FEATURE_INDICES[:,:390]
        moments=var+mu*mu;mu=mu[ix].mean(0);var=np.maximum(moments[ix].mean(0)-mu*mu,0)
    x=tf.keras.layers.Normalization(mean=mu,variance=var,name='counts_normalization')(counts)
    for i,units in enumerate([recipe['width'],recipe['width']//2]):
        x=tf.keras.layers.Dense(units,activation='relu',kernel_regularizer=tf.keras.regularizers.L2(recipe['l2']),name=f'counts_dense{i}')(x)
        x=tf.keras.layers.Dropout(recipe['dropout'],name=f'counts_dropout{i}')(x)
    if recipe['history']:
        h=tf.keras.layers.Normalization(mean=np.asarray(mean[390:]),variance=np.asarray(variance[390:]),name='history_normalization')(inputs[:,390:])
        h=tf.keras.layers.Dense(16,activation='relu',kernel_regularizer=tf.keras.regularizers.L2(.001),name='history_dense')(h)
        h=tf.keras.layers.Dropout(.15,name='history_dropout')(h)
        x=tf.keras.layers.Concatenate()([x,h])
    adjustment=tf.keras.layers.Dense(170,kernel_initializer='zeros',bias_initializer='zeros',name='count_adjustment')(x)
    p=TileCountDistribution()([counts,adjustment])
    return tf.keras.Model(inputs,p,name='base_'+name)

def compile_joint(joint,calibration=False):
    losses={name:(CumulativeAuxiliaryLoss(recipe['tail_weight']) if recipe['tail_weight'] and not calibration
                  else tf.keras.losses.SparseCategoricalCrossentropy()) for name,recipe in CANDIDATES.items()}
    metrics={name:[tf.keras.metrics.SparseCategoricalCrossentropy(name='nll'),
                   tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')] for name in CANDIDATES}
    joint.compile(optimizer=tf.keras.optimizers.Adam(.001),loss=losses,metrics=metrics,steps_per_execution=32)
    return joint

def build_joint(mean,variance):
    inputs={name:tf.keras.Input((WIDTH,),name=name) for name in ['common','rare','suit']}
    bases={name:build_base(name,mean,variance) for name in CANDIDATES}
    # No learned variable is shared across recipes; a summed loss has the same per-model gradients.
    seen=set()
    for base in bases.values():
        ids={id(v) for v in base.trainable_variables};assert not seen&ids;seen|=ids
    outputs={name:base(inputs['rare' if name=='rare' else 'suit' if name=='suit' else 'common']) for name,base in bases.items()}
    return compile_joint(tf.keras.Model(inputs,outputs,name='independent_candidate_training'))

def base_views(joint):return {n:joint.get_layer('base_'+n) for n in CANDIDATES}

def build_calibration_joint(bases):
    x=tf.keras.Input((WIDTH,),name='features');outputs={}
    for name,base in bases.items():
        base.trainable=False
        signals=PublicContextSignals(feature_names('counts'),name='signals_'+name)(x[:,:390])
        p=FiveClassCalibration(1e-5,name='calibration_'+name)([base(x,training=False),signals])
        outputs[name]=p
    return compile_joint(tf.keras.Model(x,outputs,name='independent_candidate_calibration'),True)

def calibration_head(joint):
    x=tf.keras.Input((WIDTH,),name='features')
    p=tf.keras.Input((len(CANDIDATES),34,5),name='frozen_probabilities')
    outputs={}
    for i,name in enumerate(CANDIDATES):
        signals=joint.get_layer('signals_'+name)(x[:,:390])
        outputs[name]=joint.get_layer('calibration_'+name)([p[:,i],signals])
    head=tf.keras.Model([p,x],outputs)
    losses={n:tf.keras.losses.SparseCategoricalCrossentropy() for n in CANDIDATES}
    metrics={n:[tf.keras.metrics.SparseCategoricalCrossentropy(name='nll')] for n in CANDIDATES}
    head.compile(optimizer=joint.optimizer,loss=losses,metrics=metrics,steps_per_execution=32)
    return head

def augment_batch(x,y,index):
    permutation=tf.random.stateless_uniform([tf.shape(x)[0]],seed=tf.stack([tf.constant(20261206,tf.int64),tf.cast(index,tf.int64)]),
        minval=0,maxval=6,dtype=tf.int32)
    xi=tf.gather(tf.constant(COLOR_FEATURE_INDICES,dtype=tf.int32),permutation)
    yi=tf.gather(tf.constant(COLOR_TILE_INDICES,dtype=tf.int32),permutation)
    return tf.gather(x,xi,batch_dims=1),tf.gather(y,yi,batch_dims=1)
