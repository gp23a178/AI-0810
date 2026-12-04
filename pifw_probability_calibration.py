"""Five-class, public-information calibration of a frozen count-distribution model."""
import hashlib
import numpy as np
import tensorflow as tf
import pifw_count_distribution  # register the frozen base layer for Keras reloads

@tf.keras.utils.register_keras_serializable(package='PIFW')
class PublicDiscardSignals(tf.keras.layers.Layer):
    def __init__(self, feature_names, **kwargs):
        super().__init__(**kwargs)
        self.feature_names=list(feature_names)
        self.target=self.feature_names.index('target_relative_1')
        self.river_start=[self.feature_names.index(f'seat{i}_river_1') for i in range(1,4)]
        self.meld_start=[self.feature_names.index(f'seat{i}_meld_1') for i in range(1,4)]
        tile=np.arange(34);suit=np.minimum(tile//9,3)
        same=suit[:,None]==suit[None,:];distance=abs(tile[:,None]-tile[None,:])
        self.same=tf.constant(same.astype(np.float32))
        self.neighbors=tf.constant((same & (tile[:,None]<27) & (distance>=1) & (distance<=2)).astype(np.float32))
    def call(self,rows):
        seat=tf.argmax(rows[:,self.target:self.target+3],axis=1,output_type=tf.int32)
        tile=tf.range(34)[None,:]
        river=tf.gather(rows,tf.gather(tf.constant(self.river_start),seat)[:,None]+tile,batch_dims=1)
        meld=tf.gather(rows,tf.gather(tf.constant(self.meld_start),seat)[:,None]+tile,batch_dims=1)
        total=tf.reduce_sum(river,axis=1,keepdims=True);meld_total=tf.reduce_sum(meld,axis=1,keepdims=True)
        phase=tf.minimum(total,15.)/15.
        river_bias=tf.matmul(river,self.same)/tf.maximum(total,1.)-tf.cast(total>0,tf.float32)*.25
        meld_bias=tf.matmul(meld,self.same)/tf.maximum(meld_total,1.)-tf.cast(meld_total>0,tf.float32)*.25
        signals=tf.stack([tf.clip_by_value(river,0.,2.)/2.,
            tf.clip_by_value(tf.matmul(river,self.neighbors),0.,4.)/4.,
            river_bias,meld_bias,river_bias*phase,meld_bias*phase],axis=-1)
        return signals*(rows[:,-35:-1,None]/4.)
    def get_config(self):return {**super().get_config(),'feature_names':self.feature_names}

@tf.keras.utils.register_keras_serializable(package='PIFW')
class FiveClassCalibration(tf.keras.layers.Layer):
    def __init__(self,regularization=1e-5,**kwargs):
        super().__init__(**kwargs);self.regularization=regularization
        # Count zero is the reference logit. Softmax normalization calibrates all five classes.
        self.adjustment=tf.keras.layers.Dense(4,kernel_initializer='zeros',bias_initializer='zeros',
            kernel_regularizer=tf.keras.regularizers.L2(regularization))
    def build(self,input_shape):
        self.adjustment.build(input_shape[1]);super().build(input_shape)
    def call(self,inputs):
        probabilities,signals=inputs
        adjustment=self.adjustment(signals)
        adjustment=tf.concat([tf.zeros_like(adjustment[:,:,:1]),adjustment],axis=-1)
        logits=tf.math.log(tf.maximum(probabilities,1e-30))+adjustment
        return tf.nn.softmax(tf.where(probabilities>0,logits,tf.cast(-1e9,logits.dtype)),axis=-1)
    def get_config(self):return {**super().get_config(),'regularization':self.regularization}

def build_calibrated_model(base,feature_names,learning_rate=.001,regularization=1e-5):
    base.trainable=False
    inputs=tf.keras.Input((len(feature_names),),name='features')
    probabilities=base(inputs,training=False)
    signals=PublicDiscardSignals(feature_names,name='public_discard_signals')(inputs)
    calibrated=FiveClassCalibration(regularization,name='five_class_calibration')([probabilities,signals])
    model=tf.keras.Model(inputs,calibrated,name='calibrated_count_distribution')
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='count_accuracy')])
    return model

def frozen_base(model):
    return next(layer for layer in model.layers if isinstance(layer,tf.keras.Model))

def weights_digest(model):
    digest=hashlib.sha256()
    for value in model.get_weights():
        digest.update(str((value.shape,str(value.dtype))).encode());digest.update(value.tobytes())
    return digest.hexdigest()
