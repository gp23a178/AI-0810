"""Small residual count heads; suit-bounded depthwise rank convolution."""
import numpy as np
import tensorflow as tf

CONFIGS=('dense32','pointwise24','rank_cnn24')
PARAMETERS=dict(dense32=4677,pointwise24=4253,rank_cnn24=4253)

class RankMix(tf.keras.layers.Layer):
    def __init__(self,mix_neighbors,channels=24):
        super().__init__(name='rank_mix');self.mix_neighbors=mix_neighbors;self.channels=channels
        kinds=np.arange(34)[:,None];offsets=np.arange(-2,3)[None,:];near=kinds+offsets
        valid=(offsets==0)|((kinds<27)&(near>=0)&(near<27)&(near//9==kinds//9))
        self.indices=tf.constant(np.clip(near,0,33),tf.int32)
        self.valid=tf.constant(valid[None,None,:,:,None],tf.float32)
        active=np.ones((5,1),np.float32) if mix_neighbors else np.array([[0],[0],[1],[0],[0]],np.float32)
        self.active=tf.constant(active[None,None,None],tf.float32)
        initial=np.zeros((5,channels),np.float32);initial[2]=1
        self.kernel=self.add_weight(name='kernel',shape=(5,channels),initializer=tf.keras.initializers.Constant(initial))
        self.bias=self.add_weight(name='bias',shape=(channels,),initializer='zeros')
    def call(self,h):
        adjacent=tf.gather(h,self.indices,axis=2)
        return tf.reduce_sum(adjacent*self.valid*self.active*self.kernel[None,None,None],axis=3)+self.bias

def make_model(config,seed,active):
    assert config in CONFIGS
    tf.keras.utils.set_random_seed(seed)
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='ablation_full_joint' if config=='dense32' else config)
            self.hidden=tf.keras.layers.Dense(32 if config=='dense32' else 24,activation='gelu')
            if config!='dense32':
                self.rank=RankMix(config=='rank_cnn24')
                self.channel=tf.keras.layers.Dense(24,activation='gelu')
            self.output_layer=tf.keras.layers.Dense(5,kernel_initializer='zeros',bias_initializer='zeros')
        def call(self,f):
            h=self.hidden(f['t']*active)
            if config!='dense32':h=self.channel(self.rank(h))
            delta=2*tf.tanh(self.output_layer(h))
            logits=tf.math.log(tf.maximum(f['base'],1e-30))+delta
            return tf.nn.log_softmax(tf.where(f['prior']>-1e8,logits,tf.constant(-1e9)),-1)
    return Model()
