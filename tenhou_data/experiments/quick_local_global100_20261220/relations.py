"""Matched local/global residual heads."""
import numpy as np
import tensorflow as tf
CONFIGS=('none','local','global','both')
def matrices():
    a=np.arange(34)[:,None];b=np.arange(34)[None,:]
    near=(a<27)&(b<27)&(a//9==b//9)&(np.abs(a-b)<=2)
    wide=(a<27)&(b<27)&(a//9==b//9)&(np.abs(a-b)>=3)
    cross=(a<27)&(b<27)&(a//9!=b//9)&(a%9==b%9)
    def norm(x):return x.astype(np.float32)/np.maximum(x.sum(1,keepdims=True),1)
    return near,np.stack([norm(wide),norm(cross)]).astype(np.float32)
class Relations(tf.keras.layers.Layer):
    def __init__(self,config):
        super().__init__(name='relations')
        a=np.arange(34)[:,None];o=np.arange(-2,3)[None,:];b=a+o
        valid=(o==0)|((a<27)&(b>=0)&(b<27)&(a//9==b//9))
        active=np.ones((5,1),np.float32) if config in ('local','both') else np.array([[0],[0],[1],[0],[0]],np.float32)
        self.indices=tf.constant(np.clip(b,0,33),tf.int32)
        self.mask=tf.constant(valid[None,None,:,:,None]*active[None,None,None],tf.float32)
        self.wide=tf.constant(matrices()[1]);self.use_wide=float(config in ('global','both'))
        init=np.zeros((5,24),np.float32);init[2]=1
        self.kernel=self.add_weight(name='near_kernel',shape=(5,24),initializer=tf.keras.initializers.Constant(init))
        self.bias=self.add_weight(name='bias',shape=(24,),initializer='zeros')
        self.wide_kernel=self.add_weight(name='wide_kernel',shape=(2,24),initializer='zeros')
    def call(self,h):
        near=tf.reduce_sum(tf.gather(h,self.indices,axis=2)*self.mask*self.kernel[None,None,None],axis=3)
        wide=tf.einsum('rij,bsjc->bsirc',self.wide,h)
        return near+self.bias+self.use_wide*tf.reduce_sum(wide*self.wide_kernel[None,None,None],axis=3)
def make_model(config,seed,active):
    assert config in CONFIGS
    tf.keras.utils.set_random_seed(seed)
    class Model(tf.keras.Model):
        def __init__(self):
            super().__init__(name='local_global_head')
            self.hidden=tf.keras.layers.Dense(24,activation='gelu')
            self.relations=Relations(config)
            self.channel=tf.keras.layers.Dense(24,activation='gelu')
            self.output_layer=tf.keras.layers.Dense(5,kernel_initializer='zeros',bias_initializer='zeros')
        def call(self,f):
            h=self.channel(self.relations(self.hidden(f['t']*active)))
            logits=tf.math.log(tf.maximum(f['base'],1e-30))+2*tf.tanh(self.output_layer(h))
            return tf.nn.log_softmax(tf.where(f['prior']>-1e8,logits,tf.constant(-1e9)),-1)
    return Model()
def test_relations():
    near,wide=matrices()
    assert not wide[:,:,27:].any() and not wide[:,27:,:].any()
    assert np.allclose(wide[:,:27].sum(-1),1)
    assert not np.any(near & (wide[0]>0))
    assert not np.any((wide[0]>0)&(wide[1]>0))
    assert wide[0,0,8]>0 and wide[0,0,2]==0 and wide[0,8,9]==0
    assert wide[1,0,9]>0 and wide[1,0,10]==0
    for c in CONFIGS:
        layer=Relations(c);h=np.zeros((1,3,34,24),np.float32);h[0,1,0]=1
        out=layer(tf.constant(h)).numpy()
        assert not out[:,0].any() and not out[:,2].any()
        assert np.array_equal(out,h)
    return dict(normalized=True,no_honor_edges=True,disjoint_near_wide=True,no_seat_mixing=True,initial_identity=True)
